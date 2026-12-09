"""K-24 v2 (BOLTZ_NEURON_K24_IMPL=v2): torch side of the keys-on-partitions triangle-attention kernel.

The kernel (boltz_neuron/k24v2_kernel.py, NKI) computes, per batch b = h * rows + i and query q,
    o[b, q] = sum_k exp(scale * q.k + bias[h, q, k] - m[b, q]) v[b, k] / sum_k exp(...)
with keys on partitions, so P^T comes out of the exp in the layout the PV matmul consumes (no transpose). The
stabiliser m enters the QK contraction as an extra row ([K | 1] . [Q | -m / scale]); it is not a row max. Any m
gives the same softmax (it cancels between numerator and denominator up to rounding) as long as the exponents
stay in range: with mx = max_k logit,
    * m < mx - ~60: exp(.) * J * |v| can overflow the fp32 PSUM (inf / NaN);
    * m > mx + ~87: every exp underflows (fp32 / bf16 normal floor e^-87.3): the row's denominator is 0.
bf16 rounding of -m / scale moves m by < 2^-9 |m|, far inside that window.

stabiliser() uses an upper bound that costs O(B J D) (no QK^T), shifted down by O_MARGIN:
    m_up = max_k bias[h, q, k] + scale * |q| * max_k |k|     (Cauchy-Schwarz over the real keys; m_up >= mx)
    m    = m_up - O_MARGIN
so exp(.) <= e^40 always (no overflow: J * |v| * e^40 << fp32 max for J <= 2048, |v| < 1e15), and a row underflows
only if the Cauchy-Schwarz gap m_up - mx exceeds O_MARGIN + 87 = 127. Measured gaps (scripts/k24v2_sim.py loose,
Boltz-2 weights; tests/test_k24v2.py): see the K-24 v2 report on tutorial #79. looseness() also counts the rows at
risk from the attained diagonal logit L (mx >= L), so a caller can check an input without the full QK^T.

Masking (Boltz's pair mask is an outer product): masked keys carry -inf_ (1e9) in the bias, exactly as in the
current K-24 path; m is computed over real keys only and clamped at M_FLOOR, so a row with no real key (only a
padded row) gives exp(.) = 0 everywhere, a zero denominator and output 0 (the kernel guards 1 / max(l, 2^-115));
k24_tri_attn replaces padded rows by the uniform average of v outside the kernel, as for the current kernel.
"""
import math
import os

import torch

O_MARGIN = 40.0     # m = m_up - 40: exp(.) <= e^40, so J * |v| * e^40 stays far below fp32 max (e^88.7)
UNDERFLOW = 87.0    # exp(-87.3) is the fp32 / bf16 smallest normal
M_FLOOR = -3.0e4    # rows whose keys are all masked: m would be ~-1e9 and -m/scale would cancel the -1e9 bias

SUPPORTED_D = (32,)
MAX_J = 2048        # SBUF: two resident [128, J/128, J] bf16 bias tiles + working set


def impl():
    """BOLTZ_NEURON_K24_IMPL: "cte" (default, the vendored attention_cte) or "v2" (this kernel)."""
    v = os.environ.get("BOLTZ_NEURON_K24_IMPL", "cte").strip().lower()
    return v or "cte"


def supported(J, D, H, rows):
    """(ok, reason): shapes the v2 kernel handles; the caller falls back to the current kernel otherwise.
    J % 128 == 0 is NOT required: a partial last key tile / q block is handled. J % 32 is (Boltz pads to 32)."""
    if D not in SUPPORTED_D:
        return False, f"D={D} (v2 needs D=32)"
    if J % 32 or J > MAX_J or J < 32:
        return False, f"J={J} (v2 needs J % 32 == 0, 32 <= J <= {MAX_J})"
    if H < 1 or rows < 1:
        return False, f"H={H}, rows={rows}"
    if (H * rows) % 2:
        return False, f"batch {H * rows} odd (LNC=2 splits it over two cores)"
    return True, ""


def stabiliser(q, k, bias, key_ok, scale, o_margin=O_MARGIN, detail=False):
    """m for the v2 kernel. q, k: [..., H, R, J, D] (any leading dims; R = rows); bias: [H, J, J] fp32 with the key
    mask folded in (masked keys ~ -1e9); key_ok: [J] bool. Returns m [..., H, R, J] fp32 (and m_up if detail)."""
    qf, kf = q.float(), k.float()
    bmax = bias.amax(-1)                                                       # [H, J]: real keys win when any exist
    kn = torch.linalg.vector_norm(kf, dim=-1) * key_ok.to(kf.dtype)            # [..., H, R, J]
    kmax = kn.amax(-1, keepdim=True)                                           # [..., H, R, 1]
    qn = torch.linalg.vector_norm(qf, dim=-1)
    m_up = bmax.unsqueeze(-2) + scale * qn * kmax
    m = (m_up - o_margin).clamp(min=M_FLOOR)
    return (m, m_up) if detail else m


def kernel_inputs(q, k, v, bias, key_ok, scale):
    """Inputs of k24v2_attention from q, k, v [H, R, J, D] (head-major batch b = h * R + r) and bias [H, J, J] fp32
    (key mask folded in). Returns qT, kT [B, D, J], v [B, J, D], negm [B, 1, J] (q dtype), biasT [H, J, J] bf16."""
    H, R, J, D = q.shape
    m = stabiliser(q, k, bias, key_ok, scale)
    negm = (-m / scale).to(q.dtype).reshape(H * R, 1, J)
    qT = q.transpose(-1, -2).reshape(H * R, D, J).contiguous()
    kT = k.transpose(-1, -2).reshape(H * R, D, J).contiguous()
    biasT = (bias / scale).transpose(-1, -2).to(torch.bfloat16).contiguous()
    return qT, kT, v.reshape(H * R, J, D).contiguous(), negm.contiguous(), biasT


def emulate(qT, kT, v, negm, biasT, scale=1.0, **kw):
    """CPU stand-in for k24v2_attention with the kernel's arithmetic (fp32 PSUM, bf16 P, the stabiliser row in the
    contraction, guarded denominator). Returns oT [B, D, J] in q's dtype."""
    B, D, J = qT.shape
    H = biasT.shape[0]
    R = B // H
    f = torch.float32
    s = torch.einsum("bdk,bdq->bkq", kT.to(f), qT.to(f)) + negm.to(f)                       # [B, k, q]
    s = s + biasT.to(f).repeat_interleave(R, 0)
    p = torch.exp(scale * s).to(torch.bfloat16).to(f)
    num = torch.einsum("bkd,bkq->bdq", v.to(f), p)
    den = p.sum(1, keepdim=True).clamp(min=2.0 ** -115)
    return (num * (1.0 / den)).to(qT.dtype)


def reference(q, k, v, bias, scale):
    """fp64 softmax(scale * q k^T + bias[h]) v for q, k, v [H, R, J, D], bias [H, J, J]: o [H, R, J, D]."""
    d = torch.float64
    s = scale * torch.einsum("hrqd,hrkd->hrqk", q.to(d), k.to(d)) + bias.to(d)[:, None]
    return torch.einsum("hrqk,hrkd->hrqd", torch.softmax(s, -1), v.to(d))


def looseness(q, k, bias, key_ok, scale, o_margin=O_MARGIN):
    """Gap statistics of the bound against the exact row max (fp64), for the report and the tests. q, k [H, R, J, D].
    cs_gap = m_up - max_k logit (>= 0); underflow_rows: rows with m - max > 87 (all-zero rows); overflow_rows: rows
    with max - m > o_margin + 1e-3 (cannot happen: the bound holds); at_risk_rows: rows where the cheap check
    m_up - L > o_margin + 87 fires (L = the diagonal logit, a lower bound of the max when the diagonal key is real)."""
    m, m_up = stabiliser(q, k, bias, key_ok, scale, o_margin, detail=True)
    d = torch.float64
    s = scale * torch.einsum("hrqd,hrkd->hrqk", q.to(d), k.to(d)) + bias.to(d)[:, None]
    s = s.masked_fill(~key_ok.view(1, 1, 1, -1), -math.inf)
    mx = s.amax(-1)
    real_q = key_ok.view(1, 1, -1).expand_as(mx)                    # diagonal key real <=> q is a real token
    lo = torch.diagonal(s, dim1=-2, dim2=-1)
    gu = (m_up.to(d) - mx)[real_q]
    gall = (m_up.to(d) - mx).flatten()
    qs = torch.tensor([0.5, 0.99, 0.9999], dtype=d)
    sub = gu[torch.randperm(gu.numel(), generator=torch.Generator().manual_seed(0))[:1 << 20]]
    box = qf_box_gap(q, k, bias, key_ok, scale, mx)
    return {"cs_gap_mean": gu.mean().item(), "cs_gap_q50_99_9999": torch.quantile(sub, qs).tolist(),
            "cs_gap_max": gu.max().item(), "cs_gap_max_all_q": gall.max().item(), "box_gap_max": box,
            "underflow_rows": int(((m.to(d) - mx) > UNDERFLOW).sum().item()),
            "overflow_rows": int(((mx - m.to(d)) > o_margin + 1e-3).sum().item()),
            "at_risk_rows": int(((m_up.to(d) - lo) > o_margin + UNDERFLOW)[real_q].sum().item()),
            "logit_max": mx[real_q].max().item(), "logit_spread_max": (mx - lo)[real_q].max().item()}


def qf_box_gap(q, k, bias, key_ok, scale, mx):
    """max over real q of (box bound - row max): bmax + scale * sum_d max(q_d max_k k_d, q_d min_k k_d)."""
    qf, kf = q.double(), k.double()
    ok = key_ok.view(1, 1, -1, 1)
    kmx = kf.masked_fill(~ok, -math.inf).amax(-2, keepdim=True)
    kmn = kf.masked_fill(~ok, math.inf).amin(-2, keepdim=True)
    box = torch.maximum(qf * kmx, qf * kmn).sum(-1)
    m_box = bias.double().amax(-1).unsqueeze(-2) + scale * box
    real_q = key_ok.view(1, 1, -1).expand_as(mx)
    return (m_box - mx)[real_q].max().item()
