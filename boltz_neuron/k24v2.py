"""K-24 v2 (BOLTZ_NEURON_K24_IMPL=v2): torch side of the keys-on-partitions triangle-attention kernel.

The kernel (boltz_neuron/k24v2_kernel.py, NKI) computes, per batch b = h * rows + i and query q,
    o[b, q] = sum_k exp(scale * q.k + bias[h, q, k] - m[b, q]) v[b, k] / sum_k exp(...)
with keys on partitions, so P^T comes out of the exp in the layout the PV matmul consumes (no transpose). The
stabiliser m enters the QK contraction as an extra row ([K | 1] . [Q | -m / scale]); it is not a row max, so this
module has to supply an m with  max_k logit - O_MARGIN <= m <= max_k logit + U_MARGIN  for every (b, q):
    * above max_k logit + ~87, every exp underflows (fp32/bf16 normal floor e^-87.3): the row becomes 0;
    * below max_k logit - ~80, exp(.) * J * |v| can overflow fp32 in PSUM: inf/NaN.
Any m in that window gives the same softmax (m cancels between numerator and denominator up to rounding), and
bf16 rounding of -m / scale only moves m by < 0.5 % of |m| / scale * scale, i.e. within the window.

stabiliser() builds m from two cheap bounds (O(B J D), no QK^T):
    m_up = max_k bias[h, q, k] + scale * |q| * max_k |k|    (Cauchy-Schwarz; >= max_k logit, never overflows)
    L    = scale * q.k_q + bias[h, q, q]                   (the diagonal logit: an attained value, <= max_k logit)
    m    = max(m_up - O_MARGIN, min(m_up, L + U_MARGIN))
m >= m_up - O_MARGIN >= max - O_MARGIN, so it never overflows. If m_up - L <= O_MARGIN + U_MARGIN (always, in
practice: see tests/test_k24v2.py and the report in the K-24 v2 commit) it also never underflows; otherwise it can
only underflow when the true row max is more than O_MARGIN + 87 below the Cauchy-Schwarz bound.

Masking (Boltz's pair mask is an outer product): masked keys carry -inf_ (1e9) in the bias, exactly as in the
current K-24 path; m is computed over real keys only and clamped at M_FLOOR, so a row with no real key (only a
padded row) gives exp(.) = 0 everywhere, a zero denominator and output 0 (the kernel guards 1 / max(l, 1e-30));
k24_tri_attn replaces padded rows by the uniform average of v outside the kernel, as for the current kernel.
"""
import math
import os

import torch

O_MARGIN = 40.0     # exp(scale*s + b - m) <= e^40: J * |v| * e^40 stays far below fp32 max (e^88.7)
U_MARGIN = 60.0     # the attained logit L is at most 60 below m when the slide is active (floor e^-87)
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


def stabiliser(q, k, bias, key_ok, scale, o_margin=O_MARGIN, u_margin=U_MARGIN, detail=False):
    """m for the v2 kernel. q, k: [..., H, R, J, D] (any leading dims; R = rows); bias: [H, J, J] fp32 with the key
    mask folded in (masked keys ~ -1e9); key_ok: [J] bool. Returns m [..., H, R, J] fp32 (and the bounds if
    detail)."""
    qf, kf = q.float(), k.float()
    bmax = bias.amax(-1)                                                       # [H, J]: real keys win when any exist
    kn = torch.linalg.vector_norm(kf, dim=-1) * key_ok.to(kf.dtype)            # [..., H, R, J]
    kmax = kn.amax(-1, keepdim=True)                                           # [..., H, R, 1]
    qn = torch.linalg.vector_norm(qf, dim=-1)
    m_up = bmax.unsqueeze(-2) + scale * qn * kmax
    diag = torch.diagonal(bias, dim1=-2, dim2=-1)                              # [H, J]
    lo = scale * (qf * kf).sum(-1) + diag.unsqueeze(-2)
    m = torch.maximum(m_up - o_margin, torch.minimum(m_up, lo + u_margin)).clamp(min=M_FLOOR)
    if detail:
        return m, m_up, lo
    return m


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
    den = p.sum(1, keepdim=True).clamp(min=1e-30)
    return (num * (1.0 / den)).to(qT.dtype)


def reference(q, k, v, bias, scale):
    """fp64 softmax(scale * q k^T + bias[h]) v for q, k, v [H, R, J, D], bias [H, J, J]: o [H, R, J, D]."""
    d = torch.float64
    s = scale * torch.einsum("hrqd,hrkd->hrqk", q.to(d), k.to(d)) + bias.to(d)[:, None]
    return torch.einsum("hrqk,hrkd->hrqd", torch.softmax(s, -1), v.to(d))


def looseness(q, k, bias, key_ok, scale):
    """Gap statistics of the bounds against the exact row max (fp64), for the report and the tests."""
    m, m_up, lo = stabiliser(q, k, bias, key_ok, scale, detail=True)
    d = torch.float64
    s = scale * torch.einsum("hrqd,hrkd->hrqk", q.to(d), k.to(d)) + bias.to(d)[:, None]
    s = s.masked_fill(~key_ok.view(1, 1, 1, -1), -math.inf)
    mx = s.amax(-1)
    g_up, g = (m_up.to(d) - mx), (m.to(d) - mx)
    qs = torch.tensor([0.5, 0.99, 0.9999], dtype=d)
    gu = g_up.flatten()
    return {"cs_gap_mean": gu.mean().item(), "cs_gap_q": torch.quantile(gu[:1 << 20], qs).tolist(),
            "cs_gap_max": gu.max().item(), "m_gap_max": g.max().item(), "m_gap_min": g.min().item(),
            "bound_ok": bool((g.min() >= -O_MARGIN - 1e-3).item()), "underflow_rows": int((g > 87.0).sum().item())}
