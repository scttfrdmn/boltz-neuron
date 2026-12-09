"""K-24 v2 (BOLTZ_NEURON_K24_IMPL=v2): torch side of the keys-on-partitions triangle-attention kernel.

The kernel (boltz_neuron/k24v2_kernel.py, NKI) computes, per batch b = h * rows + i and query q,
    o[b, q] = sum_k exp(scale * q.k + bias[h, q, k] - m[b, q]) v[b, k] / sum_k exp(...)
with keys on partitions, so P^T comes out of the exp in the layout the PV matmul consumes (no transpose). The
stabiliser m enters the QK contraction as an extra row ([K | 1] . [Q | -m / scale]); it is not a row max. Any m
gives the same softmax (it cancels between numerator and denominator up to rounding) as long as the exponents
stay in range: with mx = max_k logit,
    * m < mx - ~70: exp(.) * J * |v| can overflow the fp32 PSUM (inf / NaN) for large J |v|;
    * m > mx + ~80: the row's denominator falls below the kernel's guard 2^-115 = e^-79.7 (every exp underflows at
      e^-87.3, the fp32 / bf16 smallest normal): the row comes out scaled down, or 0.
-m / scale is rounded to bf16 once per (b, q), so the same shift applies to every key of a row: it cancels.

stabiliser() uses an upper bound that costs O(B J D) (no QK^T), shifted down by O_MARGIN:
    m_up = max_k bias[h, q, k] + scale * |q| * max_k |k|     (Cauchy-Schwarz over the real keys; m_up >= mx)
    m    = m_up - O_MARGIN
so exp(.) <= e^64 always (no overflow: J * |v| * e^64 < fp32 max e^88.7 for J <= 2048 and |v| < 2e7), and a row
underflows only if the Cauchy-Schwarz gap m_up - mx exceeds O_MARGIN + UNDERFLOW = 64 + 79 = 143. Measured gaps
(scripts/k24v2_sim.py loose: Boltz-2 weights, layers 0-63, N = 416 / 960, LayerNorm'd random pair inputs): mean
13-40, max 102 (layer 1); random q, k ~ N(0, 3) with bias ~ N(0, 10): max 111. Orthogonal large-norm q and k break
it (tests/test_k24v2.py). looseness() also counts the rows at risk from the attained diagonal logit L (mx >= L), so a
caller can check an input without the full QK^T.

Masking (Boltz's pair mask is an outer product): masked keys carry -inf_ (1e9) in the bias, exactly as in the
current K-24 path; m is computed over real keys only and clamped at M_FLOOR, so a row with no real key (only a
padded row) gives exp(.) = 0 everywhere, a zero denominator and output 0 (the kernel guards 1 / max(l, 2^-115));
k24_tri_attn replaces padded rows by the uniform average of v outside the kernel, as for the current kernel.
"""
import math
import struct

import torch

O_MARGIN = 64.0     # m = m_up - 64: exp(.) <= e^64, so J * |v| * e^64 < fp32 max (e^88.7) for J <= 2048, |v| < 2e7
UNDERFLOW = 79.0    # the row max term exp(mx - m) must stay above the kernel's denominator guard 2^-115 = e^-79.7
M_FLOOR = -3.0e4    # rows whose keys are all masked: m would be ~-1e9 and -m/scale would cancel the -1e9 bias

SUPPORTED_D = (32,)
SUPPORTED_H = (4,)  # Boltz-2 pairwise_num_heads; the kernel is generic in H, but only H = 4 is validated
MAX_J = 2048        # SBUF: two resident [128, J/128, J] bf16 bias tiles + working set


def bf16_round(x):
    """x rounded to the nearest bfloat16 (ties to even), as a Python float (the kernel's own copy is identical)."""
    b = struct.unpack("<I", struct.pack("<f", x))[0]
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", b))[0]


def supported(J, D, H, rows):
    """(ok, reason): shapes the v2 kernel handles (and that the simulator validated); the caller falls back to the
    current kernel otherwise. J % 128 == 0 is NOT required: a partial last key tile / q block is handled."""
    if D not in SUPPORTED_D:
        return False, f"D={D} (v2 needs D=32)"
    if H not in SUPPORTED_H:
        return False, f"H={H} (v2 validated for H=4)"
    if J % 32 or J > MAX_J or J < 32:
        return False, f"N={J} (v2 needs N % 32 == 0, 32 <= N <= {MAX_J})"
    if rows < 1 or (H * rows) % 2:
        return False, f"batch {H * rows} per call (LNC=2 splits it over two cores)"
    return True, ""


def stabiliser_from_norms(qn, kn, bmax, key_ok, scale, o_margin=O_MARGIN):
    """m from |q| [..., H, R, J], |k| [..., H, R, J] and bmax [H, J] (= max_k bias[h, q, k], key mask folded in):
    m = bmax + scale |q| max_{real k} |k| - o_margin, clamped at M_FLOOR. Layout-free: k24_tri_attn passes norms
    of its q^T / k^T [.., D, J] tensors."""
    kmax = (kn * key_ok.to(kn.dtype)).amax(-1, keepdim=True)                  # [..., H, R, 1]
    return (bmax.unsqueeze(-2) + scale * qn * kmax - o_margin).clamp(min=M_FLOOR)


def stabiliser(q, k, bias, key_ok, scale, o_margin=O_MARGIN, detail=False):
    """m for the v2 kernel. q, k: [..., H, R, J, D] (any leading dims; R = rows); bias: [H, J, J] fp32 with the key
    mask folded in (masked keys ~ -1e9); key_ok: [J] bool. Returns m [..., H, R, J] fp32 (and m_up if detail)."""
    qn = q.float().pow(2).sum(-1).sqrt()
    kn = k.float().pow(2).sum(-1).sqrt()
    m = stabiliser_from_norms(qn, kn, bias.amax(-1), key_ok, scale, o_margin)
    return (m, m + o_margin) if detail else m


def kernel_inputs(q, k, v, bias, key_ok, scale, exact=False):
    """Inputs of k24v2_attention from q, k, v [H, R, J, D] (head-major batch b = h * R + r) and bias [H, J, J] fp32
    (key mask folded in; bf16 values, as Boltz's bf16 triangle bias). Returns qT, kT [B, D, J], v [B, J, D], negm
    [B, 1, J] (q dtype), biasT [H, J, J] bf16: (bias / scale)^T, or with exact (the kernel's bias_exact) bias^T, not
    divided by scale (the kernel multiplies by bf16(1 / scale) in fp32)."""
    H, R, J, D = q.shape
    m = stabiliser(q, k, bias, key_ok, scale)
    negm = (-m / scale).to(q.dtype).reshape(H * R, 1, J)
    qT = q.transpose(-1, -2).reshape(H * R, D, J).contiguous()
    kT = k.transpose(-1, -2).reshape(H * R, D, J).contiguous()
    biasT = (bias if exact else bias / scale).transpose(-1, -2).to(torch.bfloat16).contiguous()
    return qT, kT, v.reshape(H * R, J, D).contiguous(), negm.contiguous(), biasT


def emulate(qT, kT, v, negm, biasT, scale=1.0, norm="pe", bias_exact=False, **kw):
    """CPU stand-in for k24v2_attention with the kernel's arithmetic (fp32 PSUM, bias_exact: bias * bf16(1 / scale),
    bf16 P, the stabiliser row in the contraction, guarded denominator). Returns o [B, J, D] (norm="pe") or oT [B, D, J]
    (norm="dve"), q's dtype."""
    B, D, J = qT.shape
    H = biasT.shape[0]
    R = B // H
    f = torch.float32
    s = torch.einsum("bdk,bdq->bkq", kT.to(f), qT.to(f)) + negm.to(f)                       # [B, k, q]
    s = s + biasT.to(f).repeat_interleave(R, 0) * (bf16_round(1.0 / scale) if bias_exact else 1.0)
    p = torch.exp(scale * s).to(torch.bfloat16).to(f)
    num = torch.einsum("bkd,bkq->bdq", v.to(f), p)
    den = p.sum(1, keepdim=True).clamp(min=2.0 ** -115)
    o = (num * (1.0 / den)).to(qT.dtype)
    return o.transpose(1, 2).contiguous() if norm == "pe" else o


class Emulated:
    """k24_tri_attn._kernel_v2() stand-in for CPU tests: kern[LNC](qT, kT, v, negm, biasT, **kw) -> emulate()."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        return self

    def __call__(self, qT, kT, v, negm, biasT, scale=1.0, norm="pe", bias_dve=0.75, dge="none", rowtile=False,
                 bias_exact=False, **kw):
        B, D, J = qT.shape
        assert tuple(kT.shape) == (B, D, J) and tuple(v.shape) == (B, J, D) and tuple(negm.shape) == (B, 1, J)
        assert tuple(biasT.shape) == (biasT.shape[0], J, J) and biasT.dtype == torch.bfloat16 and B % 2 == 0
        self.calls.append({"batch": B, "J": J, "norm": norm, "bias_dve": bias_dve, "dge": dge, "rowtile": rowtile,
                           "bias_exact": bias_exact})
        return emulate(qT, kT, v, negm, biasT, scale=scale, norm=norm, bias_exact=bias_exact)


def reference(q, k, v, bias, scale):
    """fp64 softmax(scale * q k^T + bias[h]) v for q, k, v [H, R, J, D], bias [H, J, J]: o [H, R, J, D]."""
    d = torch.float64
    s = scale * torch.einsum("hrqd,hrkd->hrqk", q.to(d), k.to(d)) + bias.to(d)[:, None]
    return torch.einsum("hrqk,hrkd->hrqd", torch.softmax(s, -1), v.to(d))


def looseness(q, k, bias, key_ok, scale, o_margin=O_MARGIN):
    """Gap statistics of the bound against the exact row max (fp64), for the report and the tests. q, k [H, R, J, D].
    cs_gap = m_up - max_k logit (>= 0); underflow_rows: rows with m - max > UNDERFLOW (scaled-down or zero rows);
    overflow_rows: rows with max - m > o_margin + 1e-3 (cannot happen: the bound holds); at_risk_rows: rows where the
    cheap check m_up - L > o_margin + UNDERFLOW fires (L = the diagonal logit, a lower bound of the max when the
    diagonal key is real)."""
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
    # centred Cauchy-Schwarz: max_k q.k <= q.mu + |q| max_k |k - mu| (mu = mean real key); a diagnostic only
    kd = k.to(d)
    okf = key_ok.to(d).view(1, 1, -1, 1)
    mu = (kd * okf).sum(-2, keepdim=True) / okf.sum().clamp(min=1)
    rad = ((kd - mu).pow(2).sum(-1).sqrt() * key_ok.to(d)).amax(-1)            # [H, R]
    m_c = bias.to(d).amax(-1).unsqueeze(-2) + scale * ((q.to(d) * mu).sum(-1) + q.to(d).pow(2).sum(-1).sqrt()
                                                        * rad.unsqueeze(-1))
    ccs = torch.minimum(m_c, m_up.to(d)) - mx
    return {"cs_gap_mean": gu.mean().item(), "cs_gap_q50_99_9999": torch.quantile(sub, qs).tolist(),
            "cs_gap_max": gu.max().item(), "cs_gap_max_all_q": gall.max().item(), "box_gap_max": box,
            "min_cs_ccs_gap_max": ccs[real_q].max().item(), "min_cs_ccs_gap_mean": ccs[real_q].mean().item(),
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
