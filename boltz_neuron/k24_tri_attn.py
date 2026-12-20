"""K-24: triangle attention (Boltz-2 Algorithms 13/14) with an NKI attention core, for one logical NeuronCore.

Enable with BOLTZ_NEURON_TRI_ATTN=k24 (see patches.install_k24_tri_attn). Inference only, batch 1.

Math (identical to boltz/model/layers/triangular_attention, starting node; the ending node runs the same on
the transposed pair representation):
    x = LayerNorm(z)                               [I, J, C]
    tri[h, q, k] = (x @ W_b)[q, k, h]              shared over rows i
    q, k, v, g = x @ W_{q,k,v,g}                   [I, H, J, D]
    o[i, h] = softmax(q[i,h] k[i,h]^T / sqrt(D) + tri[h] + 1e9 * (mask[i, :] - 1)) v[i, h]
    out = (sigmoid(g) * o) @ W_o

The softmax-attention core runs in a fork of nkilib attention_cte (k24nkilib, vendored) with two changes:
  * bias_heads=H: position_bias is the shared per-head [H, J, J] bias, kept resident in SBUF per head
    (batch order is head-major), instead of a dense per-batch [B, J, J] tensor.
  * the bias enters PSUM through an identity matmul (PSUM initialised by a matmul, then QK accumulates):
    stock nkilib preloads the bias with a Vector/Scalar copy and accumulates onto it, which the nc_matmul docs
    call undefined on NeuronCore-v3 and which gave state-dependent wrong first-Q-group results on trn2.
Mask handling: Boltz's pair mask is the outer product of the token mask, so for real rows the key mask is the
same for every row and folds into the per-head bias; padded rows reproduce stock's fp32 behaviour (all keys
at -1e9 -> uniform average of v) with a torch reduction.

The projections run in torch; the whole module is one torch.compile(backend="neuron") graph per (N, starting)
with the layer weights passed as inputs, so all 64 trunk layers share it.
"""
import math
import os
import sys

import torch

from boltz_neuron import k24v2
from boltz_neuron import k24v3_ref

LNC = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
I_CHUNK = int(os.environ.get("BOLTZ_NEURON_K24_I_CHUNK", "64"))  # rows i per kernel call
# Bias precision. "bf16" (default): one bf16 copy of the bias. "hilo": the bias is split into two bf16 parts (hi + lo)
# that both enter the fp32 PSUM, so it reaches the scores at ~fp32 precision. Measured on trn2 (2026-11-09): hilo cuts
# the attention-core error 4.5x (rel 0.0081 -> 0.0018 vs fp64), but the module error only 2-5% (0.0195 -> 0.0191:
# the bf16 LayerNorm/projections/inputs dominate), crystal RMSD is unchanged, and it costs 7-12% per module (7% E2E).
BIAS_PREC = os.environ.get("BOLTZ_NEURON_K24_BIAS", "bf16").lower()
SPLIT = os.environ.get("BOLTZ_NEURON_K24_SPLIT", "veltkamp").lower()
# tp_out: kernel writes O^T [B, D, J]; PV then runs with V stationary and P^T moving (N = 128 query columns instead
# of N = D = 32), at the cost of a transpose back in torch.
TP_OUT = os.environ.get("BOLTZ_NEURON_K24_TPOUT", "0") == "1"
# K-25 (2026-11-10, trn2 LNC=2, on-core per 64-row call): static DMA descriptors for K/V/O (dge "none") take GpSimd
# from ~75% to ~10% busy and the kernel 1-14% faster (N=384 1.23 vs 1.25 ms, 1,024 3.00 vs 3.48, 1,408 5.35 vs 5.60);
# module 5-10% faster at 704-1,024. PE-side P^T transpose (BOLTZ_NEURON_K24_PT=pe) is 27% faster on-core at N<=544
# but does not show at module level (+0-11%) and is 11-32% slower at N>=704, so it is off by default.
_PT_PE_MAX_N = int(os.environ.get("BOLTZ_NEURON_K24_PT_PE_MAX_N", "0"))

# K-24 v2 (tutorial #79): BOLTZ_NEURON_K24_IMPL=v2 runs the softmax core in boltz_neuron/k24v2_kernel.py (keys on
# partitions, so no P -> P^T transpose; see boltz_neuron/k24v2.py) for the shapes it supports (k24v2.supported: D = 32,
# H = 4, N % 32 == 0, N <= 2,048), and the current kernel (LAYOUT / TPOUT / BIAS / PT / ... as below) otherwise.
# Read here, at import; the choice is made per (node, shape) before torch.compile traces the graph.
IMPL = os.environ.get("BOLTZ_NEURON_K24_IMPL", "cte").strip().lower() or "cte"
if IMPL not in ("cte", "v2", "v3"):
    raise ValueError(f"BOLTZ_NEURON_K24_IMPL={IMPL!r}: valid 'cte' (default), 'v2' or 'v3'")
# v2 kernel options (kernel kwargs, so in the compile cache key): BIAS_DVE = fraction of the score tiles whose bias
# the Vector Engine adds (the rest: identity matmul on the PE; 0.75 = fastest in the compiler perf model at 416 and
# within 1.3% of it at 960 tokens); NORM = how O is normalised: "pe" = fp32 PE transposes
# to q-major O (per-partition 1/l), "dve" = O^T kept, single-partition DVE reciprocal + broadcast.
V2_BIAS_DVE = float(os.environ.get("BOLTZ_NEURON_K24_V2_BIAS_DVE", "0.75"))
V2_NORM = os.environ.get("BOLTZ_NEURON_K24_V2_NORM", "pe")
V2_ROWTILE = os.environ.get("BOLTZ_NEURON_K24_V2_ROWTILE", "0") == "1"   # QK matmuls of batch pairs in 64-row PE tiles
# BIAS: scaled = bias / scale rounded to bf16 (as the current kernel); exact = the bf16 bias as is, times bf16(1/scale)
# in fp32 inside the kernel (attention-core error 3.5-7x lower in the simulator; perf model +4-8%)
V2_BIAS = os.environ.get("BOLTZ_NEURON_K24_V2_BIAS", "scaled").strip().lower() or "scaled"
if V2_BIAS not in ("scaled", "exact"):
    raise ValueError(f"BOLTZ_NEURON_K24_V2_BIAS={V2_BIAS!r}: valid 'scaled' (default) or 'exact'")

# K-24 v3 (tutorial #79): BOLTZ_NEURON_K24_IMPL=v3 runs the softmax core and the sigmoid gate in
# boltz_neuron/k24v3_kernel.py (keys on partitions, the softmax shifted by a per-query upper bound of the scores that
# enters the PE as a 33rd contraction row, fp32 bias, no row max, no DMA transposes), fed by one fused q / k / v / g
# projection; the ending node is read and written in place (no transposes of x or the output in torch). It serves
# N > K62_MAX_N where v3_supported() holds (D = 32, H = 4, LNC = 2, N % 32 == 0, N <= 1,024); N <= K62_MAX_N keeps
# K-62 (BOLTZ_NEURON_K62=1) or the current kernel, as do unsupported shapes. Validated in the NKI simulator and
# compiled off-device (2026-12-16); not yet run on a device. V3_BIAS_ADD: head = one score tile and DVE bias add per
# head (default; compiler perf model 1.74 vs 2.19 ms per 64-row call at 960), pair = both heads per DVE add (half the
# DVE bias-add instructions, the PE and DVE then alternate).
V3_BIAS_ADD = os.environ.get("BOLTZ_NEURON_K24_V3_BIAS_ADD", "head").strip().lower() or "head"
if V3_BIAS_ADD not in ("head", "pair"):
    raise ValueError(f"BOLTZ_NEURON_K24_V3_BIAS_ADD={V3_BIAS_ADD!r}: valid 'head' (default) or 'pair'")
# V3_GATE: engine of v3's per-row gate sigmoid (k24v3_attention gate_engine): exp (default; ACT exp, DVE 1 / (1 + e)),
# exp_act (DVE clamp, ACT exp, ACT 1 / (e + 1): no DVE reciprocal), act (ACT sigmoid, a table switch per row) or gps
# (GpSimd, the window-12 kernel: on the critical path at 960).
V3_GATE = os.environ.get("BOLTZ_NEURON_K24_V3_GATE", "exp").strip().lower() or "exp"
if V3_GATE not in ("exp", "exp_act", "act", "gps"):
    raise ValueError(f"BOLTZ_NEURON_K24_V3_GATE={V3_GATE!r}: valid 'exp' (default), 'exp_act', 'act' or 'gps'")
# V3_PV: layout of v3's PV matmuls (k24v3_attention pv): pt (default) = P^T stationary, [V | 1] moving (33 columns);
# vstat (opt-in) = [V | 1] stationary, P^T moving (512 queries), O'^T rounded to bf16 and PE-transposed back.
V3_PV = os.environ.get("BOLTZ_NEURON_K24_V3_PV", "pt").strip().lower() or "pt"
if V3_PV not in ("pt", "vstat"):
    raise ValueError(f"BOLTZ_NEURON_K24_V3_PV={V3_PV!r}: valid 'pt' (default) or 'vstat'")
# V3_GATE_MUL: the epilogue's gate multiply (k24v3_attention gate_mul): gps (default; window 12 at 960: ~5 ms per call
# per core on GpSimd) or dve ((O * 1/l) * g in one DVE op per head; nothing left on GpSimd in the epilogue).
V3_GATE_MUL = os.environ.get("BOLTZ_NEURON_K24_V3_GATE_MUL", "gps").strip().lower() or "gps"
if V3_GATE_MUL not in ("gps", "dve"):
    raise ValueError(f"BOLTZ_NEURON_K24_V3_GATE_MUL={V3_GATE_MUL!r}: valid 'gps' (default) or 'dve'")
V3_MAX_N = 1024           # k24v3_kernel.plan's limit
V3_ROW_MAX_N = 960        # SBUF: the one-row score unit fits up to 960 tokens (183 KiB / partition); 512-query chunks
                          # above
V3_SBUF_MAX = 184 * 1024  # the design's usable SBUF per partition (#79)


def _env_choice(env, default, valid):
    v = os.environ.get(env, default).strip().lower() or default
    if v not in valid:
        raise ValueError(f"{env}={v!r}: valid " + ", ".join(repr(x) for x in valid) + f" (default {default!r})")
    return v


def _env_int(env, default, lo, hi):
    raw = os.environ.get(env, "").strip() or str(default)
    try:
        v = int(raw)
    except ValueError:
        v = None
    if v is None or not lo <= v <= hi:
        raise ValueError(f"{env}={raw!r}: valid {lo}..{hi} (default {default})")
    return v


# v3 tiling knobs for the device sweep (tutorial #79; k24v3_attention arguments of the same names). Each call shape is
# checked against the kernel's own plan() / sbuf_bytes() (v3_fit): a combination that does not fit falls back like an
# unsupported shape. N = 960 in the one-row unit already uses 8 of 8 PSUM banks and 183.3 of 184 KiB SBUF, so there
# only PV_BUFS = 1 and the engine knobs apply; the 512-query unit (UNIT=chunk) leaves 1-3 banks and 13-24 KiB.
# UNIT: auto (row up to V3_ROW_MAX_N, chunk above) | row | chunk. S_BUFS / PV_BUFS / TP_BUFS: PSUM buffers (score
# tiles per head, PV groups, Q / K transpose pairs). T_BUFS: fp32 score buffers in SBUF (2 is the minimum).
# TP_EVICT: engine of the Q / K transpose evictions (dve | act | alt). SQ_ENGINE: engine of the |q|^2 / |k|^2
# squares (act | dve | gps). I_CHUNK: pair rows per call; 0 = K24_I_CHUNK's rule, else min(I, I_CHUNK) when it divides
# I (1024 = one call per graph: no torch.cat of the outputs, the bias loaded once), else K24_I_CHUNK's rule.
V3_UNIT = _env_choice("BOLTZ_NEURON_K24_V3_UNIT", "auto", ("auto", "row", "chunk"))
V3_S_BUFS = _env_int("BOLTZ_NEURON_K24_V3_S_BUFS", 1, 1, 4)
V3_PV_BUFS = _env_int("BOLTZ_NEURON_K24_V3_PV_BUFS", 2, 1, 8)
V3_TP_BUFS = _env_int("BOLTZ_NEURON_K24_V3_TP_BUFS", 1, 1, 4)
V3_T_BUFS = _env_int("BOLTZ_NEURON_K24_V3_T_BUFS", 2, 2, 4)
V3_TP_EVICT = _env_choice("BOLTZ_NEURON_K24_V3_TP_EVICT", "dve", ("dve", "act", "alt"))
V3_SQ_ENGINE = _env_choice("BOLTZ_NEURON_K24_V3_SQ_ENGINE", "act", ("act", "dve", "gps"))
# V3_DMA: the per-row natural-block loads and output stores (k24v3_attention dma): row (default; 2 x 8 DMAs per row at
# 960 on the sync queue, window 12: Sync alone ~5 ms per call per core), coalesced (2 + 2: the 128-row tiles in one
# access pattern) or coalesced_hw (coalesced, the stores on the ACT queue's hardware DGE).
V3_DMA = _env_choice("BOLTZ_NEURON_K24_V3_DMA", "row", ("row", "coalesced", "coalesced_hw"))
V3_I_CHUNK = _env_int("BOLTZ_NEURON_K24_V3_I_CHUNK", 0, 0, V3_MAX_N)
_v3_plan_mod = None

_cte = None
_v2 = None
_v3 = None

# K-62 (opt-in, default off): BOLTZ_NEURON_K62=1 replaces the attention_cte fork with the purpose-built packed
# triangle-attention core (boltz_neuron/k62_tri_attn_kernel.py: 4 rows of one head row-tiled on the PE at partitions
# 0/32/64/96). BOLTZ_NEURON_K62_BIAS = pe (identity-matmul PSUM init, bf16 bias, default) | evict (fp32 DVE add).
K62 = os.environ.get("BOLTZ_NEURON_K62", "0") == "1"
K62_BIAS = os.environ.get("BOLTZ_NEURON_K62_BIAS", "pe").lower()
K62_PT = os.environ.get("BOLTZ_NEURON_K62_PT", "dman").lower()   # P^T: dman (DMA, static descriptors) | pe | dma
# Size gate: the packed core is 1.9x faster on-core at J=384 but 1.12x at 704 and 0.86x at 1,024 (PE-instruction bound
# above ~544), so it serves J <= K62_MAX_N and the attention_cte fork serves larger J.
K62_MAX_N = int(os.environ.get("BOLTZ_NEURON_K62_MAX_N", "512"))
# K-62 v3 (tri_attn_shift): no row max and no identity-matmul bias init; softmax shifted by an exact per-row upper bound
# of the scores (max_k bias' + |q| max_k |k|), fp32 bias added on the Vector Engine. On-core per 64-row call vs the
# attention_cte fork: 544 1.567 vs 1.823 ms, 704 2.107 vs 2.340, 1,024 2.975 vs 3.093; rel vs fp64 0.0023 (fork 0.008).
# BOLTZ_NEURON_K62_V3_MIN_N: J at or above which v3 serves instead of v1 (J <= K62_MAX_N) or the fork. 0 = off.
# EXPERIMENTAL, off by default: inside the module graph v3 was slower (544 end node 35.0 vs 21.4 ms, ic=32 chunks) and the
# 704 end-node graph fails to compile (NCC_IXRO002 'Undefined SB Memloc ... deconcat', neuronx-cc 2.29). Not shipped.
K62_V3_MIN_N = int(os.environ.get("BOLTZ_NEURON_K62_V3_MIN_N", "0"))

_k62 = None
_compiled = {}
_compiled_v2 = {}
_compiled_v3 = {}
CALLS = {"k24": 0, "fallback": 0, "v2": 0, "v2_unsupported": 0, "v3": 0, "v3_unsupported": 0}


def _kernel():
    global _cte
    if _cte is None:
        from torch_neuronx import wrap_nki
        from boltz_neuron.k24nkilib.core.attention.attention_cte import attention_cte
        _cte = wrap_nki(attention_cte)
    return _cte


def _kernel_v2():
    global _v2
    if _v2 is None:
        from torch_neuronx import wrap_nki
        from boltz_neuron.k24v2_kernel import k24v2_attention
        _v2 = wrap_nki(k24v2_attention)
    return _v2

def _kernel_v3():
    global _v3
    if _v3 is None:
        from torch_neuronx import wrap_nki
        from boltz_neuron.k24v3_kernel import k24v3_attention
        _v3 = wrap_nki(k24v3_attention)
    return _v3


def _k62_kernel():
    global _k62
    if _k62 is None:
        from torch_neuronx import wrap_nki
        from boltz_neuron.k62_tri_attn_kernel import tri_attn_packed
        _k62 = wrap_nki(tri_attn_packed)
    return _k62[LNC]


def _k62_v3(J):
    return K62_V3_MIN_N > 0 and J >= K62_V3_MIN_N


def _k62_ok(ic, H, D, J=0):
    return K62 and D == 32 and ic % 4 == 0 and H % LNC == 0 and (J <= K62_MAX_N or _k62_v3(J))


_k62s = None


def _k62_call(qT, kT, v, pb, scale, H):
    """Dispatch one packed call: v3 (shifted softmax) when _k62_v3(J), else v1."""
    J = qT.shape[-1]
    if _k62_v3(J):
        global _k62s
        if _k62s is None:
            from torch_neuronx import wrap_nki
            from boltz_neuron.k62_tri_attn_kernel import tri_attn_shift
            _k62s = wrap_nki(tri_attn_shift)
        from boltz_neuron.k62_tri_attn_kernel import shift_bound
        return _k62s[LNC](qT, kT, v, pb, shift_bound(qT, kT, pb, H, scale), scale=scale)
    return _k62_kernel()(qT, kT, v, pb, scale=scale, bias_mode=K62_BIAS, pt=K62_PT)


def _k62_bias(bias, scale):
    return (bias / scale).to(torch.float32).contiguous()


def _kernel_opts(J):
    """K-25 kernel options for a sequence length J (passed as kernel kwargs, so they are in the compile cache key)."""
    dge = os.environ.get("BOLTZ_NEURON_K24_DGE", "none")
    pt = os.environ.get("BOLTZ_NEURON_K24_PT") or ("pe" if J <= _PT_PE_MAX_N else "dma")
    return {"k24_dge": dge, "k24_pt": pt}


def _core(q, k, v, bias, scale):
    """q, k, v: [I, H, J, D] (q unscaled); bias [H, J, J] fp32 incl. key mask. -> o [I, H, J, D]."""
    I, H, J, D = q.shape
    if _k62_ok(min(I, I_CHUNK), H, D, J) and I % min(I, I_CHUNK) == 0:

        pb = _k62_bias(bias, scale)
        outs = []
        for i0 in range(0, I, I_CHUNK):
            i1 = min(I, i0 + I_CHUNK)
            qb = q[i0:i1].transpose(0, 1).reshape(-1, J, D).transpose(1, 2).contiguous()
            kb = k[i0:i1].transpose(0, 1).reshape(-1, J, D).transpose(1, 2).contiguous()
            vb = v[i0:i1].transpose(0, 1).reshape(-1, J, D).contiguous()
            o = _k62_call(qb, kb, vb, pb, scale, H)
            outs.append(o.reshape(H, i1 - i0, J, D).transpose(0, 1))
        return torch.cat(outs, 0) if len(outs) > 1 else outs[0]
    cte = _kernel()[LNC]
    kw = _kernel_opts(J)
    pb = (bias / scale).to(torch.float32)               # kernel computes scale * (QK + bias)
    if BIAS_PREC == "hilo":
        # hi = exactly bf16-representable part of the fp32 bias; lo = the remainder (stored bf16 by the kernel).
        # NOT a bf16 round trip: neuronx-cc folds fp32->bf16->fp32 into a no-op inside a compiled graph, which
        # silently made lo == 0 (measured).
        pb = pb.contiguous()
        if SPLIT == "bitmask":
            hi = (pb.view(torch.int32) & -65536).view(torch.float32)
        else:   # Veltkamp split (C = 2^16 + 1): plain fp32 arithmetic, hi keeps the top 8 mantissa bits (bf16-exact)
            c = pb * 65537.0
            hi = c - (c - pb)
        kw["position_bias_lo"] = (pb - hi).contiguous()
        pb = hi
    pb = pb.contiguous()
    outs = []
    for i0 in range(0, I, I_CHUNK):
        i1 = min(I, i0 + I_CHUNK)
        qb = q[i0:i1].transpose(0, 1).reshape(-1, J, D).contiguous()                 # head-major batch
        kb = k[i0:i1].transpose(0, 1).reshape(-1, J, D).transpose(1, 2).contiguous()
        vb = v[i0:i1].transpose(0, 1).reshape(-1, J, D).contiguous()
        o = cte(qb, kb, vb, scale=scale, causal_mask=False, tp_q=True, tp_k=False, tp_out=TP_OUT,
                position_bias=pb, bias_heads=H, **kw)
        if TP_OUT:
            o = o.transpose(1, 2)
        outs.append(o.reshape(H, i1 - i0, J, D).transpose(0, 1))
    return torch.cat(outs, 0) if len(outs) > 1 else outs[0]


def _forward_fn(x, mask, ln_w, ln_b, w_tri, w_q, w_k, w_v, w_g, w_o, starting: bool, inf: float, H: int, D: int):
    """Pure function of the inputs and weights (so one compiled graph serves every layer)."""
    if not starting:
        x = x.transpose(-2, -3)
        mask = mask.transpose(-1, -2)
    x = torch.nn.functional.layer_norm(x, (x.shape[-1],), ln_w.to(x.dtype), ln_b.to(x.dtype), 1e-5)
    x0 = x[0]
    I, J = x0.shape[0], x0.shape[1]
    tri = torch.nn.functional.linear(x0, w_tri).permute(2, 0, 1)        # [H, J, J] (bf16, as stock)
    m = mask[0]
    m_tok = m.amax(0)
    real_rows = m.amax(1) > 0
    bias = tri.float() + (inf * (m_tok.float() - 1.0))[None, None, :]
    q = torch.nn.functional.linear(x0, w_q).view(I, J, H, D).permute(0, 2, 1, 3)
    k = torch.nn.functional.linear(x0, w_k).view(I, J, H, D).permute(0, 2, 1, 3)
    v = torch.nn.functional.linear(x0, w_v).view(I, J, H, D).permute(0, 2, 1, 3)
    o = _core(q, k, v, bias, 1.0 / math.sqrt(D))
    vmean = v.float().mean(dim=2, keepdim=True).to(o.dtype).expand_as(v)
    o = torch.where(real_rows[:, None, None, None], o, vmean)
    o = o.permute(0, 2, 1, 3)
    g = torch.sigmoid(torch.nn.functional.linear(x0, w_g)).view(I, J, H, D)
    o = (o.to(g.dtype) * g).reshape(I, J, H * D)
    out = torch.nn.functional.linear(o, w_o)[None]
    if not starting:
        out = out.transpose(-2, -3)
    return out


def _forward_fn_v2(x, mask, ln_w, ln_b, w_tri, w_q, w_k, w_v, w_g, w_o, starting: bool, inf: float, H: int, D: int):
    """K-28 layout variant: project q/k/v/g straight into the kernel's chunked head-major layout
    [nchunk, H, ic, J, D] (one einsum each), so every kernel input is a contiguous view (no per-chunk transpose +
    copy), multiply the gate in that layout, and contract (h, d) in the output projection directly (no permute back).
    Numerically the same ops as _forward_fn."""
    if not starting:
        x = x.transpose(-2, -3)
        mask = mask.transpose(-1, -2)
    x = torch.nn.functional.layer_norm(x, (x.shape[-1],), ln_w.to(x.dtype), ln_b.to(x.dtype), 1e-5)
    x0 = x[0]
    I, J, C = x0.shape
    ic = I_CHUNK if I % I_CHUNK == 0 else (32 if I % 32 == 0 else I)
    nc = I // ic
    xc = x0.view(nc, ic, J, C)
    tri = torch.nn.functional.linear(x0, w_tri).permute(2, 0, 1)
    m = mask[0]
    real_rows = m.amax(1) > 0
    bias = tri.float() + (inf * (m.amax(0).float() - 1.0))[None, None, :]
    k62 = _k62_ok(ic, H, D, J)
    if k62:
        q = torch.einsum("cijk,hdk->chidj", xc, w_q.view(H, D, C))       # [nc, H, ic, D, J] (K-62 kernel takes q^T)
    else:
        q = torch.einsum("cijk,hdk->chijd", xc, w_q.view(H, D, C))       # [nc, H, ic, J, D]
    v = torch.einsum("cijk,hdk->chijd", xc, w_v.view(H, D, C))
    k = torch.einsum("cijk,hdk->chidj", xc, w_k.view(H, D, C))           # [nc, H, ic, D, J]
    g = torch.sigmoid(torch.einsum("cijk,hdk->chijd", xc, w_g.view(H, D, C)))
    scale = 1.0 / math.sqrt(D)
    outs = []
    if k62:

        pb = _k62_bias(bias, scale)
        for c in range(nc):
            o = _k62_call(q[c].reshape(H * ic, D, J), k[c].reshape(H * ic, D, J), v[c].reshape(H * ic, J, D), pb,
                          scale, H)
            outs.append(o.view(1, H, ic, J, D))
    else:
        cte = _kernel()[LNC]
        kw = _kernel_opts(J)
        pb = (bias / scale).to(torch.float32).contiguous()
    for c in range(0 if k62 else nc):
        o = cte(q[c].reshape(H * ic, J, D), k[c].reshape(H * ic, D, J), v[c].reshape(H * ic, J, D), scale=scale,
                causal_mask=False, tp_q=True, tp_k=False, position_bias=pb, bias_heads=H, **kw)
        outs.append(o.view(1, H, ic, J, D))
    o = torch.cat(outs, 0) if nc > 1 else outs[0]                         # [nc, H, ic, J, D]
    rr = real_rows.view(nc, 1, ic, 1, 1)
    o = torch.where(rr, o, v.float().mean(dim=3, keepdim=True).to(o.dtype).expand_as(o))
    o = o.to(g.dtype) * g
    out = torch.einsum("chijd,ohd->cijo", o, w_o.view(-1, H, D)).reshape(1, I, J, -1)
    if not starting:
        out = out.transpose(-2, -3)
    return out


# K-28: v2 (project straight into the kernel's chunked layout, no per-chunk copies) vs v1, measured per module
# (layer 0/31, trn2 LNC=2): end node v2 1.02-1.13x faster at 384-1,024; start node v2 slower at 384 (13.0 vs 9.0 ms),
# same at 544-704, 1.01x at 1,024. "auto" = v2 for the end node at any N and for the start node at N >= 1,024.
LAYOUT = os.environ.get("BOLTZ_NEURON_K24_LAYOUT", "auto")


def _layout_for(starting, J):
    if LAYOUT in ("v1", "v2"):
        return LAYOUT
    return "v2" if (not starting or J >= 1024) else "v1"

def _v2_chunk(I):
    """Rows per v2 kernel call (the same rule as _forward_fn_v2)."""
    return I_CHUNK if I % I_CHUNK == 0 else (32 if I % 32 == 0 else I)


def _use_v2(J, H, D):
    """(use the v2 kernel for this graph, reason if not). Decided before tracing, from static shapes only."""
    if IMPL != "v2":
        return False, "BOLTZ_NEURON_K24_IMPL != v2"
    return k24v2.supported(J, D, H, _v2_chunk(J))


def _forward_fn_k24v2(x, mask, ln_w, ln_b, w_tri, w_q, w_k, w_v, w_g, w_o, starting: bool, inf: float, H: int,
                      D: int):
    """K-24 v2 graph (BOLTZ_NEURON_K24_IMPL=v2): the projections straight into the v2 kernel's layouts
    (q^T, k^T [nc, H, ic, D, J], v [nc, H, ic, J, D]), the stabiliser m (k24v2.stabiliser_from_norms, O(B J D)),
    the bias transposed once per call (biasT [H, k, q] bf16; V2_BIAS=exact: not divided by scale), and the gate /
    output projection on the kernel's output layout (V2_NORM=pe: o [nc, H, ic, J, D] as _forward_fn_v2; dve: O^T
    [nc, H, ic, D, J]). Same math as _forward_fn; padded rows -> uniform average of v, as there."""
    if not starting:
        x = x.transpose(-2, -3)
        mask = mask.transpose(-1, -2)
    x = torch.nn.functional.layer_norm(x, (x.shape[-1],), ln_w.to(x.dtype), ln_b.to(x.dtype), 1e-5)
    x0 = x[0]
    I, J, C = x0.shape
    ic = _v2_chunk(I)
    nc = I // ic
    xc = x0.view(nc, ic, J, C)
    tri = torch.nn.functional.linear(x0, w_tri)                          # [q, k, H] (bf16, as stock)
    m = mask[0]
    real_rows = m.amax(1) > 0
    key_ok = m.amax(0) > 0
    kbias = inf * (key_ok.float() - 1.0)                                 # key mask, folded into the bias
    scale = 1.0 / math.sqrt(D)
    bmax = (tri.float() + kbias[None, :, None]).amax(1).transpose(0, 1)  # [H, q]: max over keys of bias[h, q, :]
    biasT = tri.permute(2, 1, 0).float() + kbias[None, :, None]                          # [H, k, q]
    biasT = (biasT if V2_BIAS == "exact" else biasT / scale).to(torch.bfloat16)          # exact: tri is bf16
    qT = torch.einsum("cijk,hdk->chidj", xc, w_q.view(H, D, C))          # [nc, H, ic, D, J]
    kT = torch.einsum("cijk,hdk->chidj", xc, w_k.view(H, D, C))
    v = torch.einsum("cijk,hdk->chijd", xc, w_v.view(H, D, C))           # [nc, H, ic, J, D]
    tp = V2_NORM == "pe"                                                 # kernel output q-major o [B, J, D]
    g = torch.sigmoid(torch.einsum("cijk,hdk->" + ("chijd" if tp else "chidj"), xc, w_g.view(H, D, C)))
    qn = qT.float().pow(2).sum(-2).sqrt()                                # [nc, H, ic, J]
    kn = kT.float().pow(2).sum(-2).sqrt()
    negm = (-k24v2.stabiliser_from_norms(qn, kn, bmax, key_ok, scale) / scale).to(qT.dtype)
    kern = _kernel_v2()[LNC]
    dge = _kernel_opts(J)["k24_dge"]
    outs = []
    for c in range(nc):
        o = kern(qT[c].reshape(H * ic, D, J), kT[c].reshape(H * ic, D, J), v[c].reshape(H * ic, J, D),
                 negm[c].reshape(H * ic, 1, J), biasT, scale=scale, norm=V2_NORM, bias_dve=V2_BIAS_DVE, dge=dge,
                 rowtile=V2_ROWTILE, bias_exact=V2_BIAS == "exact")
        outs.append(o.view(1, H, ic, J, D) if tp else o.view(1, H, ic, D, J))
    o = torch.cat(outs, 0) if nc > 1 else outs[0]                         # [nc, H, ic, J, D] (O^T: .., D, J)
    rr = real_rows.view(nc, 1, ic, 1, 1)
    vmean = v.float().mean(dim=3, keepdim=True)                           # [nc, H, ic, 1, D]
    o = torch.where(rr, o, (vmean if tp else vmean.transpose(-1, -2)).to(o.dtype).expand_as(o))
    o = o.to(g.dtype) * g
    out = torch.einsum(("chijd" if tp else "chidj") + ",ohd->cijo", o, w_o.view(-1, H, D)).reshape(1, I, J, -1)
    if not starting:
        out = out.transpose(-2, -3)
    return out


def _v3_plan():
    """k24v3_kernel's plan() / sbuf_bytes() without nki: the kernel file imported against nki_strict's stand-in nki
    (pure Python; sys.modules restored), so the host rule is the kernel's own arithmetic."""
    global _v3_plan_mod
    if _v3_plan_mod is None:
        from boltz_neuron import nki_strict
        _v3_plan_mod = nki_strict.load_kernel_module(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "k24v3_kernel.py"))
    return _v3_plan_mod


def v3_fit(J, ic, unit, s_bufs=1, pv_bufs=2, tp_bufs=1, t_bufs=2, pv="pt"):
    """(one v3 call of ic pair rows at N = J fits the PSUM bank map and the SBUF budget, reason if not)."""
    KK = _v3_plan()
    kw = f"unit={unit} s_bufs={s_bufs} pv_bufs={pv_bufs} tp_bufs={tp_bufs} t_bufs={t_bufs} pv={pv}"
    try:
        KK.plan(ic, J, unit=unit, s_bufs=s_bufs, pv_bufs=pv_bufs, tp_bufs=tp_bufs, pv=pv)
    except AssertionError as e:
        return False, f"N={J} {kw}: k24v3_kernel.plan rejects it (PSUM banks / shape: {e})"
    sb = KK.sbuf_bytes(J, ic, unit, t_bufs=t_bufs, pv_bufs=pv_bufs)[1]
    if sb > V3_SBUF_MAX:
        return False, f"N={J} rows={ic} {kw}: SBUF {sb} > {V3_SBUF_MAX} B per partition"
    return True, ""


def v3_supported(J, D, H, ic, lnc=None, inf=1e9):
    """(the v3 kernel supports this call shape with the configured V3_* knobs, reason if not); the budget is
    k24v3_kernel.plan / sbuf_bytes themselves (v3_fit)."""
    lnc = LNC if lnc is None else lnc
    if D != 32:
        return False, f"D={D} (v3: 32)"
    if H != 4:
        return False, f"H={H} (v3: 4, one head pair per core)"
    if lnc != 2:
        return False, f"LNC={lnc} (v3: 2)"
    if J % 32 or not 32 <= J <= V3_MAX_N:
        return False, f"N={J} (v3: a multiple of 32, 32..{V3_MAX_N})"
    if ic < 1:
        return False, f"rows per call {ic}"
    if inf != 1e9:
        return False, f"inf={inf} (the kernel folds the key mask with 1e9)"
    return v3_fit(J, ic, _v3_unit(J), V3_S_BUFS, V3_PV_BUFS, V3_TP_BUFS, V3_T_BUFS, V3_PV)


def _v3_unit(J):
    if V3_UNIT != "auto":
        return V3_UNIT
    return "row" if J <= V3_ROW_MAX_N else "chunk"


def _v3_chunk(I):
    """Rows per v3 kernel call: min(I, V3_I_CHUNK) when V3_I_CHUNK is set and that divides I, else the v2 rule."""
    if V3_I_CHUNK:
        ic = min(I, V3_I_CHUNK)
        if I % ic == 0:
            return ic
    return _v2_chunk(I)


def _use_v3(J, H, D, inf=1e9):
    """(use the v3 kernel for this graph, reason if not). Decided before tracing, from static shapes only."""
    if IMPL != "v3":
        return False, "BOLTZ_NEURON_K24_IMPL != v3"
    if J <= K62_MAX_N:
        return False, f"N={J} <= K62_MAX_N={K62_MAX_N} (K-62 / current kernel)"
    return v3_supported(J, D, H, _v3_chunk(J), inf=inf)


def _forward_fn_k24v3(x, mask, ln_w, ln_b, w_tri, w_q, w_k, w_v, w_g, w_o, starting: bool, inf: float, H: int,
                      D: int):
    """K-24 v3 graph (BOLTZ_NEURON_K24_IMPL=v3): LayerNorm, tri = linear(x, w_tri), one fused projection
    x @ k24v3_ref.fused_weight(q, k, v, g)^T straight into the per-call layout, the kernel (softmax core and sigmoid
    gate, k24v3_kernel.k24v3_attention), linear_o. The ending node is not transposed: the kernel reads the
    untransposed qkvg [J, rows, F] and tri [k, q, H] (transposed=True) and writes out [J, rows, H D]. Same math as
    _forward_fn; padded rows -> uniform mean of v over all keys (the kernel's rows mask)."""
    x = torch.nn.functional.layer_norm(x, (x.shape[-1],), ln_w.to(x.dtype), ln_b.to(x.dtype), 1e-5)
    x0 = x[0]
    A, Bn, C = x0.shape                                  # starting: [i, j]; ending: [j, i] (the untransposed frame)
    m = mask[0]
    if starting:
        I, J = A, Bn
        tok, rows = m.amax(0), m.amax(1)
    else:
        J, I = A, Bn
        tok, rows = m.amax(1), m.amax(0)
    ic = _v3_chunk(I)
    nc = I // ic
    tok = (tok > 0).float().view(1, J)
    rows = (rows > 0).float().view(nc, 1, ic)
    tri = torch.nn.functional.linear(x0, w_tri).to(torch.bfloat16)                       # [A, Bn, H]
    wf = k24v3_ref.fused_weight(w_q, w_k, w_v, w_g, H)                                   # [4 H D, C]
    if starting:
        qkvg = torch.nn.functional.linear(x0.view(nc, ic, J, C), wf)                     # [nc, ic, J, F]
    else:
        qkvg = torch.nn.functional.linear(x0.view(J, nc, ic, C).transpose(0, 1), wf)     # [nc, J, ic, F]
    qkvg = qkvg.to(torch.bfloat16)
    kern = _kernel_v3()[LNC]
    dge = _kernel_opts(J)["k24_dge"]
    kw = dict(unit=_v3_unit(J), s_bufs=V3_S_BUFS, pv_bufs=V3_PV_BUFS, tp_bufs=V3_TP_BUFS, t_bufs=V3_T_BUFS,
              tp_evict=V3_TP_EVICT, bias_add=V3_BIAS_ADD, sq_engine=V3_SQ_ENGINE, dge=dge, gate_engine=V3_GATE,
              pv=V3_PV, gate_mul=V3_GATE_MUL, dma=V3_DMA)
    outs = [kern(qkvg[c], tri, tok, rows[c], scale=1.0 / math.sqrt(D), transposed=not starting, **kw)
            for c in range(nc)]
    o = torch.cat(outs, 0 if starting else 1) if nc > 1 else outs[0]                     # [A, Bn, H D]
    return torch.nn.functional.linear(o.to(w_o.dtype), w_o)[None]


def _graph_fn(starting, J, H, D, inf=1e9):
    """The graph function for one (node, N): v3 / v2 when requested and supported, else the current kernel's layout."""
    ok, why = _use_v3(J, H, D, inf)
    if ok:
        return _forward_fn_k24v3
    if IMPL == "v3":
        CALLS["v3_unsupported"] += 1
        print(f"[boltz-neuron] K-24 v3: not used for N={J} ({why})", flush=True)
    ok, why = _use_v2(J, H, D)
    if ok:
        return _forward_fn_k24v2
    if IMPL == "v2":
        CALLS["v2_unsupported"] += 1
        print(f"[boltz-neuron] K-24 v2: current kernel for N={J} ({why})", flush=True)
    return _forward_fn_v2 if _layout_for(starting, J) == "v2" else _forward_fn


_outer_cache = {}
# Off-box compile-only runs (TORCH_NEURONX_COMPILE_ONLY=1, tutorial #134) give device tensors placeholder data, so the
# device->host check below would read garbage (measured 2026-12-16: k24_bench at 960 fell back to stock attention,
# compiling graphs the device never runs). There a device mask is taken to be Boltz's token pair mask (an outer
# product: every trunk / MSA / template / confidence layer); CPU masks are still checked.
_COMPILE_ONLY = os.environ.get("TORCH_NEURONX_COMPILE_ONLY", "0") == "1"


def _is_outer_product(mask):
    """True if mask[0] == m_row[:, None] * m_col[None, :] for 0/1 vectors (Boltz's token pair mask). Cached per
    tensor (all trunk/MSA/template/confidence layers share one mask tensor), so the device->host check runs once."""
    # Keyed on the tensor object (kept alive by the cache, so its id cannot be reused). Masks are not modified in
    # place in Boltz inference, and inference tensors have no version counter.
    if _COMPILE_ONLY and mask.device.type != "cpu":
        return True
    key = id(mask)
    r = _outer_cache.get(key)
    if r is None or r[1] is not mask:
        m = mask[0].float()
        r = bool(torch.equal(m, m.amax(1)[:, None] * m.amax(0)[None, :]))
        # keep the tensor alive with its entry so its storage (and data_ptr) cannot be reused for another mask
        r = (r, mask)
        if len(_outer_cache) > 64:
            _outer_cache.clear()
        _outer_cache[key] = r
    return r[0]


def _res_wrap(fn):
    def f(x, mask, *a):
        return x + fn(x, mask, *a)
    return f


_STOCK_ABOVE_N = int(os.environ.get("BOLTZ_NEURON_STOCK_ABOVE_N", "0"))   # K-54, see patches.py


def _stock_big(x):
    """K-54/K-56: same rule as patches._big (depth-aware); patches is imported as a top-level module by preamble."""
    P = sys.modules.get("patches")
    if P is not None and hasattr(P, "_big"):
        return P._big(x)
    return _STOCK_ABOVE_N and x.shape[-2] > _STOCK_ABOVE_N


def forward(self, x, mask=None, chunk_size=None, use_kernels=False, residual=False):
    """Drop-in for TriangleAttention.forward on the neuron device (batch 1)."""
    if _stock_big(x):
        o = self._k24_stock_forward(x, mask=mask, chunk_size=chunk_size if chunk_size else 128, use_kernels=use_kernels)
        return x + o if residual else o
    if x.device.type != "neuron" or x.shape[0] != 1 or self.mha.linear_g is None:
        CALLS["fallback"] += 1
        if CALLS["fallback"] == 1:
            print(f"[boltz-neuron] K-24 tri-attn: stock fallback (device={x.device.type}, batch={x.shape[0]})", flush=True)
        o = self._k24_stock_forward(x, mask=mask, chunk_size=chunk_size, use_kernels=use_kernels)
        return x + o if residual else o
    if mask is None:
        mask = x.new_ones(x.shape[:-1])
    elif not _is_outer_product(mask):
        # e.g. the affinity module's receptor/ligand cross mask: the key mask depends on the row, so it cannot be
        # folded into the shared per-head bias. Use stock attention for those modules.
        CALLS["fallback"] += 1
        if CALLS["fallback"] == 1:
            print("[boltz-neuron] K-24 tri-attn: stock fallback (pair mask is not an outer product)", flush=True)
        o = self._k24_stock_forward(x, mask=mask, chunk_size=chunk_size, use_kernels=use_kernels)
        return x + o if residual else o
    CALLS["k24"] += 1
    key = (bool(self.starting), tuple(x.shape), x.dtype, bool(residual))
    fn = _compiled.get(key)
    if fn is None:
        base = _graph_fn(bool(self.starting), x.shape[1], int(self.mha.no_heads), int(self.mha.c_hidden),
                         float(self.inf))
        fn = torch.compile(_res_wrap(base) if residual else base, backend="neuron", fullgraph=True, dynamic=False)
        _compiled[key] = fn
        _compiled_v2[key] = base is _forward_fn_k24v2
        _compiled_v3[key] = base is _forward_fn_k24v3
        print(f"[boltz-neuron] K-24 tri-attn: compiling graph starting={key[0]} shape={key[1]}"
              + (f" ({base.__name__})" if IMPL in ("v2", "v3") else ""), flush=True)
    CALLS["v2"] += int(_compiled_v2.get(key, False))
    CALLS["v3"] += int(_compiled_v3.get(key, False))
    mha = self.mha
    return fn(x, mask.to(x.dtype), self.layer_norm.weight, self.layer_norm.bias, self.linear.weight,
              mha.linear_q.weight, mha.linear_k.weight, mha.linear_v.weight, mha.linear_g.weight, mha.linear_o.weight,
              bool(self.starting), float(self.inf), int(mha.no_heads), int(mha.c_hidden))
