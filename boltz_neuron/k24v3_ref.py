"""K-24 v3 reference numerics (tutorial #79, plan step 2). CPU only (torch), no nki.

One triangle-attention call's softmax core plus gate, in the natural layouts the v3 kernel reads and writes:
    q, k, v, g  [I, J, H*D]  projection outputs (linear(x0, W)), bf16 on the device; g = sigmoid(linear_g(x0))
    tri         [J, J, H]    linear(x0, w_tri) in its natural layout [q, k, h] (bf16, as stock)
    tok         [J] bool     token mask: the key mask folded into the shared bias, as k24_tri_attn does
    rows        [I] bool     real rows i (mask[0].amax(1) > 0); padded rows give the uniform average of v
    out         [I, J, H*D]  o * g, the layout linear_o consumes
(For the ending node the caller transposes x and the mask first, as k24_tri_attn._forward_fn; module_inputs does.)

exact()     fp64 stock Boltz TriangleAttention semantics, with masks and padded rows treated as
            k24_tri_attn._core / _forward_fn treat them. Real rows: softmax over the real keys of
            scale q.k + tri. Padded rows: the uniform mean of v over all J keys. Stock fp32 gives the same
            because every key sits at -1e9 and the fp32 spacing at 1e9 is 64.
v3()        v3's op order and rounding, per (i, h), with keys k on partitions and queries q on the free axis:
  1. Q, K, V, g in bf16 (as given). The bound b[i, h, q] = scale |q| max_{real k} |k| is computed in fp32 from them.
  2. S^T[k, q] = sum_d K[k, d] Q[q, d]                          PE into fp32 PSUM. Products of bf16 are exact.
     bound_via="pe": [K | 1] . [Q | bf16(-b / scale)], so the bound enters PSUM through a 33rd contraction row
     (which rules out K-62's 4 x 32-row PE packing of D = 32).
  3. T = S^T + biasT[h][k, q]                                   DVE fp32 add. The resident fp32 bias is
     biasT = (bias - max_{real k} bias[h, q, :] - offset) / scale, shifted by the exact shared row max.
  4. bound_via="dve": T = T - fp32(b / scale)                   DVE fp32, the shift subtraction
  5. P^T = bf16(exp(fp32(scale * T)))                           ACT, fp32 in, bf16 out (round to nearest even)
  6. [O | l][q] = sum over 128-key tiles of P^T[tile]^T [V | 1][tile]   PE, fp32 PSUM accumulate across tiles.
     denom="ones": l is the ones column of V' = [V | 1]. denom="matmul": l from a separate ones-vector matmul.
     Both sum the bf16 P in fp32, so they agree to fp32 summation order.
  7. r = 1 / max(l, l_floor); o = fp32(O * r)                   DVE (l_floor=None: no guard, l = 0 gives NaN)
     o_bf16=True (k24v3_kernel pv="vstat"): O and l are rounded to bf16 first (O'^T leaves PSUM as bf16 and is
     PE-transposed back), also for padded rows: o = bf16(sum_j v) * (1 / bf16(J))
  8. out = bf16(o * g)                                          DVE, one rounding (gate="fused"); gate="torch" is
                                                                bf16(bf16(o) * g), as the current torch glue
     padded rows: out = bf16(mean_j v * g)                      (gate="torch": bf16(bf16(mean) * g))
  The largest exp argument of a row is then -gap - offset (bound on) or exc - offset (bound off), with
  gap = max bias + b - max(score) >= 0 and exc = max(score) - max bias (scripts/k24v3_stats.py measures both).
  offset is a constant folded into the resident bias. K-62 shift_bound's margin 60 is offset = -60.
cte_like()  the current attention_cte fork's numerics, as the baseline. bias' = bf16(bias / scale) enters PSUM by
            identity matmul and QK accumulates in fp32. Then the exact fp32 row max, P = exp(scale S - scale m) with
            bf16 P for PV and the fp32 row sum for l, o = bf16(O / l), and torch glue: vmean rows, then bf16(o * g).

Module wrappers for tests: module_inputs() does _forward_fn's LayerNorm / projections in bf16, exact_module() is the
whole stock module in fp64, and module_out() applies linear_o. k62_torch_helpers() loads K-62's shift_bound /
shift_gap without nki. fused_weight / fuse / unfuse: the kernel's fused q / k / v / g column order;
Emulated: the kernel's I/O contract on CPU (k24_tri_attn graph tests).
"""
import ast
import math
import os

import torch

L_FLOOR = 2.0 ** -115     # denominator guard (as k24v2_kernel)
KT = 128                  # keys per PE tile / PSUM accumulate step
BF16 = torch.bfloat16
F32 = torch.float32
F64 = torch.float64


def split_heads(t, H):
    """[I, J, H*D] -> [I, H, J, D] (a view)."""
    I, J, HD = t.shape
    return t.view(I, J, H, HD // H).permute(0, 2, 1, 3)


def merge_heads(t):
    """[I, H, J, D] -> [I, J, H*D]."""
    I, H, J, D = t.shape
    return t.permute(0, 2, 1, 3).reshape(I, J, H * D)


def full_bias(tri, tok, inf=1e9):
    """bias[h, q, k] fp32 = tri + inf * (tok[k] - 1), as k24_tri_attn._forward_fn ([H, J, J])."""
    return tri.permute(2, 0, 1).float() + (inf * (tok.float() - 1.0))[None, None, :]


def bound(q, k, tok, H):
    """b[i, h, q] = scale |q| max_{real k} |k| (fp32) from q, k [I, J, H*D]: the Cauchy-Schwarz term of K-62's
    shift_bound, so max_k scale q.k <= b."""
    qh, kh = split_heads(q, H), split_heads(k, H)
    return _bound(qh, kh, tok, 1.0 / math.sqrt(qh.shape[-1]))


def _bound(qh, kh, tok, scale):
    qn = qh.float().pow(2).sum(-1).sqrt()                                    # [I, H, J]
    kn = (kh.float().pow(2).sum(-1).sqrt() * tok.float()).amax(-1, keepdim=True)
    return scale * qn * kn


def _vmean(vh):
    return vh.float().mean(dim=2, keepdim=True)                              # [I, H, 1, D] over all J keys


# ---------------------------------------------------------------- fp64 reference


def exact(q, k, v, g, tri, tok, rows, H, inf=1e9, g_pre=False):
    """fp64 stock semantics -> out [I, J, H*D] (fp64). g_pre: g is linear_g's output, the gate is sigmoid(g)."""
    if g_pre:
        g = torch.sigmoid(g.to(F64))
    qh, kh, vh = (split_heads(t.to(F64), H) for t in (q, k, v))
    D = qh.shape[-1]
    scale = 1.0 / math.sqrt(D)
    s = scale * torch.einsum("ihqd,ihkd->ihqk", qh, kh) + tri.to(F64).permute(2, 0, 1)[None]
    s = s.masked_fill(~tok.view(1, 1, 1, -1), -math.inf)
    o = torch.einsum("ihqk,ihkd->ihqd", torch.softmax(s, -1), vh)
    o = torch.where(rows.view(-1, 1, 1, 1), o, vh.mean(dim=2, keepdim=True).expand_as(o))
    return merge_heads(o) * g.to(F64)


# ---------------------------------------------------------------- v3 emulator


def v3_shift(q, k, tri, tok, H, bound_on=True, offset=0.0):
    """The v3 stabiliser pieces: (biasT [H, k, q] fp32, b [I, H, q] fp32 or None). biasT is the resident bias,
    already shifted by the exact per-(h, q) max over the real keys plus offset, and divided by scale."""
    D = q.shape[-1] // H
    scale = 1.0 / math.sqrt(D)
    bias = full_bias(tri, tok)                                               # [H, q, k] fp32
    any_real = bool(tok.any())
    mb = bias.masked_fill(~tok.view(1, 1, -1), -math.inf).amax(-1) if any_real else torch.zeros(bias.shape[:2])
    biasT = ((bias - mb[..., None] - offset) / scale).transpose(1, 2).contiguous()     # [H, k, q] fp32
    b = _bound(split_heads(q, H), split_heads(k, H), tok, scale) if bound_on else None
    return biasT, b


def v3(q, k, v, g, tri, tok, rows, H, bound_on=True, bound_via="pe", denom="ones", offset=0.0, l_floor=L_FLOOR,
       gate="fused", detail=False, shift="bias", g_pre=False, o_bf16=False):
    """v3 numerics -> out [I, J, H*D] bf16 (see the module docstring). detail=True also returns a dict with l,
    the per-row largest exp argument and the raw (pre-padded-row) core output.
    shift="row" (the k24v3_kernel form): the resident bias is not shifted (biasT = bias / scale) and the whole shift,
    (max_{real k} bias + offset) / scale + b / scale, enters PSUM as one bf16 value per (i, h, q) through the 33rd
    contraction row ([K | 1] . [Q | bf16(-shift)]); needs bound_on and bound_via="pe".
    g_pre=True: g is linear_g's output (pre-sigmoid) and the gate is bf16(sigmoid(fp32(g))), as the kernel computes
    it. o_bf16=True: O and l are rounded to bf16 before 1 / l, as the kernel's pv="vstat" does (padded rows too: a
    padded row is the PV of P = 1 over all J keys there)."""
    assert bound_via in ("pe", "dve") and denom in ("ones", "matmul") and gate in ("fused", "torch")
    assert shift in ("bias", "row") and (shift == "bias" or (bound_on and bound_via == "pe")), (shift, bound_via)
    if g_pre:
        g = torch.sigmoid(g.to(BF16).float()).to(BF16)
    qh, kh, vh = (split_heads(t.to(BF16), H) for t in (q, k, v))
    I, _, J, D = qh.shape
    scale = 1.0 / math.sqrt(D)
    biasT, b = v3_shift(q.to(BF16), k.to(BF16), tri, tok, H, bound_on, offset)
    if shift == "row":
        bias = full_bias(tri, tok)
        mb = (bias.masked_fill(~tok.view(1, 1, -1), -math.inf).amax(-1) if bool(tok.any())
              else torch.zeros(bias.shape[:2]))                                # [H, q]
        biasT = (bias / scale).transpose(1, 2).contiguous()                     # [H, k, q] fp32, unshifted
        row = (-((mb[None] + offset) / scale + b / scale)).to(BF16).float()     # [I, H, q]
    qf, kf, vf = qh.float(), kh.float(), vh.float()
    # 2. S^T [I, H, k, q] in fp32 PSUM (one PE pass: contraction D or D + 1 <= 128)
    sT = torch.einsum("ihkd,ihqd->ihkq", kf, qf)
    if shift == "row":
        sT = sT + row[:, :, None, :]
    elif b is not None and bound_via == "pe":
        sT = sT + (-b / scale).to(BF16).float()[:, :, None, :]           # 1 * bf16(-b / scale), fp32 accumulate
    # 3. fp32 bias add (DVE)
    t = sT + biasT[None]
    # 4. the shift subtraction (DVE)
    if b is not None and bound_via == "dve":
        t = t - (b / scale)[:, :, None, :]
    # 5. exp on ACT: fp32 in, bf16 P^T out
    arg = scale * t
    pT = torch.exp(arg).to(BF16).float()
    # 6. PV with V' = [V | 1], fp32 PSUM accumulate over 128-key tiles
    num = torch.zeros(I, H, J, D, dtype=F32)
    den = torch.zeros(I, H, J, dtype=F32)
    for k0 in range(0, J, KT):
        pt = pT[:, :, k0:k0 + KT, :]                                         # [I, H, kt, q]
        if denom == "ones":
            vo = torch.cat([vf[:, :, k0:k0 + KT, :], torch.ones_like(vf[:, :, k0:k0 + KT, :1])], -1)
            part = torch.einsum("ihkq,ihkd->ihqd", pt, vo)
            num = num + part[..., :D]
            den = den + part[..., D]
        else:
            num = num + torch.einsum("ihkq,ihkd->ihqd", pt, vf[:, :, k0:k0 + KT, :])
            den = den + torch.einsum("ihkq,k->ihq", pt, torch.ones(pt.shape[2]))
    # 7. normalisation (DVE): r = 1 / max(l, floor)
    nm, dn = (num.to(BF16).float(), den.to(BF16).float()) if o_bf16 else (num, den)
    r = 1.0 / (dn.clamp(min=l_floor) if l_floor is not None else dn)
    o = nm * r[..., None]                                                    # fp32 [I, H, q, D]
    # 8. padded rows, gate
    if o_bf16:          # the kernel's padded row: [O | l] = sum over all J keys of [V | 1], rounded to bf16
        vm = vf.sum(dim=2, keepdim=True).to(BF16).float() * (1.0 / torch.tensor(float(J)).to(BF16).float())
    else:
        vm = _vmean(vh)
    o_rows = torch.where(rows.view(-1, 1, 1, 1), o, vm.expand_as(o))
    gb = g.to(BF16)
    if gate == "fused":
        out = (merge_heads(o_rows) * gb.float()).to(BF16)
    else:
        out = merge_heads(o_rows).to(BF16) * gb
    if not detail:
        return out
    real_k = tok.view(1, 1, -1, 1)
    amax = arg.masked_fill(~real_k, -math.inf).amax(2) if bool(tok.any()) else arg.amax(2)   # [I, H, q]
    return out, {"l": den, "arg_max": amax, "core": o, "bias_T": biasT, "b": b}


# ---------------------------------------------------------------- the kernel's layouts


def fused_weight(w_q, w_k, w_v, w_g, H=4):
    """[4 H D, C] weight of the fused projection in the kernel's column order (pair, part, head, d)."""
    HD, C = w_q.shape
    D = HD // H
    blocks = []
    for p in range(H // 2):
        for w in (w_q, w_k, w_v, w_g):
            blocks.append(w.view(H, D, C)[2 * p:2 * p + 2].reshape(2 * D, C))
    return torch.cat(blocks, 0)


def unfuse(qkvg, H=4):
    """Inverse of the fused column order: qkvg [..., 4 H D] -> q, k, v, g [..., H D] (standard (h, d) order)."""
    *lead, F = qkvg.shape
    D = F // (4 * H)
    t = qkvg.reshape(*lead, H // 2, 4, 2, D)                  # pair, part, head-in-pair, d
    return tuple(t[..., i, :, :].reshape(*lead, H * D) for i in range(4))


def fuse(q, k, v, g, H=4):
    """q, k, v, g [..., H D] -> qkvg [..., 4 H D] in the kernel's column order."""
    *lead, HD = q.shape
    D = HD // H
    parts = [t.reshape(*lead, H // 2, 2, D) for t in (q, k, v, g)]
    return torch.stack(parts, -3).reshape(*lead, 4 * HD)


class Emulated:
    """k24_tri_attn._kernel_v3() stand-in for CPU tests: kern[LNC](qkvg, tri, tok, rows, **kw) -> v3(shift="row",
    g_pre=True) in the kernel's HBM layouts (transposed=True: qkvg [J, I, F], tri [k, q, H], out [J, I, H D]);
    pv="vstat" -> o_bf16=True."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        return self

    def __call__(self, qkvg, tri, tok, rows, scale=1.0, transposed=False, offset=0.0, pv="pt", **kw):
        if transposed:
            qkvg, tri = qkvg.transpose(0, 1), tri.transpose(0, 1)
        I, J, F = qkvg.shape
        H = tri.shape[2]
        D = F // (4 * H)
        assert qkvg.dtype == BF16 and tri.dtype == BF16 and tuple(tri.shape) == (J, J, H), (qkvg.dtype, tri.shape)
        assert tok.dtype == F32 and tuple(tok.shape) == (1, J) and rows.dtype == F32 and tuple(rows.shape) == (1, I)
        assert abs(scale - 1.0 / math.sqrt(D)) < 1e-12, scale
        assert pv in ("pt", "vstat"), pv
        assert kw.get("gate_mul", "gps") in ("gps", "dve"), kw     # bit-identical either way: no emulator change
        assert kw.get("dma", "row") in ("row", "coalesced", "coalesced_hw"), kw       # the same, by construction
        self.calls.append({"rows": I, "J": J, "transposed": transposed, "pv": pv, **kw})
        q, k, v, g = unfuse(qkvg, H)
        out = v3(q, k, v, g, tri, tok.view(-1) > 0, rows.view(-1) > 0, H, shift="row", g_pre=True, offset=offset,
                 o_bf16=pv == "vstat")
        return out.transpose(0, 1).contiguous() if transposed else out


# ---------------------------------------------------------------- cte-like baseline


def cte_like(q, k, v, g, tri, tok, rows, H):
    """The attention_cte fork's numerics (bf16 bias' in PSUM, exact row max, bf16 P, fp32 row sum) plus the
    current torch glue -> out [I, J, H*D] bf16."""
    qh, kh, vh = (split_heads(t.to(BF16), H) for t in (q, k, v))
    D = qh.shape[-1]
    scale = 1.0 / math.sqrt(D)
    pb = (full_bias(tri, tok) / scale).to(BF16).float()                     # bf16 bias' (BIAS_PREC=bf16)
    s = pb[None] + torch.einsum("ihqd,ihkd->ihqk", qh.float(), kh.float())  # PSUM = I @ bias' + QK
    m = s.amax(-1, keepdim=True)
    p = torch.exp(scale * s + (-scale * m))                                  # ACT: exp(scale * in + bias)
    l = p.sum(-1, keepdim=True)                                              # fp32 reduce (pre-rounding)
    o = torch.einsum("ihqk,ihkd->ihqd", p.to(BF16).float(), vh.float()) * (1.0 / l)
    o = o.to(BF16)
    o = torch.where(rows.view(-1, 1, 1, 1), o, _vmean(vh).to(BF16).expand_as(o))
    return merge_heads(o) * g.to(BF16)


# ---------------------------------------------------------------- module wrappers


def module_inputs(x, mask, W, starting, dtype=BF16, rows=None, g_pre=False):
    """_forward_fn's front end: (q, k, v, g, tri, tok, real_rows) in natural layout, in `dtype` (bf16: the device's
    torch ops). x [1, N, N, C], mask [1, N, N]; W: dict ln_w, ln_b, w_tri, w_q, w_k, w_v, w_g (, w_o). rows: optional
    row indices i (in the node's frame) for q / k / v / g (tri always covers all J). g_pre=True returns linear_g's
    output (the kernel applies the sigmoid; pair with exact / v3(g_pre=True))."""
    if not starting:
        x = x.transpose(-2, -3)
        mask = mask.transpose(-1, -2)
    x = x.to(dtype)
    x = torch.nn.functional.layer_norm(x, (x.shape[-1],), W["ln_w"].to(dtype), W["ln_b"].to(dtype), 1e-5)
    x0 = x[0]
    m = mask[0]
    tok = m.amax(0) > 0
    real_rows = m.amax(1) > 0
    tri = torch.nn.functional.linear(x0, W["w_tri"].to(dtype))               # [q, k, H]
    xr = x0 if rows is None else x0[rows]
    proj = [torch.nn.functional.linear(xr, W[n].to(dtype)) for n in ("w_q", "w_k", "w_v", "w_g")]
    g = proj[3] if g_pre else torch.sigmoid(proj[3])
    rr = real_rows if rows is None else real_rows[rows]
    return proj[0], proj[1], proj[2], g, tri, tok, rr


def module_out(out, W, starting):
    """linear_o and the ending node's transpose back: [I, J, H*D] -> [1, I, J, C] (dtype of out)."""
    o = torch.nn.functional.linear(out, W["w_o"].to(out.dtype))[None]
    return o if starting else o.transpose(-2, -3)


def exact_module(x, mask, W, starting, H, inf=1e9):
    """The whole stock module in fp64 (LayerNorm, projections, exact(), linear_o) -> [1, N, N, C] fp64."""
    Wd = {n: t.to(F64) for n, t in W.items()}
    q, k, v, g, tri, tok, rows = module_inputs(x.to(F64), mask.to(F64), Wd, starting, dtype=F64)
    return module_out(exact(q, k, v, g, tri, tok, rows, H, inf), Wd, starting)


def weights_of(mod):
    """W dict from a boltz TriangleAttention module."""
    a = mod.mha
    return {"ln_w": mod.layer_norm.weight.detach(), "ln_b": mod.layer_norm.bias.detach(),
            "w_tri": mod.linear.weight.detach(), "w_q": a.linear_q.weight.detach(), "w_k": a.linear_k.weight.detach(),
            "w_v": a.linear_v.weight.detach(), "w_g": a.linear_g.weight.detach(), "w_o": a.linear_o.weight.detach()}


def rel_l2(a, ref):
    a, ref = a.to(F64), ref.to(F64)
    return float((a - ref).norm() / ref.norm().clamp(min=1e-300))


# ---------------------------------------------------------------- K-62 helpers


def k62_torch_helpers():
    """K-62's torch-side helpers (shift_bound, shift_gap) read from k62_tri_attn_kernel.py without importing nki:
    the two function definitions are compiled on their own. Returns {"shift_bound": f, "shift_gap": f}."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "k62_tri_attn_kernel.py")
    tree = ast.parse(open(path).read(), path)
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("shift_bound", "shift_gap")]
    assert len(fns) == 2, "k62_tri_attn_kernel.py: shift_bound / shift_gap not found"
    ns = {"torch": torch}
    exec(compile(ast.Module(body=fns, type_ignores=[]), path, "exec"), ns)
    return {"shift_bound": ns["shift_bound"], "shift_gap": ns["shift_gap"]}
