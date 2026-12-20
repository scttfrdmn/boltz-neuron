"""NKI kernels for the split triangle multiplication glue (SP-TUNE trimul-nki, tutorial #80; trnsci/trnsci#142).

Imported only when `nki` is importable (the Neuron SDK); boltz_neuron.sp_trimul_nki holds the torch side, the
math notes and the HBM-traffic numbers.

Layouts (B = 1, C = c_z = 128, D = C, NN = N * N pairs, p = i * N + j):
    x, xn, res, z      [NN, C]   channel-last; on chip "pair-major" [P, ns, C] tiles, one pair per partition and slot
    a, b, o            [D, NN]   channel-major (one channel per partition), i.e. the [D, N, N] bmm layout
Work unit: a chunk of up to 512 consecutive pairs (one fp32 PSUM bank) = ns <= 4 slots of 128 pairs; partition q,
slot s holds pair p0 + q*ns + s, so pair-major DMAs move 1 KB contiguous per partition. Chunks are split evenly
between the programs of an LNC=2 launch.
"""
import nki
import nki.isa as nisa
import nki.language as nl

P = 128          # partitions
F = 512          # pairs per chunk: one fp32 PSUM bank on NeuronCore-v3
EPS = 1e-5       # nn.LayerNorm default (Boltz norm_in / norm_out)
FP32 = nl.float32
BF16 = nl.bfloat16
# LayerNorm 1 / sqrt(var + eps): "act" = ACT rsqrt (default); "gps" = the same activation on GpSimd ([128, ns]
# elements per chunk; GpSimd is otherwise idle here). The rsqrt and the gate sigmoid sit in different ACT tables: the
# perf model (SDK 2.34, N = 416) counts 1.7 / 1.2 / 2.5 ACT_TABLE_LOAD per 512-pair chunk in prologue / epilogue(res)
# / mid with "act" (tutorial #80); "gps" leaves ACT the sigmoid table. A DVE (var + eps) ^ -0.5 passes nki.simulate
# but neuronx-cc 2.34 rejects pow in tensor_scalar.
RSTD_MODES = ("act", "gps")


def _shard():
    """(number of programs, this program's id) on launch-grid axis 0; (1, 0) when not launched as SPMD."""
    if nl.program_ndim() != 0 and nl.num_programs(axes=0) > 1:
        return nl.num_programs(axes=0), nl.program_id(axis=0)
    return 1, 0


def _my_chunks(nn):
    """Static (p0, f) chunk list of this program: chunks of F pairs (the last may be shorter, a multiple of P)."""
    chunks = [(p0, min(F, nn - p0)) for p0 in range(0, nn, F)]
    nprog, pid = _shard()
    lo = (len(chunks) * pid) // nprog
    hi = (len(chunks) * (pid + 1)) // nprog
    return chunks[lo:hi]


def _bcast_rows(vec, n, reps, dtype):
    """SBUF [P, reps, n] tile holding the length-n HBM vector `vec` on every partition and every rep (fp32)."""
    t = nl.ndarray((P, reps, n), dtype=dtype, buffer=nl.sbuf)
    for r in range(reps):
        nisa.dma_copy(dst=t[:, r, :], src=vec.ap(pattern=[[0, P], [1, n]], offset=0))
    return t


def _transposed_weight(w, row0, dtype):
    """SBUF [C, 128] = w[row0:row0 + 128, :]^T (stationary operand of a contraction over C)."""
    rows = nl.ndarray((P, w.shape[1]), dtype=w.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=rows, src=w[row0:row0 + P, :])
    tp = nl.ndarray((w.shape[1], P), dtype=w.dtype, buffer=nl.psum)
    nisa.nc_transpose(dst=tp, data=rows)
    wt = nl.ndarray((w.shape[1], P), dtype=dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=wt, src=tp)
    return wt


def _layer_norm_pm(src, ns, lw4, lb4, rstd="act"):
    """LayerNorm over the free (channel) axis of a pair-major [P, ns, C] tile (SBUF or PSUM) -> bf16 SBUF tile.

    fp32 throughout with one rounding at the end, as the port's graph (torch-neuronx decomposes a bf16
    native_layer_norm into an fp32 one + one cast): mean/var by bn_stats/bn_aggr (population variance),
    rstd = rsqrt(var + eps), xhat = x * rstd - mean * rstd, xn = bf16(xhat * w + b)."""
    C = src.shape[2]
    st = nl.ndarray((P, ns, 6), dtype=FP32, buffer=nl.sbuf)
    ag = nl.ndarray((P, ns, 2), dtype=FP32, buffer=nl.sbuf)
    for t in range(ns):
        nisa.bn_stats(dst=st[:, t, :], data=src[:, t, :])
        nisa.bn_aggr(dst=ag[:, t, :], data=st[:, t, :])
    rs = nl.ndarray((P, ns), dtype=FP32, buffer=nl.sbuf)
    # rstd="gps": no ACT table switch between this and the gate sigmoid (RSTD_MODES)
    nisa.activation(dst=rs, op=nl.rsqrt, data=ag[:, :, 1], bias=EPS,
                    **({"engine": nisa.gpsimd_engine} if rstd == "gps" else {}))
    nm = nl.ndarray((P, ns), dtype=FP32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=nm, data=ag[:, :, 0], op0=nl.multiply, operand0=-1.0, op1=nl.multiply, operand1=rs)
    xh = nl.ndarray((P, ns, C), dtype=FP32, buffer=nl.sbuf)
    for t in range(ns):
        nisa.activation(dst=xh[:, t, :], op=nl.copy, data=src[:, t, :], scale=rs[:, t:t + 1], bias=nm[:, t:t + 1])
    xw = nl.ndarray((P, ns, C), dtype=FP32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=xw, data1=xh, data2=lw4[:, :ns, :], op=nl.multiply)
    xn = nl.ndarray((P, ns, C), dtype=BF16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=xn, data1=xw, data2=lb4[:, :ns, :], op=nl.add)
    return xn


def _pm_view(t, p0, ns, C):
    """[P, ns, C] access pattern of the pairs p0 .. p0 + ns*P of an [NN, C] HBM tensor: partition q, slot s <-> pair
    p0 + q*ns + s, so each partition reads/writes one contiguous run of ns*C elements (1 KB for a full chunk)."""
    return t.ap(pattern=[[ns * C, P], [C, ns], [1, C]], offset=p0 * C)


def _to_channel_major(xn, ns, C, natural):
    """Pair-major bf16 [P, ns, C] -> channel-major bf16 SBUF [C, ns*P] (bit-exact PE transposes, one per slot).

    natural=False: slot-major columns (column s*P + q <-> pair q*ns + s), enough where the columns of one slot are
    used together (stationary operands of the epilogue). natural=True: columns in pair order (column q*ns + s),
    for outputs written channel-major; the reorder is done by the PSUM -> SBUF copy's access patterns."""
    f = ns * P
    tp = nl.ndarray((C, f), dtype=BF16, buffer=nl.psum)
    for t in range(ns):
        nisa.nc_transpose(dst=tp[:, t * P:(t + 1) * P], data=xn[:, t, :])
    xt = nl.ndarray((C, f), dtype=BF16, buffer=nl.sbuf)
    if natural and ns > 1:
        nisa.tensor_copy(dst=xt.ap(pattern=[[f, C], [1, ns], [ns, P]], offset=0),
                         src=tp.ap(pattern=[[f, C], [P, ns], [1, P]], offset=0))
    else:
        nisa.tensor_copy(dst=xt, src=tp)
    return xt


def _prologue_chunk(xn, p0, f, mask, wpT, wgT, a_out, b_out):
    """a/b chunk from the pair-major bf16 LayerNorm output xn [P, ns, C]:
    y = bf16(bf16(xn Wp^T) * bf16(sigmoid(bf16(xn Wg^T)))) * mask, written channel-major to a_out/b_out[:, p0:p0+f].

    The mask (0/1) is applied when the p projection is rounded to bf16: bf16(p * m) == bf16(p) * m, so the
    result equals the stock (p * s) * m for every element."""
    ns = f // P
    C = xn.shape[2]
    xt = _to_channel_major(xn, ns, C, natural=True)
    mb = nl.ndarray((P, f), dtype=mask.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=mb, src=mask.ap(pattern=[[0, P], [1, f]], offset=p0))
    for h, out in ((0, a_out), (1, b_out)):
        pp = nl.ndarray((P, f), dtype=FP32, buffer=nl.psum)
        nisa.nc_matmul(dst=pp, stationary=wpT[h], moving=xt)
        pg = nl.ndarray((P, f), dtype=FP32, buffer=nl.psum)
        nisa.nc_matmul(dst=pg, stationary=wgT[h], moving=xt)
        gb = nl.ndarray((P, f), dtype=BF16, buffer=nl.sbuf)
        nisa.activation(dst=gb, op=nl.copy, data=pg)
        sg = nl.ndarray((P, f), dtype=BF16, buffer=nl.sbuf)
        nisa.activation(dst=sg, op=nl.sigmoid, data=gb)
        pm = nl.ndarray((P, f), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=pm, data1=pp, data2=mb, op=nl.multiply)
        y = nl.ndarray((P, f), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=y, data1=pm, data2=sg, op=nl.multiply)
        nisa.dma_copy(dst=out[:, p0:p0 + f], src=y)


def _prologue_setup(ln_w, ln_b, w_p, w_g, C):
    lw4 = _bcast_rows(ln_w, C, F // P, FP32)
    lb4 = _bcast_rows(ln_b, C, F // P, FP32)
    D = w_p.shape[0] // 2
    wpT = [_transposed_weight(w_p, h * D, BF16) for h in range(2)]
    wgT = [_transposed_weight(w_g, h * D, BF16) for h in range(2)]
    return lw4, lb4, wpT, wgT


@nki.jit
def trimul_prologue(x, mask, ln_w, ln_b, w_p, w_g, emit_xn=True, rstd="act"):
    """patches._tm_prologue for B = 1: x [NN, C] bf16, mask [NN] (0/1), ln_w/ln_b [C], w_p/w_g [2D, C] (bf16).
    Returns (xn [NN, C], a [D, NN], b [D, NN]), or (a, b) with emit_xn=False. x is read once; xn, a, b are written
    once. rstd: the LayerNorm's 1 / sqrt (RSTD_MODES)."""
    NN, C = x.shape
    assert rstd in RSTD_MODES, rstd
    D = w_p.shape[0] // 2
    assert C == P and D == P and NN % P == 0, (NN, C, D)
    xn_out = nl.ndarray((NN, C), dtype=x.dtype, buffer=nl.shared_hbm) if emit_xn else None
    a_out = nl.ndarray((D, NN), dtype=x.dtype, buffer=nl.shared_hbm)
    b_out = nl.ndarray((D, NN), dtype=x.dtype, buffer=nl.shared_hbm)
    lw4, lb4, wpT, wgT = _prologue_setup(ln_w, ln_b, w_p, w_g, C)
    for p0, f in _my_chunks(NN):
        ns = f // P
        xt = nl.ndarray((P, ns, C), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xt, src=_pm_view(x, p0, ns, C))
        xn = _layer_norm_pm(xt, ns, lw4, lb4, rstd)
        if emit_xn:
            nisa.dma_copy(dst=_pm_view(xn_out, p0, ns, C), src=xn)
        _prologue_chunk(xn, p0, f, mask, wpT, wgT, a_out, b_out)
    if emit_xn:
        return xn_out, a_out, b_out
    return a_out, b_out


def _epilogue_chunk(o, p0, f, gate_xn, lwo4, lbo4, wpoT, wgoT, res_t, rstd="act"):
    """z chunk (pair-major bf16 [P, ns, C]) of the stock epilogue
        out = bf16(bf16(LN_out(o^T) Wpo^T) * bf16(sigmoid(bf16(xn Wgo^T))))   [+ res, rounded to bf16]
    from the channel-major o[:, p0:p0+f] and the pair-major gate input xn (bf16 [P, ns, C])."""
    ns = f // P
    D = o.shape[0]
    C = gate_xn.shape[2]
    ot = nl.ndarray((D, f), dtype=o.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=ot, src=o[:, p0:p0 + f])
    tpo = nl.ndarray((P, ns, D), dtype=o.dtype, buffer=nl.psum)        # o^T, pair-major (bit-exact)
    for t in range(ns):                                                 # slot t: o columns q*ns + t
        nisa.nc_transpose(dst=tpo[:, t, :], data=ot.ap(pattern=[[f, D], [ns, P]], offset=t) if ns > 1 else ot)
    on = _layer_norm_pm(tpo, ns, lwo4, lbo4, rstd)                        # LayerNorm over channels, bf16
    onT = _to_channel_major(on, ns, D, natural=False)
    xnT = _to_channel_major(gate_xn, ns, C, natural=False)
    ppo = nl.ndarray((P, ns, C), dtype=FP32, buffer=nl.psum)            # [pair, c] = sum_d on[pair, d] Wpo[c, d]
    pgo = nl.ndarray((P, ns, C), dtype=FP32, buffer=nl.psum)            # [pair, c] = sum_k xn[pair, k] Wgo[c, k]
    for t in range(ns):
        nisa.nc_matmul(dst=ppo[:, t, :], stationary=onT[:, t * P:(t + 1) * P], moving=wpoT)
        nisa.nc_matmul(dst=pgo[:, t, :], stationary=xnT[:, t * P:(t + 1) * P], moving=wgoT)
    pob = nl.ndarray((P, ns, C), dtype=BF16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pob, src=ppo)
    gob = nl.ndarray((P, ns, C), dtype=BF16, buffer=nl.sbuf)
    nisa.activation(dst=gob, op=nl.copy, data=pgo)
    sg = nl.ndarray((P, ns, C), dtype=BF16, buffer=nl.sbuf)
    nisa.activation(dst=sg, op=nl.sigmoid, data=gob)
    ob = nl.ndarray((P, ns, C), dtype=BF16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ob, data1=pob, data2=sg, op=nl.multiply)
    if res_t is None:
        return ob
    z = nl.ndarray((P, ns, C), dtype=BF16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=z, data1=res_t, data2=ob, op=nl.add)
    return z


def _epilogue_setup(ln_w, ln_b, w_po, w_go, D):
    lwo4 = _bcast_rows(ln_w, D, F // P, FP32)
    lbo4 = _bcast_rows(ln_b, D, F // P, FP32)
    return lwo4, lbo4, _transposed_weight(w_po, 0, BF16), _transposed_weight(w_go, 0, BF16)


@nki.jit
def trimul_epilogue(o, g, ln_w, ln_b, w_po, w_go, res=None, ln_in_w=None, ln_in_b=None, rstd="act"):
    """patches._tm_epilogue (res=None) / _tm_epilogue_res for B = 1. o [D, NN] bf16 (bmm output, channel-major),
    g [NN, C] bf16 the gate input: xn itself, or (ln_in_w/ln_in_b given) the pre-LayerNorm x, whose LayerNorm is
    recomputed here exactly as the prologue computed it. res [NN, C] or None. Returns z [NN, C] channel-last.
    rstd: the LayerNorms' 1 / sqrt (RSTD_MODES)."""
    assert rstd in RSTD_MODES, rstd
    D, NN = o.shape
    C = g.shape[1]
    assert C == P and D == P and NN % P == 0 and g.shape[0] == NN, (D, NN, g.shape)
    recompute = ln_in_w is not None
    z_out = nl.ndarray((NN, C), dtype=g.dtype, buffer=nl.shared_hbm)
    lwo4, lbo4, wpoT, wgoT = _epilogue_setup(ln_w, ln_b, w_po, w_go, D)
    if recompute:
        lwi4 = _bcast_rows(ln_in_w, C, F // P, FP32)
        lbi4 = _bcast_rows(ln_in_b, C, F // P, FP32)
    for p0, f in _my_chunks(NN):
        ns = f // P
        gt = nl.ndarray((P, ns, C), dtype=g.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=gt, src=_pm_view(g, p0, ns, C))
        gx = _layer_norm_pm(gt, ns, lwi4, lbi4, rstd) if recompute else gt
        rt = None
        if res is not None:
            rt = nl.ndarray((P, ns, C), dtype=res.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=rt, src=_pm_view(res, p0, ns, C))
        z = _epilogue_chunk(o, p0, f, gx, lwo4, lbo4, wpoT, wgoT, rt, rstd)
        nisa.dma_copy(dst=_pm_view(z_out, p0, ns, C), src=z)
    return z_out


@nki.jit
def trimul_mid(o, xn, ln_w, ln_b, w_po, w_go, res, mask, ln_w2, ln_b2, w_p2, w_g2, emit_xn=True, rstd="act"):
    """patches._tm_mid for B = 1 in one kernel: z = res + epilogue(o, xn), then the next prologue of z, from the z
    tile still in SBUF (z is written once and not read back). Returns (z, xn2, a2, b2), or (z, a2, b2) with
    emit_xn=False. rstd: the LayerNorms' 1 / sqrt (RSTD_MODES)."""
    assert rstd in RSTD_MODES, rstd
    D, NN = o.shape
    C = xn.shape[1]
    assert C == P and D == P and NN % P == 0, (D, NN, C)
    z_out = nl.ndarray((NN, C), dtype=xn.dtype, buffer=nl.shared_hbm)
    xn_out = nl.ndarray((NN, C), dtype=xn.dtype, buffer=nl.shared_hbm) if emit_xn else None
    a_out = nl.ndarray((D, NN), dtype=xn.dtype, buffer=nl.shared_hbm)
    b_out = nl.ndarray((D, NN), dtype=xn.dtype, buffer=nl.shared_hbm)
    lwo4, lbo4, wpoT, wgoT = _epilogue_setup(ln_w, ln_b, w_po, w_go, D)
    lw4, lb4, wpT, wgT = _prologue_setup(ln_w2, ln_b2, w_p2, w_g2, C)
    for p0, f in _my_chunks(NN):
        ns = f // P
        gt = nl.ndarray((P, ns, C), dtype=xn.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=gt, src=_pm_view(xn, p0, ns, C))
        rt = nl.ndarray((P, ns, C), dtype=res.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=rt, src=_pm_view(res, p0, ns, C))
        z = _epilogue_chunk(o, p0, f, gt, lwo4, lbo4, wpoT, wgoT, rt, rstd)
        nisa.dma_copy(dst=_pm_view(z_out, p0, ns, C), src=z)
        xn2 = _layer_norm_pm(z, ns, lw4, lb4, rstd)
        if emit_xn:
            nisa.dma_copy(dst=_pm_view(xn_out, p0, ns, C), src=xn2)
        _prologue_chunk(xn2, p0, f, mask, wpT, wgT, a_out, b_out)
    if emit_xn:
        return z_out, xn_out, a_out, b_out
    return z_out, a_out, b_out


def _compile_args(which, n):
    """Random bf16 numpy arguments of the kernels for compile checks (nki_compile.py / tests)."""
    import numpy as np
    import ml_dtypes
    bf = ml_dtypes.bfloat16
    C = P
    NN = n * n
    rnd = lambda *s: np.random.randn(*s).astype(bf)
    if which == "trimul_epilogue":
        return (rnd(C, NN), rnd(NN, C), rnd(C), rnd(C), rnd(C, C), rnd(C, C), rnd(NN, C)), {}
    if which == "trimul_mid":
        return (rnd(C, NN), rnd(NN, C), rnd(C), rnd(C), rnd(C, C), rnd(C, C), rnd(NN, C), np.ones(NN, dtype=bf),
                rnd(C), rnd(C), rnd(2 * C, C), rnd(2 * C, C)), {}
    raise ValueError(which)
