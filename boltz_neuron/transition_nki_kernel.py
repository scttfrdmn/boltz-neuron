"""NKI pair transition of the pairformer trunk (SP-TRANSITION, opt-in BOLTZ_NEURON_TRANSITION_NKI; tutorial #80).

Boltz-2's Transition on the pair representation with the caller's residual, for B = 1 and c_z = 128:
    out = z + fc3(silu(fc1(x)) * fc2(x)),  x = LayerNorm(z)      hidden 4 x 128 = 512, no biases
z [NN, 128] bf16 (NN = N * N pairs, channel-last), ln_w / ln_b [128], w1 / w2 [512, 128], w3 [128, 512] (torch
Linear layout, bf16). Imported only with the Neuron SDK; boltz_neuron.sp_transition_nki holds the torch side.

Work unit: a chunk of up to F = 512 consecutive pairs (one fp32 PSUM bank of moving columns), split evenly between
the programs of an LNC=2 launch. On chip the chunk is "pair-major" [128, ns, 128] (partition q, slot s <-> pair
p0 + q * ns + s, so each partition moves one contiguous 1 KB run; the transition is per pair, so the order of the
pairs inside a chunk does not matter as long as it is transposed back the same way). Per chunk:
  DMA      z tile in                                                     [128 pairs, ns, 128 ch] bf16
  DVE      bn_stats / bn_aggr per slot (fp32), var + eps
  Pool     rstd = rsqrt(var + eps) on [128, ns] (4 elements per lane; keeps rsqrt off the Scalar engine, whose
           activation tables would otherwise switch between rsqrt and silu every chunk; rsqrt_engine="act" for that)
  ACT|DVE  xhat = (z - mean) * rstd -> fp16 (pair-major; xhat_engine)
  PE       fp16 transposes (bit-exact, 128 partitions), one per slot, each into its own PSUM bank
  ACT      x^T = bf16(xhat^T * ln_w + ln_b): channel-major, so ln_w / ln_b are per-partition scale / bias and the
           LayerNorm affine is the PSUM -> SBUF copy                     [128 ch, ns, 128] bf16
  per hidden block k (4):
    PE     h1^T, h2^T = W1_k x^T, W2_k x^T (stationary W1_k^T / W2_k^T [128 ch, 128 hid], moving x^T, fp32 PSUM,
           one bank each; the next block's pair is issued before this block's fc3 so the PE does not wait)
    ACT    s = bf16(silu(h1))
    DVE    u = bf16(h2 * s)
    PE     out^T += W3_k u (stationary W3_k^T [128 hid, 128 out], moving u [128 hid, 512], accumulate=(k > 0))
  ACT|DVE  o = bf16(out^T)                                               [128 ch, ns, 128] bf16 (ob_engine)
  PE       bf16 transposes back to pair-major, one per slot and bank
  DVE      z + o -> bf16 (the residual; residual=False: o alone)
  DMA      out tile
Weights are loaded once per call and transposed on the PE (12 transposes); they stay resident in SBUF.

Precision against the port's stock graph (bf16 trunk: torch-neuronx decomposes the bf16 LayerNorm into fp32 + one
cast; F.linear rounds to bf16; silu and the product run in fp32 on bf16 inputs and round to bf16; z + out rounds):
    stock   xn = bf16(LN(z)), h1 = bf16(xn W1^T), h2 = bf16(xn W2^T), s = bf16(silu(h1)), u = bf16(s * h2),
            o = bf16(u W3^T), out = bf16(z + o)
    kernel  the same, except (a) the LayerNorm output is bf16(fp16(xhat) * w + b), one extra fp16 rounding of xhat
            (2^-11 relative, 1/8 of a bf16 ulp; |xhat| <= sqrt(128), no overflow) so that the affine can ride on the
            transpose evacuation, and (b) hidden="fused" (default): s = bf16(silu(h1)) and u = bf16(h2 * s) read
            h1 / h2 from PSUM in fp32 (no bf16 rounding of h1 / h2). Both only remove or shrink roundings, so the
            error against fp32 is at most the stock's; hidden="stock" rounds h1 and h2 to bf16 first (two more full
            passes per hidden block: 4 x 2 x 512 elements per lane per chunk).
    fp32 summation order (bn_stats, 128-deep and 512-deep dot products) differs from the CPU's.

Rules relied on (nki 0.8; boltz_neuron/nki_strict.py R1-R6): every matmul / transpose writes PSUM at offset 0 of a
2 KiB bank (explicit addresses, BANKS below), with explicit accumulate; transposes are bf16 / fp16 with 128 input
partitions; PSUM tiles are allocated per use (a stale bank is never read); no tile_position; engines explicit.

PSUM bank map (8 banks of 2 KiB per partition):
    0-1, 2-3   h1 / h2 of hidden block k, k even / odd (double-buffered)
    4, 5       out^T accumulator, chunk parity
    6-7        transposes: two per round (x^T: 2 rounds per chunk, back: 2 rounds; weights at setup)
"""
import nki
import nki.isa as nisa
import nki.language as nl

P = 128          # partitions
C = 128          # c_z
NH = 4           # hidden blocks of 128 (hidden = 512)
F = 512          # pairs per chunk: one fp32 PSUM bank of moving columns on NeuronCore-v3
NS = F // P      # slots per full chunk
EPS = 1e-5       # nn.LayerNorm default (Transition.norm)
BANK = 2048      # bytes per partition per PSUM bank
NBANKS = 8
BANKS = {"H": (0, 2), "O": (4, 5), "T": 6}
HALF = BANK // 2  # 2-byte elements per bank
DGE = ("none", "auto", "hw", "hwsplit", "hwact")


def plan(nn, nprog=2):
    """Static chunking of one call (pure Python; CPU tests use it): per program the (p0, f) chunks."""
    assert nn % P == 0, nn
    chunks = [(p0, min(F, nn - p0)) for p0 in range(0, nn, F)]
    return [chunks[(len(chunks) * i) // nprog:(len(chunks) * (i + 1)) // nprog] for i in range(nprog)]


def psum_banks():
    """Banks used (the map above); asserted <= 8 by the tests."""
    used = [BANKS["H"][0], BANKS["H"][0] + 1, BANKS["H"][1], BANKS["H"][1] + 1, *BANKS["O"], BANKS["T"],
            BANKS["T"] + 1]
    return sorted(used)


def sbuf_bytes(lookahead=True, hidden="fused"):
    """Per-partition SBUF bytes of the kernel's allocations (upper bound: every per-chunk tile live at once, for the
    chunks in flight)."""
    per_chunk = {"z tile (bf16)": NS * C * 2, "LayerNorm stats (fp32)": NS * (6 + 2 + 3) * 4,
                 "xhat (fp16)": NS * C * 2, "x^T (bf16)": NS * P * 2,
                 "s, u per hidden block (bf16)": NH * 2 * NS * P * 2, "o (bf16)": NS * P * 2,
                 "out tile (bf16)": NS * C * 2}
    if hidden == "stock":
        per_chunk["h1, h2 bf16 per hidden block"] = NH * 2 * NS * P * 2
    fixed = {"weights natural (bf16)": 3 * NH * C * 2, "weights transposed (bf16)": 3 * NH * C * 2,
             "ln_w / ln_b columns (fp32)": 2 * 4}
    n = 2 if lookahead else 1
    return per_chunk, fixed, n * sum(per_chunk.values()) + sum(fixed.values())


def _shard():
    """(number of programs, this program's id) on launch-grid axis 0; (1, 0) when not launched as SPMD."""
    if nl.program_ndim() != 0 and nl.num_programs(axes=0) > 1:
        return nl.num_programs(axes=0), nl.program_id(axis=0)
    return 1, 0


def _psum(shape, dtype, bank):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.psum, address=(0, bank * BANK))


def _pm_view(t, p0, ns):
    """[P, ns, C] access pattern of the pairs p0 .. p0 + ns * P of an [NN, C] HBM tensor (pair p0 + q * ns + s on
    partition q, slot s: one contiguous run of ns * C elements per partition)."""
    return t.ap(pattern=[[ns * C, P], [C, ns], [1, C]], offset=p0 * C)


def _load_weights(w1, w2, w3, ln_w, ln_b, dkw):
    """Resident SBUF weights: W1^T / W2^T [C, NH, P] ([c, k, j] = w[k * P + j, c], stationary of fc1 / fc2 block k),
    W3^T [P, NH, C] ([j, k, o] = w3[o, k * P + j], stationary of fc3 block k), ln_w / ln_b as fp32 [C, 1] columns."""
    dve = nisa.vector_engine
    lwc = nl.ndarray((C, 1), dtype=nl.float32, buffer=nl.sbuf)
    lbc = nl.ndarray((C, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=lwc, src=ln_w.ap(pattern=[[1, C], [1, 1]], offset=0), **dkw)
    nisa.dma_copy(dst=lbc, src=ln_b.ap(pattern=[[1, C], [1, 1]], offset=0), **dkw)
    w1n = nl.ndarray((P, NH, C), dtype=nl.bfloat16, buffer=nl.sbuf)       # [q, k, c] = w1[k * P + q, c]
    w2n = nl.ndarray((P, NH, C), dtype=nl.bfloat16, buffer=nl.sbuf)
    w3n = nl.ndarray((C, NH, P), dtype=nl.bfloat16, buffer=nl.sbuf)       # [o, k, j] = w3[o, k * P + j]
    for k in range(NH):
        nisa.dma_copy(dst=w1n[0:P, k, 0:C], src=w1[k * P:(k + 1) * P, 0:C], **dkw)
        nisa.dma_copy(dst=w2n[0:P, k, 0:C], src=w2[k * P:(k + 1) * P, 0:C], **dkw)
        nisa.dma_copy(dst=w3n[0:C, k, 0:P], src=w3[0:C, k * P:(k + 1) * P], **dkw)
    w1t = nl.ndarray((C, NH, P), dtype=nl.bfloat16, buffer=nl.sbuf)
    w2t = nl.ndarray((C, NH, P), dtype=nl.bfloat16, buffer=nl.sbuf)
    w3t = nl.ndarray((P, NH, C), dtype=nl.bfloat16, buffer=nl.sbuf)
    for dst, src in ((w1t, w1n), (w2t, w2n), (w3t, w3n)):
        for k0 in range(0, NH, 2):
            tp = _psum((P, 2, HALF), nl.bfloat16, BANKS["T"])
            for j in range(2):
                nisa.nc_transpose(dst=tp[0:P, j, 0:P], data=src[0:P, k0 + j, 0:P])
            nisa.tensor_copy(dst=dst[0:P, k0:k0 + 2, 0:P], src=tp[0:P, 0:2, 0:P], engine=dve)
    return w1t, w2t, w3t, lwc, lbc


@nki.jit
def pair_transition(z, ln_w, ln_b, w1, w2, w3, residual=True, hidden="fused", rsqrt_engine="gps", xhat_engine="act",
                    ob_engine="dve", lookahead=(0, 2), dge="none"):
    """z + Transition(z) (residual=True) or Transition(z), z [NN, 128] bf16 pairs; see the module docstring.
    hidden: "fused" | "stock" (bf16 rounding of h1 / h2 before silu / product). rsqrt_engine: "gps" | "act".
    xhat_engine / ob_engine: "act" | "dve" (LayerNorm normalise, out^T evacuation). lookahead (program order; each
    engine runs its queue in order): (fa, ta) = issue the next chunk's load + LayerNorm after hidden block fa's gate
    and its x^T transposes after block ta's fc3 (-1: before this chunk's hidden loop); True = (-1, -1); False / None =
    no lookahead (each chunk's front end at its start).
    dge (per-chunk z / out DMAs; weights always "none"): "none" = descriptors prebuilt (as k24v3), "auto" = the
    compiler's choice (software DGE on Pool), "hw" = hardware DGE issued by the sync engine, "hwsplit" = that with
    loads on DMA engines 0-7 and stores on 8-15, "hwact" = stores issued by the Scalar engine."""
    NN, Cz = z.shape
    H = w1.shape[0]
    assert Cz == C and H == NH * P and NN % P == 0, (z.shape, w1.shape)
    assert tuple(w2.shape) == (H, C) and tuple(w3.shape) == (C, H) and tuple(ln_w.shape) == (C,), (w2.shape, w3.shape)
    assert hidden in ("fused", "stock") and rsqrt_engine in ("gps", "act"), (hidden, rsqrt_engine)
    assert xhat_engine in ("act", "dve") and ob_engine in ("act", "dve") and dge in DGE, (
        xhat_engine, ob_engine, dge)
    dve, gps = nisa.vector_engine, nisa.gpsimd_engine
    dkw = {"dge_mode": nisa.dge_mode.none} if dge == "none" else {}
    lkw, skw = dkw, dkw                                # per-chunk z loads / out stores
    if dge in ("hw", "hwsplit", "hwact"):              # hardware DGE, descriptors from the (idle) sync engine
        lkw = {"dge_mode": nisa.dge_mode.hwdge, "engine": nisa.engine.sync}
        skw = {"dge_mode": nisa.dge_mode.hwdge, "engine": nisa.engine.scalar if dge == "hwact" else nisa.engine.sync}
        if dge == "hwsplit":                           # loads on DMA engines 0-7, stores on 8-15
            lkw = dict(lkw, dma_engines=0x00FF)
            skw = dict(skw, dma_engines=0xFF00)
        dkw = {"dge_mode": nisa.dge_mode.none}
    out = nl.ndarray((NN, C), dtype=z.dtype, buffer=nl.shared_hbm)
    w1t, w2t, w3t, lwc, lbc = _load_weights(w1, w2, w3, ln_w, ln_b, dkw)
    nprog, pid = _shard()
    chunks = plan(NN, nprog)[pid]

    def front(p0, f):
        """Load + LayerNorm statistics + xhat (pair-major fp16) of one chunk."""
        ns = f // P
        zt = nl.ndarray((P, NS, C), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=zt[0:P, 0:ns, 0:C], src=_pm_view(z, p0, ns), **lkw)
        st = nl.ndarray((P, NS, 6), dtype=nl.float32, buffer=nl.sbuf)
        ag = nl.ndarray((P, NS, 2), dtype=nl.float32, buffer=nl.sbuf)
        for t in range(ns):
            nisa.bn_stats(dst=st[0:P, t, 0:6], data=zt[0:P, t, 0:C])
            nisa.bn_aggr(dst=ag[0:P, t, 0:2], data=st[0:P, t, 0:6])
        rs = nl.ndarray((P, NS), dtype=nl.float32, buffer=nl.sbuf)
        if rsqrt_engine == "gps":
            ve = nl.ndarray((P, NS), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=ve[0:P, 0:ns], data=ag[0:P, 0:ns, 1], op0=nl.add, operand0=EPS, engine=dve)
            nisa.tensor_scalar(dst=rs[0:P, 0:ns], data=ve[0:P, 0:ns], op0=nl.rsqrt, operand0=0.0, engine=gps)
        else:
            nisa.activation(dst=rs[0:P, 0:ns], op=nl.rsqrt, data=ag[0:P, 0:ns, 1], bias=EPS)
        xh = nl.ndarray((P, NS, C), dtype=nl.float16, buffer=nl.sbuf)
        if xhat_engine == "act":
            nm = nl.ndarray((P, NS), dtype=nl.float32, buffer=nl.sbuf)          # -mean * rstd
            nisa.tensor_tensor(dst=nm[0:P, 0:ns], data1=ag[0:P, 0:ns, 0], data2=rs[0:P, 0:ns], op=nl.multiply,
                               engine=dve)
            nisa.tensor_scalar(dst=nm[0:P, 0:ns], data=nm[0:P, 0:ns], op0=nl.multiply, operand0=-1.0, engine=dve)
            for t in range(ns):
                nisa.activation(dst=xh[0:P, t, 0:C], op=nl.copy, data=zt[0:P, t, 0:C], scale=rs[0:P, t:t + 1],
                                bias=nm[0:P, t:t + 1])
        else:
            for t in range(ns):
                nisa.tensor_scalar(dst=xh[0:P, t, 0:C], data=zt[0:P, t, 0:C], op0=nl.subtract,
                                   operand0=ag[0:P, t, 0:1], op1=nl.multiply, operand1=rs[0:P, t:t + 1], engine=dve)
        return zt, xh

    def to_channel_major(xh, ns):
        """x^T = bf16(xhat^T * ln_w + ln_b) [C, NS, P]: fp16 PE transposes, the affine on the PSUM evacuation."""
        xt = nl.ndarray((C, NS, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        for r in range(0, ns, 2):
            m = min(2, ns - r)
            tp = _psum((P, 2, HALF), nl.float16, BANKS["T"])
            for j in range(m):
                nisa.nc_transpose(dst=tp[0:P, j, 0:P], data=xh[0:P, r + j, 0:C])
            nisa.activation(dst=xt[0:C, r:r + m, 0:P], op=nl.copy, data=tp[0:C, 0:m, 0:P], scale=lwc[0:C, 0:1],
                            bias=lbc[0:C, 0:1])
        return xt

    def hidden_pair(xt, ns, k):
        hh = _psum((P, 2, NS, P), nl.float32, BANKS["H"][k % 2])          # [j, (h1 | h2), s, q]
        nisa.nc_matmul(dst=hh[0:P, 0, 0:ns, 0:P], stationary=w1t[0:C, k, 0:P], moving=xt[0:C, 0:ns, 0:P],
                       accumulate=False)
        nisa.nc_matmul(dst=hh[0:P, 1, 0:ns, 0:P], stationary=w2t[0:C, k, 0:P], moving=xt[0:C, 0:ns, 0:P],
                       accumulate=False)
        return hh

    def glu(hh, ns):
        """u = bf16(h2 * bf16(silu(h1))) [P hid, NS, P] (hidden="stock": from bf16(h1), bf16(h2))."""
        sg = nl.ndarray((P, NS, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        u = nl.ndarray((P, NS, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        if hidden == "stock":
            h1b = nl.ndarray((P, NS, P), dtype=nl.bfloat16, buffer=nl.sbuf)
            h2b = nl.ndarray((P, NS, P), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.activation(dst=h1b[0:P, 0:ns, 0:P], op=nl.copy, data=hh[0:P, 0, 0:ns, 0:P])
            nisa.activation(dst=sg[0:P, 0:ns, 0:P], op=nl.silu, data=h1b[0:P, 0:ns, 0:P])
            nisa.tensor_copy(dst=h2b[0:P, 0:ns, 0:P], src=hh[0:P, 1, 0:ns, 0:P], engine=dve)
            nisa.tensor_tensor(dst=u[0:P, 0:ns, 0:P], data1=h2b[0:P, 0:ns, 0:P], data2=sg[0:P, 0:ns, 0:P],
                               op=nl.multiply, engine=dve)
        else:
            nisa.activation(dst=sg[0:P, 0:ns, 0:P], op=nl.silu, data=hh[0:P, 0, 0:ns, 0:P])
            nisa.tensor_tensor(dst=u[0:P, 0:ns, 0:P], data1=hh[0:P, 1, 0:ns, 0:P], data2=sg[0:P, 0:ns, 0:P],
                               op=nl.multiply, engine=dve)
        return u

    def back(ot, zt, p0, ns):
        """bf16(out^T) -> pair-major, + z, store."""
        ob = nl.ndarray((C, NS, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        if ob_engine == "act":
            nisa.activation(dst=ob[0:C, 0:ns, 0:P], op=nl.copy, data=ot[0:C, 0:ns, 0:P])
        else:
            nisa.tensor_copy(dst=ob[0:C, 0:ns, 0:P], src=ot[0:C, 0:ns, 0:P], engine=dve)
        res = nl.ndarray((P, NS, C), dtype=nl.bfloat16, buffer=nl.sbuf)
        for r in range(0, ns, 2):
            m = min(2, ns - r)
            tq = _psum((P, 2, HALF), nl.bfloat16, BANKS["T"])
            for j in range(m):
                nisa.nc_transpose(dst=tq[0:P, j, 0:C], data=ob[0:C, r + j, 0:P])
            if residual:
                nisa.tensor_tensor(dst=res[0:P, r:r + m, 0:C], data1=tq[0:P, 0:m, 0:C], data2=zt[0:P, r:r + m, 0:C],
                                   op=nl.add, engine=dve)
            else:
                nisa.tensor_copy(dst=res[0:P, r:r + m, 0:C], src=tq[0:P, 0:m, 0:C], engine=dve)
        nisa.dma_copy(dst=_pm_view(out, p0, ns), src=res[0:P, 0:ns, 0:C], **skw)

    if lookahead is True:
        lookahead = (-1, -1)
    elif lookahead is False:
        lookahead = None
    if lookahead is not None:
        fa, ta = lookahead
        assert -1 <= fa <= ta < NH, lookahead
    cur = None
    if chunks and lookahead is not None:
        zt0, xh0 = front(*chunks[0])
        cur = (zt0, to_channel_major(xh0, chunks[0][1] // P))
    for ci, (p0, f) in enumerate(chunks):
        ns = f // P
        if lookahead is None:
            zt, xh = front(p0, f)
            xt = to_channel_major(xh, ns)
        else:
            zt, xt = cur
        more = lookahead is not None and ci + 1 < len(chunks)
        nf = chunks[ci + 1] if more else None
        if more and fa == -1:
            nz, nxh = front(*nf)
        if more and ta == -1:
            cur = (nz, to_channel_major(nxh, nf[1] // P))
        ot = _psum((C, NS, P), nl.float32, BANKS["O"][ci % 2])             # out^T [o, s, q]
        hh = hidden_pair(xt, ns, 0)
        for k in range(NH):
            hn = hidden_pair(xt, ns, k + 1) if k + 1 < NH else None
            u = glu(hh, ns)
            if more and fa == k:
                nz, nxh = front(*nf)
            nisa.nc_matmul(dst=ot[0:C, 0:ns, 0:P], stationary=w3t[0:P, k, 0:C], moving=u[0:P, 0:ns, 0:P],
                           accumulate=(k > 0))
            if more and ta == k:
                cur = (nz, to_channel_major(nxh, nf[1] // P))
            hh = hn
        back(ot, zt, p0, ns)
    return out


def compile_args(n):
    """Random bf16 numpy arguments (z, ln_w, ln_b, w1, w2, w3) at N x N pairs, for compile checks."""
    import numpy as np
    import ml_dtypes
    bf = ml_dtypes.bfloat16
    r = np.random.default_rng(n)
    rnd = lambda *s, sc=1.0: (sc * r.standard_normal(s)).astype(bf)
    return (rnd(n * n, C), (1 + 0.1 * r.standard_normal(C)).astype(bf), rnd(C, sc=0.1), rnd(NH * P, C, sc=C ** -0.5),
            rnd(NH * P, C, sc=C ** -0.5), rnd(C, NH * P, sc=(NH * P) ** -0.5))
