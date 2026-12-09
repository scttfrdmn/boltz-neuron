"""K-24 v2: triangle-attention softmax core with keys on partitions (no P -> P^T transpose). NKI 0.8, NeuronCore-v3.

Opt-in with BOLTZ_NEURON_K24_IMPL=v2 (wiring and the torch side in boltz_neuron/k24v2.py). Per batch b (head-major,
b = h * rows + i; bias_heads = H) and per key tile kt (<= 128 keys, on partitions) x query block (<= 512 q, free):

    S^T[k, q]  = (c I)^T @ B^T[h][k, q]                   PE, accumulate=False: PSUM initialised by a matmul
               + [K | 1]^T @ [Q | -m/scale]^T              PE, accumulate=True: contraction D + 1 = 33 rows
    P^T[k, q]  = exp(scale * S^T[k, q])                    ACT, PSUM -> SBUF bf16, already in the layout PV needs
    O'^T[:, q] += [V | 1]^T @ P^T                          PE, V' = [V | 1] stationary [keys, 33], P^T moving (<= 512 q)
    norm="pe" (default): O'^T [33, q] -> fp32 SBUF (ACT) -> 4 fp32 PE transposes per 512 q (bit-exact on v3) ->
               O' [q, 33]; o[q, :] = O'[q, :D] * 1 / max(O'[q, D], 2^-115)   DVE, per-partition scalar; o [B, J, D]
    norm="dve": O^T[d, q] = O'^T[d, q] / max(O'^T[D, q], 2^-115)   DVE on the one-partition denominator row,
               broadcast to partitions 0..D-1 with nc_stream_shuffle; oT [B, D, J]

with c = 1 and biasT = bf16(bias / scale) (bias_exact=False, the default, as the current kernel), or c = bf16(1 / scale)
and biasT = bias (bias_exact=True: exact products in the fp32 PSUM, so Boltz's bf16 bias is used as given; the bias
enters as c * scale * bias = (1 - 1.1e-4) * bias for D = 32). Rounding bias / scale to bf16 is the kernel's largest
error term: simulator rel-L2 vs fp64 0.0073 -> 0.0021 at 416 tokens with bias_exact. There is no row max (the per-q
stabiliser m enters through the extra contraction row; the caller guarantees
m >= max_k(scale * q.k + bias) - 64, see k24v2.stabiliser), no partition reduction and no transpose of P.

NeuronCore-v3 rules relied on (nki 0.8 nisa.nc_matmul docstring):
  * "accumulate=False: Overwrites the PSUM destination. The first matmul targeting a PSUM location must use this
    overwrite mode"; "On NeuronCore-v3, matmul accumulating into a PSUM location that was value-initialized by a
    non-matmul instruction (e.g., memset, tensor_copy) is not supported" -> the bias enters by an identity matmul
    with accumulate=False, QK accumulates onto it (the K-24 pattern; stock nkilib's preload is UB on v3).
  * dst must be fp32 PSUM on v3; stationary/moving must be SBUF; contraction on the partition axis (<= 128).
  * nc_stream_shuffle: src/dst start partition may be in different quadrants when 32 partitions are active
    (start 0/32/64/96), so the denominator row at partition D = 32 broadcasts to partitions 0..31 in one instruction.

Inputs (DRAM): qT, kT [B, D, J] (bf16), v [B, J, D], negm [B, 1, J] (= -m / scale, same dtype as q),
biasT [H, J, J] bf16 (= (bias / scale)^T, or bias^T with bias_exact: biasT[h, k, q], key mask folded in).
Output (q dtype): o [B, J, D]
(norm="pe", the current kernel's layout) or oT [B, D, J] (norm="dve").
"""
import struct

import nki
import nki.isa as nisa
import nki.language as nl

PMAX = 128
QBLK = 512          # q columns per matmul: one 2 KiB PSUM bank of fp32
L_FLOOR = 2.0 ** -115   # denominator guard: a row with no unmasked key (l = 0) gives 0, not NaN
_DGE = {"none": "none", "sw": "swdge", "hw": "hwdge"}


def bf16_round(x):
    """x rounded to the nearest bfloat16 (ties to even), as a Python float (k24v2.bf16_round is the same)."""
    b = struct.unpack("<I", struct.pack("<f", x))[0]
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", b))[0]


def _dma(dst, src, dge):
    if dge == "auto":
        nisa.dma_copy(dst=dst, src=src)
    else:
        nisa.dma_copy(dst=dst, src=src, dge_mode=getattr(nisa.dge_mode, _DGE[dge]))


def plan(B, D, J, H, group=2, nprog=1):
    """Static tiling of one call (also used by the CPU tests): key tiles, q blocks, key-tile groups (one ACT exp
    per group), and the batches of each program."""
    assert D + 1 <= PMAX and B % H == 0 and B % nprog == 0, (B, D, J, H, nprog)
    ktiles = [(k0, min(PMAX, J - k0)) for k0 in range(0, J, PMAX)]
    qblks = [(q0, min(QBLK, J - q0)) for q0 in range(0, J, QBLK)]
    groups, t = [], 0
    while t < len(ktiles):
        g = [t]
        while (len(g) < group and t + len(g) < len(ktiles) and ktiles[t][1] == PMAX
               and ktiles[t + len(g)][1] == PMAX):
            g.append(t + len(g))
        groups.append(g)
        t += len(g)
    bpc = B // nprog
    return {"ktiles": ktiles, "qblks": qblks, "groups": groups, "rows": B // H,
            "batches": [list(range(p * bpc, (p + 1) * bpc)) for p in range(nprog)]}


def bias_on_dve(c, frac):
    """True if job c adds its bias on the Vector Engine (PSUM + SBUF -> SBUF fp32) instead of the identity matmul:
    a fraction `frac` of the jobs, evenly spread."""
    return frac > 0 and int((c + 1) * frac) > int(c * frac)


def _tile(n):
    """PE tile size (32, 64 or 128) covering n rows / columns (nc_matmul tiling mode)."""
    return 32 if n <= 32 else (64 if n <= 64 else PMAX)


@nki.jit
def k24v2_attention(qT, kT, v, negm, biasT, scale=1.0, norm="pe", evict="act", bias_dve=0.75, group=2, s_bufs=None,
                    p_bufs=3, o_bufs=2, lag=2, dge="none", rowtile=False, bias_exact=False):
    """softmax(scale * (q k^T + biasT[h]^T) - m) v per batch. See the module docstring.

    PV: P^T is the moving operand (<= 512 q columns), V' = [V | 1] stationary [keys, 33]; O'^T and the denominator
    row come out of one PSUM bank as [D + 1, q].
    norm="pe" (default): O'^T is evicted to fp32 SBUF (ACT, or DVE with evict="dve") and turned q-major by fp32 PE
      transposes, so 1 / max(l, 2^-115) is a [128, chunks] DVE reciprocal (exact) and the output is o [B, J, D].
    norm="dve": the reciprocal runs on the one-partition denominator row (~6 ns per q: binds the DVE at J = 416),
      broadcast to D partitions (nc_stream_shuffle), one multiply; output oT [B, D, J].
    Tried and dropped: GpSimd rsqrt^2 + Newton (~2.5 us per GpSimd op on one partition), the Scalar Engine's
    reciprocal (accurate only on [2^-42, 2^42), narrower than l's range), exp(-ln l) on ACT (wrong on the simulator's
    large-logit stress case), and P^T as the stationary operand (interleaved PSUM accumulation groups: UB).
    bias_dve: fraction of (key-tile group, q block) jobs whose bias is added by the Vector Engine while evicting
      the scores (c * bias + PSUM -> fp32 SBUF, then ACT exp from SBUF) instead of the identity matmul: moves PE work
      to the DVE.
    bias_exact: biasT is bias^T (not divided by scale); the identity matmul uses bf16(1 / scale) * I and the DVE adds
      bf16(1 / scale) * bias (scalar_tensor_tensor, ~20% slower than the plain add in the perf model).
    rowtile: process batches in pairs, the second one's [K | 1] / [Q | -m/scale] at SBUF partitions 64..96, and run
      the two QK matmuls (contraction 33 <= 64 rows) in the PE's two 64-row tiles (nc_matmul tiling mode,
      tile_position (0, 0) and (64, 0)), which may execute in parallel (compiler perf model: -2.5% at 416 and 960).
    (is_moving_onezero on the fp32 transposes: no effect in the compiler perf model, not used.)
    """
    B, D, J = qT.shape
    H = biasT.shape[0]
    assert tuple(kT.shape) == (B, D, J) and tuple(v.shape) == (B, J, D), (kT.shape, v.shape)
    assert tuple(negm.shape) == (B, 1, J) and tuple(biasT.shape) == (H, J, J), (negm.shape, biasT.shape)
    assert D == 32, "K-24 v2: D must be 32 (denominator row at partition 32 for nc_stream_shuffle)"
    assert norm in ("pe", "dve") and evict in ("act", "dve"), (norm, evict)
    tp = norm == "pe"
    if s_bufs is None:      # PSUM: 8 banks of 2 KiB per partition; norm="pe" needs room for the transposes
        s_bufs = 2 if tp else 3
    out = nl.ndarray((B, J, D) if tp else (B, D, J), dtype=qT.dtype, buffer=nl.shared_hbm)

    grid_ndim = nl.program_ndim()
    nprog, pid = (nl.num_programs(axes=0), nl.program_id(axis=0)) if grid_ndim != 0 else (1, 0)
    pl = plan(B, D, J, H, group, nprog)
    ktiles, qblks, groups, rows = pl["ktiles"], pl["qblks"], pl["groups"], pl["rows"]
    batches = pl["batches"][pid]
    nkt = len(ktiles)
    gmax = max(len(g) for g in groups)
    Da = D + 1
    nqb = len(qblks)
    pair = 2 if rowtile else 1                        # batches per q/k slot (rowtile: partition bases 0 and 64)
    PB = 64 if rowtile else 0
    assert Da <= 64 or not rowtile

    coef = bf16_round(1.0 / scale) if bias_exact else 1.0      # bias multiplier in S units (exact in bf16)
    identc = nl.shared_identity_matrix(PMAX, dtype=nl.bfloat16)
    if bias_exact:
        ident = identc
        identc = nl.ndarray((PMAX, PMAX), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=identc, data=ident, op0=nl.multiply, operand0=coef)
    nj = nqb * len(groups)                            # jobs (q block x key-tile group) per batch
    lag = lag * pair
    nq = 2 + (lag - 1) // (nj * pair)                 # q/k slots: a prefetch never waits on the pipeline lag
    heads = []
    for b in batches:
        if b // rows not in heads:
            heads.append(b // rows)
    nbias = min(2, len(heads))
    qk_rows = PB + Da if rowtile else Da
    bias_sb = [nl.ndarray((PMAX, nkt, J), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(nbias)]
    q_sb = [nl.ndarray((qk_rows, J), dtype=qT.dtype, buffer=nl.sbuf) for _ in range(nq)]
    k_sb = [nl.ndarray((qk_rows, J), dtype=kT.dtype, buffer=nl.sbuf) for _ in range(nq)]
    v_sb = [nl.ndarray((PMAX, nkt, Da), dtype=v.dtype, buffer=nl.sbuf) for _ in range(nq * pair)]
    s_ps = [nl.ndarray((PMAX, gmax, QBLK), dtype=nl.float32, buffer=nl.psum) for _ in range(s_bufs)]
    p_sb = [nl.ndarray((PMAX, gmax, QBLK), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(p_bufs * pair)]
    sf_sb = ([nl.ndarray((PMAX, gmax, QBLK), dtype=nl.float32, buffer=nl.sbuf) for _ in range(2)]
             if bias_dve > 0 else None)
    o_ps = [nl.ndarray((Da, QBLK), dtype=nl.float32, buffer=nl.psum) for _ in range(o_bufs)]
    nob = 2 * pair
    if tp:
        nch = QBLK // PMAX
        ident32 = nl.shared_identity_matrix(PMAX, dtype=nl.float32)
        oe_sb = [nl.ndarray((Da, QBLK), dtype=nl.float32, buffer=nl.sbuf) for _ in range(o_bufs)]
        t_ps = [nl.ndarray((PMAX, nch, Da), dtype=nl.float32, buffer=nl.psum) for _ in range(o_bufs)]
        r_sb = [nl.ndarray((PMAX, nch), dtype=nl.float32, buffer=nl.sbuf) for _ in range(o_bufs)]
        o_sb = [nl.ndarray((PMAX, (J + PMAX - 1) // PMAX, D), dtype=qT.dtype, buffer=nl.sbuf) for _ in range(nob)]
    else:
        o_sb = [nl.ndarray((D, J), dtype=qT.dtype, buffer=nl.sbuf) for _ in range(nob)]
        r_sb = [nl.ndarray((Da, QBLK), dtype=nl.float32, buffer=nl.sbuf) for _ in range(o_bufs)]
        w_sb = [nl.ndarray((Da, QBLK), dtype=nl.float32, buffer=nl.sbuf) for _ in range(o_bufs)]
        l_sb = [nl.ndarray((D, QBLK), dtype=nl.float32, buffer=nl.sbuf) for _ in range(o_bufs)]
    # constant rows: K' = [K | 1] (row D), V' = [V | 1] (column D); the loads below never write them
    for s in range(nq):
        for h in range(pair):
            nisa.memset(k_sb[s][h * PB + D:h * PB + Da, :], value=1.0)
    for s in range(nq * pair):
        nisa.memset(v_sb[s][:, :, D:Da], value=1.0)

    def slot(bi):
        """(q/k slot, partition base, v slot) of batch index bi."""
        return (bi // pair) % nq, (bi % pair) * PB, bi % (nq * pair)

    nb = len(batches)
    if rowtile:     # pairs of batches, job by job: (b0, qi, gi), (b1, qi, gi), ... -> paired QK matmuls
        jobs = [(bi, batches[bi], qi, gi) for p0 in range(0, nb, 2) for qi in range(nqb) for gi in range(len(groups))
                for bi in range(p0, min(p0 + 2, nb))]
        obi = {(bi, qi): ((bi // 2) * nqb + qi) * 2 + bi % 2 for bi in range(nb) for qi in range(nqb)}
    else:
        jobs = [(bi, b, qi, gi) for bi, b in enumerate(batches) for qi in range(nqb) for gi in range(len(groups))]
        obi = {(bi, qi): bi * nqb + qi for bi in range(nb) for qi in range(nqb)}
    head_last_job, last_job = {}, {}
    for c, (bi, b, qi, gi) in enumerate(jobs):
        head_last_job[heads.index(b // rows)] = c
        last_job[bi] = c
    state = {"loaded": set(), "bias": set(), "pending": [], "ndve": 0}

    # Program order is the semantics (the compiler only overlaps what the dependencies allow), so a load into a
    # slot is emitted only after every PV that reads the slot's previous contents has been emitted.
    def flush_until(c):
        while state["pending"] and state["pending"][0] <= c:
            pv_job(state["pending"].pop(0))

    def load_bias(hi):
        if hi in state["bias"] or hi >= len(heads):
            return
        if hi >= nbias:
            flush_until(head_last_job[hi - nbias])
        state["bias"].add(hi)
        dst = bias_sb[hi % nbias]
        for t, (k0, kn) in enumerate(ktiles):
            _dma(dst[:kn, t, :], biasT[heads[hi], k0:k0 + kn, :], dge)

    def load_qkv(bi):
        if bi in state["loaded"] or bi >= nb:
            return
        if bi >= nq * pair:
            flush_until(last_job[bi - nq * pair])
        state["loaded"].add(bi)
        (s, pb, vs), b = slot(bi), batches[bi]
        _dma(q_sb[s][pb:pb + D, :], qT[b], dge)
        _dma(q_sb[s][pb + D:pb + Da, :], negm[b], dge)
        _dma(k_sb[s][pb:pb + D, :], kT[b], dge)
        for t, (k0, kn) in enumerate(ktiles):
            _dma(v_sb[vs][:kn, t, 0:D], v[b, k0:k0 + kn, :], dge)

    def scores_and_exp(cs):
        """Scores and exp of the jobs cs (one job, or a pair with the same q block and key tiles: rowtile)."""
        js = []
        for c in cs:
            bi, b, qi, gi = jobs[c]
            s, pb, _ = slot(bi)
            js.append({"c": c, "s": s, "pb": pb, "bs": bias_sb[heads.index(b // rows) % nbias], "q": qblks[qi],
                       "st": s_ps[c % s_bufs], "pt": p_sb[c % (p_bufs * pair)], "g": groups[gi],
                       "dve": bias_on_dve(c, bias_dve)})
        g = js[0]["g"]
        kn = ktiles[g[0]][1]
        for j, t in enumerate(g):
            k0 = ktiles[t][0]
            for x in js:
                q0, qn = x["q"]
                if not x["dve"]:
                    nisa.nc_matmul(x["st"][:kn, j, :qn], identc[:kn, :kn], x["bs"][:kn, t, q0:q0 + qn],
                                   accumulate=False)
            for x in js:
                q0, qn = x["q"]
                s, pb = x["s"], x["pb"]
                kw = {"tile_position": (pb, 0), "tile_size": (64, _tile(kn))} if rowtile else {}
                nisa.nc_matmul(x["st"][:kn, j, :qn], k_sb[s][pb:pb + Da, k0:k0 + kn], q_sb[s][pb:pb + Da, q0:q0 + qn],
                               accumulate=not x["dve"], **kw)
        for x in js:
            q0, qn = x["q"]
            st, pt, src = x["st"], x["pt"], x["st"]
            if x["dve"]:
                sf = sf_sb[state["ndve"] % 2]
                state["ndve"] += 1
                bsl = x["bs"][:kn, g[0]:g[0] + len(g), q0:q0 + qn]
                if bias_exact:
                    nisa.scalar_tensor_tensor(dst=sf[:kn, :len(g), :qn], data=bsl, op0=nl.multiply, operand0=coef,
                                              op1=nl.add, operand1=st[:kn, :len(g), :qn])
                else:
                    nisa.tensor_tensor(dst=sf[:kn, :len(g), :qn], data1=st[:kn, :len(g), :qn], data2=bsl, op=nl.add)
                src = sf
            nisa.activation(dst=pt[:kn, :len(g), :qn], op=nl.exp, data=src[:kn, :len(g), :qn], scale=scale)

    def normalise(bi, b, qi, ob):
        q0, qn = qblks[qi]
        op = o_ps[ob]
        if tp:
            # O'^T [D + 1, q] -> SBUF (fp32) -> PE transposes (bit-exact, fp32) -> O' [q, D + 1] per 128-q chunk: the
            # denominator becomes a per-partition scalar, so 1 / l is a [128, chunks] reciprocal and the output is
            # q-major (the current kernel's o [B, J, D] layout).
            oe, tps, r, os_ = oe_sb[ob], t_ps[ob], r_sb[ob], o_sb[bi % nob]
            if evict == "act":
                nisa.activation(dst=oe[:, :qn], op=nl.copy, data=op[:, :qn])
            else:
                nisa.tensor_copy(dst=oe[:, :qn], src=op[:, :qn])
            chunks = [(c0, min(PMAX, qn - c0)) for c0 in range(0, qn, PMAX)]
            for ci, (c0, n) in enumerate(chunks):
                nisa.nc_matmul(tps[:n, ci, :], oe[:, c0:c0 + n], ident32[:Da, :Da], is_transpose=True)
            nfull = sum(1 for _, n in chunks if n == PMAX)
            if nfull:
                nisa.tensor_scalar(dst=r[:, 0:nfull], data=tps[:, 0:nfull, D], op0=nl.maximum, operand0=L_FLOOR)
                nisa.reciprocal(dst=r[:, 0:nfull], data=r[:, 0:nfull])
            if nfull < len(chunks):
                n = chunks[-1][1]
                nisa.tensor_scalar(dst=r[:n, nfull:nfull + 1], data=tps[:n, nfull, D:Da], op0=nl.maximum,
                                   operand0=L_FLOOR)
                nisa.reciprocal(dst=r[:n, nfull:nfull + 1], data=r[:n, nfull:nfull + 1])
            for ci, (c0, n) in enumerate(chunks):
                cg = (q0 + c0) // PMAX
                nisa.tensor_scalar(dst=os_[:n, cg, :], data=tps[:n, ci, 0:D], op0=nl.multiply,
                                   operand0=r[:n, ci:ci + 1])
            if qi == nqb - 1:
                for cg in range((J + PMAX - 1) // PMAX):
                    n = min(PMAX, J - cg * PMAX)
                    _dma(out[b, cg * PMAX:cg * PMAX + n, :], os_[:n, cg, :], dge)
            return
        r, w, lb = r_sb[ob], w_sb[ob], l_sb[ob]
        nisa.tensor_scalar(dst=r[D:Da, :qn], data=op[D:Da, :qn], op0=nl.maximum, operand0=L_FLOOR)
        nisa.reciprocal(dst=w[D:Da, :qn], data=r[D:Da, :qn])
        nisa.nc_stream_shuffle(src=w[D:Da, :qn], dst=lb[:, :qn], shuffle_mask=[0] * 32)
        nisa.tensor_tensor(dst=o_sb[bi % nob][:, q0:q0 + qn], data1=op[0:D, :qn], data2=lb[:, :qn], op=nl.multiply)
        if qi == nqb - 1:
            _dma(out[b], o_sb[bi % nob], dge)

    def pv_job(c):
        bi, b, qi, gi = jobs[c]
        vs = slot(bi)[2]
        q0, qn = qblks[qi]
        pt, ob = p_sb[c % (p_bufs * pair)], obi[(bi, qi)] % o_bufs
        op = o_ps[ob]
        for j, t in enumerate(groups[gi]):
            kn = ktiles[t][1]
            nisa.nc_matmul(op[:, :qn], v_sb[vs][:kn, t, :], pt[:kn, j, :qn], accumulate=(t > 0))
        if gi == len(groups) - 1:
            normalise(bi, b, qi, ob)
            if qi == nqb - 1:
                load_qkv(bi + nq * pair)              # this batch's slot is free (in program order): prefetch
                hi = heads.index(b // rows)
                if c == head_last_job[hi]:
                    load_bias(hi + nbias)

    for hi in range(nbias):
        load_bias(hi)
    for bi in range(min(nq * pair, nb)):
        load_qkv(bi)
    c = 0
    while c < len(jobs):
        cs = [c]
        if rowtile and c + 1 < len(jobs) and jobs[c + 1][2:] == jobs[c][2:] and jobs[c + 1][0] != jobs[c][0]:
            cs.append(c + 1)
        for x in cs:
            bi, b, qi, gi = jobs[x]
            load_bias(heads.index(b // rows))         # no-ops unless a prefetch could not be placed earlier
            load_qkv(bi)
        scores_and_exp(cs)
        state["pending"].extend(cs)
        while len(state["pending"]) > lag:
            pv_job(state["pending"].pop(0))
        c += len(cs)
    flush_until(len(jobs))
    return out
