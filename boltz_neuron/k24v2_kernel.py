"""K-24 v2: triangle-attention softmax core with keys on partitions (no P -> P^T transpose). NKI 0.8, NeuronCore-v3.

Opt-in with BOLTZ_NEURON_K24_IMPL=v2 (wiring and the torch side in boltz_neuron/k24v2.py). Per batch b (head-major,
b = h * rows + i; bias_heads = H) and per key tile kt (<= 128 keys, on partitions) x query block (<= 512 q, free):

    S^T[k, q]  = I^T @ B^T[h][k, q]                       PE, accumulate=False: PSUM initialised by a matmul
               + [K | 1]^T @ [Q | -m/scale]^T              PE, accumulate=True: contraction D + 1 = 33 rows
    P^T[k, q]  = exp(scale * S^T[k, q])                    ACT, PSUM -> SBUF bf16, already in the layout PV needs
    O'^T[:, q] += [V | 1]^T @ P^T                          PE, V' = [V | 1] stationary [keys, 33], P^T moving (<= 512 q)
    O^T[d, q]  = O'^T[d, q] / max(O'^T[D, q], 2^-115)       DVE: row D of O'^T is the softmax denominator; it is
                                                           broadcast to partitions 0..D-1 with nc_stream_shuffle

so there is no row max (the per-q stabiliser m enters through the extra contraction row; the caller guarantees
m >= max_k(scale * q.k + bias) - 40, see k24v2.stabiliser), no partition reduction and no transpose of P.

NeuronCore-v3 rules relied on (nki 0.8 nisa.nc_matmul docstring):
  * "accumulate=False: Overwrites the PSUM destination. The first matmul targeting a PSUM location must use this
    overwrite mode"; "On NeuronCore-v3, matmul accumulating into a PSUM location that was value-initialized by a
    non-matmul instruction (e.g., memset, tensor_copy) is not supported" -> the bias enters by an identity matmul
    with accumulate=False, QK accumulates onto it (the K-24 pattern; stock nkilib's preload is UB on v3).
  * dst must be fp32 PSUM on v3; stationary/moving must be SBUF; contraction on the partition axis (<= 128).
  * nc_stream_shuffle: src/dst start partition may be in different quadrants when 32 partitions are active
    (start 0/32/64/96), so the denominator row at partition D = 32 broadcasts to partitions 0..31 in one instruction.

Inputs (DRAM): qT, kT [B, D, J] (bf16), v [B, J, D], negm [B, 1, J] (= -m / scale, same dtype as q),
biasT [H, J, J] bf16 (= (bias / scale)^T: biasT[h, k, q], key mask folded in). Output oT [B, D, J] (q dtype).
"""
import nki
import nki.isa as nisa
import nki.language as nl

PMAX = 128
QBLK = 512          # q columns per matmul: one 2 KiB PSUM bank of fp32
L_FLOOR = 2.0 ** -115   # denominator guard: a row with no unmasked key (l = 0) gives 0, not NaN
L_SHIFT = 2.0 ** 28     # norm="pool": 2^28 * [2^-115, 2^69] = rsqrt's accurate range [2^-87, 2^97]
_DGE = {"none": "none", "sw": "swdge", "hw": "hwdge"}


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


@nki.jit
def k24v2_attention(qT, kT, v, negm, biasT, scale=1.0, pv="moving", norm="pool", bias_dve=0.0, group=2, s_bufs=3,
                    p_bufs=3, o_bufs=2, lag=2, dge="none", onezero=False):
    """softmax(scale * (q k^T + biasT[h]^T) - m) v per batch. See the module docstring.

    pv="moving" (default): P^T is the moving operand (<= 512 q columns), V' = [V | 1] stationary; O^T and the
      denominator row come out of PSUM as [D + 1, q]; output oT [B, D, J].
      norm: how 1 / l is formed from the denominator row (one partition, q on the free axis):
        "pool": Vector guard max(l, 2^-115) * 2^28 -> GpSimd rsqrt, square and one Newton step (fp32, ~1 ulp) -> Vector
                broadcast (nc_stream_shuffle) + multiply. Keeps the slow single-partition reciprocal off the DVE.
        "dve":  nisa.reciprocal on the Vector Engine (exact; ~6 ns per q on one partition).
    pv="stationary": P^T is the stationary operand, V' = [V | 1] moving (33 columns): O' comes out as [q, D + 1]
      (q on partitions), 1 / l is a [q, 1] Vector reciprocal; output o [B, J, D] (the current kernel's layout).
    bias_dve: fraction of (key-tile group, q block) jobs whose bias is added by the Vector Engine while evicting
      the scores (fp32 SBUF, then ACT exp from SBUF) instead of the identity matmul: moves PE work to the DVE.
    """
    B, D, J = qT.shape
    H = biasT.shape[0]
    assert tuple(kT.shape) == (B, D, J) and tuple(v.shape) == (B, J, D), (kT.shape, v.shape)
    assert tuple(negm.shape) == (B, 1, J) and tuple(biasT.shape) == (H, J, J), (negm.shape, biasT.shape)
    assert D == 32, "K-24 v2: D must be 32 (denominator row at partition 32 for nc_stream_shuffle)"
    assert pv in ("moving", "stationary") and norm in ("pool", "dve"), (pv, norm)
    moving = pv == "moving"
    out = nl.ndarray((B, D, J) if moving else (B, J, D), dtype=qT.dtype, buffer=nl.shared_hbm)

    grid_ndim = nl.program_ndim()
    nprog, pid = (nl.num_programs(axes=0), nl.program_id(axis=0)) if grid_ndim != 0 else (1, 0)
    pl = plan(B, D, J, H, group, nprog)
    ktiles, qblks, groups, rows = pl["ktiles"], pl["qblks"], pl["groups"], pl["rows"]
    batches = pl["batches"][pid]
    nkt = len(ktiles)
    gmax = max(len(g) for g in groups)
    Da = D + 1
    nqc = QBLK // PMAX                                # 128-q chunks per q block (pv="stationary")

    ident = nl.shared_identity_matrix(PMAX, dtype=nl.bfloat16)
    nj = len(qblks) * len(groups)                     # jobs (q block x key-tile group) per batch
    nq = 2 + (lag - 1) // nj                          # q/k/v slots: a prefetch never waits on the pipeline lag
    heads = []
    for b in batches:
        if b // rows not in heads:
            heads.append(b // rows)
    nbias = min(2, len(heads))
    bias_sb = [nl.ndarray((PMAX, nkt, J), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(nbias)]
    q_sb = [nl.ndarray((Da, J), dtype=qT.dtype, buffer=nl.sbuf) for _ in range(nq)]
    k_sb = [nl.ndarray((Da, J), dtype=kT.dtype, buffer=nl.sbuf) for _ in range(nq)]
    v_sb = [nl.ndarray((PMAX, nkt, Da), dtype=v.dtype, buffer=nl.sbuf) for _ in range(nq)]
    s_ps = [nl.ndarray((PMAX, gmax, QBLK), dtype=nl.float32, buffer=nl.psum) for _ in range(s_bufs)]
    p_sb = [nl.ndarray((PMAX, gmax, QBLK), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(p_bufs)]
    sf_sb = ([nl.ndarray((PMAX, gmax, QBLK), dtype=nl.float32, buffer=nl.sbuf) for _ in range(2)]
             if bias_dve > 0 else None)
    if moving:
        o_sb = [nl.ndarray((D, J), dtype=qT.dtype, buffer=nl.sbuf) for _ in range(2)]
        o_ps = [nl.ndarray((Da, QBLK), dtype=nl.float32, buffer=nl.psum) for _ in range(o_bufs)]
        r_sb = [nl.ndarray((Da, QBLK), dtype=nl.float32, buffer=nl.sbuf) for _ in range(o_bufs)]
        w_sb = [nl.ndarray((Da, QBLK), dtype=nl.float32, buffer=nl.sbuf) for _ in range(o_bufs)]
        l_sb = [nl.ndarray((D, QBLK), dtype=nl.float32, buffer=nl.sbuf) for _ in range(o_bufs)]
    else:
        nqc_all = (J + PMAX - 1) // PMAX
        o_sb = [nl.ndarray((PMAX, nqc_all, D), dtype=qT.dtype, buffer=nl.sbuf) for _ in range(2)]
        o_ps = [nl.ndarray((PMAX, nqc, Da), dtype=nl.float32, buffer=nl.psum) for _ in range(o_bufs)]
        r_sb = [nl.ndarray((PMAX, nqc), dtype=nl.float32, buffer=nl.sbuf) for _ in range(o_bufs)]
    # constant rows: K' = [K | 1] (row D), V' = [V | 1] (column D); the loads below never write them
    for s in range(nq):
        nisa.memset(k_sb[s][D:Da, :], value=1.0)
        nisa.memset(v_sb[s][:, :, D:Da], value=1.0)

    jobs = [(bi, b, qi, gi) for bi, b in enumerate(batches) for qi in range(len(qblks)) for gi in range(len(groups))]
    head_last_job = {}
    for c, (bi, b, qi, gi) in enumerate(jobs):
        head_last_job[heads.index(b // rows)] = c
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
        if bi in state["loaded"] or bi >= len(batches):
            return
        if bi >= nq:
            flush_until((bi - nq + 1) * nj - 1)
        state["loaded"].add(bi)
        s, b = bi % nq, batches[bi]
        _dma(q_sb[s][0:D, :], qT[b], dge)
        _dma(q_sb[s][D:Da, :], negm[b], dge)
        _dma(k_sb[s][0:D, :], kT[b], dge)
        for t, (k0, kn) in enumerate(ktiles):
            _dma(v_sb[s][:kn, t, 0:D], v[b, k0:k0 + kn, :], dge)

    def scores_and_exp(c):
        bi, b, qi, gi = jobs[c]
        s, bs = bi % nq, bias_sb[heads.index(b // rows) % nbias]
        q0, qn = qblks[qi]
        st, pt = s_ps[c % s_bufs], p_sb[c % p_bufs]
        g = groups[gi]
        kn = ktiles[g[0]][1]
        on_dve = bias_on_dve(c, bias_dve)
        for j, t in enumerate(g):
            k0 = ktiles[t][0]
            if not on_dve:
                nisa.nc_matmul(st[:kn, j, :qn], ident[:kn, :kn], bs[:kn, t, q0:q0 + qn], accumulate=False,
                               is_stationary_onezero=onezero)
            nisa.nc_matmul(st[:kn, j, :qn], k_sb[s][:, k0:k0 + kn], q_sb[s][:, q0:q0 + qn], accumulate=not on_dve)
        src = st
        if on_dve:
            sf = sf_sb[state["ndve"] % 2]
            state["ndve"] += 1
            nisa.tensor_tensor(dst=sf[:kn, :len(g), :qn], data1=st[:kn, :len(g), :qn],
                               data2=bs[:kn, g[0]:g[0] + len(g), q0:q0 + qn], op=nl.add)
            src = sf
        nisa.activation(dst=pt[:kn, :len(g), :qn], op=nl.exp, data=src[:kn, :len(g), :qn], scale=scale)

    def normalise_moving(bi, b, qi, ob):
        q0, qn = qblks[qi]
        op, r, w, lb = o_ps[ob], r_sb[ob], w_sb[ob], l_sb[ob]
        if norm == "dve":
            nisa.tensor_scalar(dst=r[D:Da, :qn], data=op[D:Da, :qn], op0=nl.maximum, operand0=L_FLOOR)
            nisa.reciprocal(dst=w[D:Da, :qn], data=r[D:Da, :qn])
            nisa.nc_stream_shuffle(src=w[D:Da, :qn], dst=lb[:, :qn], shuffle_mask=[0] * 32)
            nisa.tensor_tensor(dst=o_sb[bi % 2][:, q0:q0 + qn], data1=op[0:D, :qn], data2=lb[:, :qn], op=nl.multiply)
        else:
            # 1 / l on GpSimd (idle otherwise; the single-partition DVE reciprocal costs ~6 ns per q): r = 2^28 l lies
            # in rsqrt's accurate range [2^-87, 2^97] for l in [L_FLOOR = 2^-115, 2^69]; y = rsqrt(r)^2 then one
            # Newton step y (2 - r y) squares rsqrt's relative error; the 2^28 is folded into the final multiply.
            nisa.tensor_scalar(dst=r[D:Da, :qn], data=op[D:Da, :qn], op0=nl.maximum, operand0=L_FLOOR,
                               op1=nl.multiply, operand1=L_SHIFT)
            nisa.activation(dst=w[D:Da, :qn], op=nl.rsqrt, data=r[D:Da, :qn], engine=nisa.gpsimd_engine)
            nisa.tensor_tensor(dst=w[D:Da, :qn], data1=w[D:Da, :qn], data2=w[D:Da, :qn], op=nl.multiply,
                               engine=nisa.gpsimd_engine)
            nisa.tensor_tensor(dst=r[D:Da, :qn], data1=r[D:Da, :qn], data2=w[D:Da, :qn], op=nl.multiply,
                               engine=nisa.gpsimd_engine)
            nisa.tensor_scalar(dst=r[D:Da, :qn], data=r[D:Da, :qn], op0=nl.multiply, operand0=-1.0, op1=nl.add,
                               operand1=2.0, engine=nisa.gpsimd_engine)
            nisa.tensor_tensor(dst=w[D:Da, :qn], data1=w[D:Da, :qn], data2=r[D:Da, :qn], op=nl.multiply,
                               engine=nisa.gpsimd_engine)
            nisa.nc_stream_shuffle(src=w[D:Da, :qn], dst=lb[:, :qn], shuffle_mask=[0] * 32)
            nisa.scalar_tensor_tensor(dst=o_sb[bi % 2][:, q0:q0 + qn], data=op[0:D, :qn], op0=nl.multiply,
                                      operand0=L_SHIFT, op1=nl.multiply, operand1=lb[:, :qn])
        if qi == len(qblks) - 1:
            _dma(out[b], o_sb[bi % 2], dge)

    def normalise_stationary(bi, b, qi, ob):
        q0, qn = qblks[qi]
        op, r, os_ = o_ps[ob], r_sb[ob], o_sb[bi % 2]
        chunks = [(c0, min(PMAX, qn - c0)) for c0 in range(0, qn, PMAX)]
        nfull = sum(1 for _, n in chunks if n == PMAX)
        if nfull:
            nisa.tensor_scalar(dst=r[:, 0:nfull], data=op[:, 0:nfull, D], op0=nl.maximum, operand0=L_FLOOR)
            nisa.reciprocal(dst=r[:, 0:nfull], data=r[:, 0:nfull])
        if nfull < len(chunks):
            n = chunks[-1][1]
            nisa.tensor_scalar(dst=r[:n, nfull:nfull + 1], data=op[:n, nfull, D:Da], op0=nl.maximum,
                               operand0=L_FLOOR)
            nisa.reciprocal(dst=r[:n, nfull:nfull + 1], data=r[:n, nfull:nfull + 1])
        for ci, (c0, n) in enumerate(chunks):
            cg = (q0 + c0) // PMAX
            nisa.tensor_scalar(dst=os_[:n, cg, :], data=op[:n, ci, 0:D], op0=nl.multiply, operand0=r[:n, ci:ci + 1])
        if qi == len(qblks) - 1:
            for cg in range((J + PMAX - 1) // PMAX):
                n = min(PMAX, J - cg * PMAX)
                _dma(out[b, cg * PMAX:cg * PMAX + n, :], os_[:n, cg, :], dge)

    def pv_job(c):
        bi, b, qi, gi = jobs[c]
        s = bi % nq
        q0, qn = qblks[qi]
        pt, ob = p_sb[c % p_bufs], (bi * len(qblks) + qi) % o_bufs
        op = o_ps[ob]
        for j, t in enumerate(groups[gi]):
            kn = ktiles[t][1]
            if moving:
                nisa.nc_matmul(op[:, :qn], v_sb[s][:kn, t, :], pt[:kn, j, :qn], accumulate=(t > 0))
            else:
                for ci, c0 in enumerate(range(0, qn, PMAX)):
                    n = min(PMAX, qn - c0)
                    nisa.nc_matmul(op[:n, ci, :], pt[:kn, j, c0:c0 + n], v_sb[s][:kn, t, :], accumulate=(t > 0))
        if gi == len(groups) - 1:
            (normalise_moving if moving else normalise_stationary)(bi, b, qi, ob)
            if qi == len(qblks) - 1:
                load_qkv(bi + nq)                     # this batch's slot is free (in program order): prefetch
                hi = heads.index(b // rows)
                if c == head_last_job[hi]:
                    load_bias(hi + nbias)

    for hi in range(nbias):
        load_bias(hi)
    for bi in range(min(nq, len(batches))):
        load_qkv(bi)
    for c in range(len(jobs)):
        bi, b, qi, gi = jobs[c]
        load_bias(heads.index(b // rows))             # no-ops unless a prefetch could not be placed earlier
        load_qkv(bi)
        scores_and_exp(c)
        state["pending"].append(c)
        while len(state["pending"]) > lag:
            pv_job(state["pending"].pop(0))
    flush_until(len(jobs))
    return out
