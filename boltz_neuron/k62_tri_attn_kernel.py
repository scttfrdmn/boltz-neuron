"""K-62: purpose-built triangle-attention core (opt-in: BOLTZ_NEURON_K62=1 with BOLTZ_NEURON_TRI_ATTN=k24).

Per batch b (head-major, b = h * IC + i):  o[b] = softmax(scale * q[b] k[b]^T + bias[h]) v[b]
  qT  [B, D, J] bf16  (q transposed: d on partitions)
  kT  [B, D, J] bf16
  v   [B, J, D] bf16
  bias[H, J, J] fp32  bias / scale (includes the key mask)
  out [B, J, D] bf16
D = 32; no causal mask; single-pass softmax over all J keys (J <= ~1408).

Structure: 4 rows i of the same head h form a group. Their q^T / k^T sit on SBUF partitions 0/32/64/96, so the 4
QK^T matmuls are explicit 32-row tiles (tile_position=(32t, 0), tile_size=(32, 128)), each into its own PSUM tile,
and the PE runs them concurrently. The head's bias stays resident in SBUF (fp32) and is added on the Vector Engine
while evicting PSUM (one scalar_tensor_tensor: scale * psum + bias, fused row max). Exp on the Scalar Engine with a
fused row sum; P^T by DMA transpose; PV with P^T stationary; 1/sum applied at the end. LNC=2: the two physical
cores split the heads.
"""
import nki
import nki.isa as nisa
import nki.language as nl

_QT = 128     # queries per tile
_KB = 128     # keys per PV block / transpose block
_MM = 512     # moving columns per QK matmul (one PSUM bank of fp32)
_G = 4        # rows packed per group (4 x D=32 = 128 partitions)


@nki.jit
def tri_attn_packed(qT, kT, v, bias, scale=1.0, bias_mode="pe", dge="none", pt="dma", pv="row", ptc="auto"):
    B, D, J = qT.shape
    H = bias.shape[0]
    assert D * _G == 128, "K-62 kernel needs D = 32"
    assert B % H == 0
    IC = B // H
    assert IC % _G == 0
    out = nl.ndarray((B, J, D), dtype=qT.dtype, buffer=nl.shared_hbm)
    # dge="none": static DMA descriptors (keeps descriptor generation off GpSimd); "auto": compiler default
    dkw = {"dge_mode": nisa.dge_mode.none} if dge == "none" else {}
    # engine for the P^T PSUM -> SBUF copy (pt="pe"): auto | act (Scalar) | split (Vector / Scalar alternating per row)
    def _ptc_eng(t):
        if ptc == "act":
            return {"engine": nisa.scalar_engine}
        if ptc == "split":
            return {"engine": nisa.vector_engine if (t % 2 == 0) else nisa.scalar_engine}
        return {}

    if nl.program_ndim() != 0:
        nprg = nl.num_programs(axes=0)
        pid = nl.program_id(axis=0)
    else:
        nprg = 1
        pid = 0
    assert H % nprg == 0
    hpp = H // nprg

    nq = (J + _QT - 1) // _QT
    nkb = (J + _KB - 1) // _KB
    nmm = (J + _MM - 1) // _MM
    ngrp = IC // _G

    for hh in range(hpp):
        h = pid * hpp + hh
        # resident per-head bias: [q_in_tile, qt, key]
        # pe: bf16 copy (enters PSUM via an identity matmul); evict: fp32 (added on the Vector Engine)
        # bias_mode: pe (all 4 rows: identity-matmul PSUM init from a bf16 copy) | evict (all rows: fp32 DVE add)
        # | mixM (rows t < M pe, the rest evict; both copies resident). Bias input is always bias / scale.
        n_pe = 4 if bias_mode == "pe" else (0 if bias_mode == "evict" else int(bias_mode[3:]))
        bias_bf = nl.ndarray((_QT, nq, J), dtype=nl.bfloat16, buffer=nl.sbuf) if n_pe > 0 else None
        bias_f = nl.ndarray((_QT, nq, J), dtype=nl.float32, buffer=nl.sbuf)
        for qt in range(nq):
            nqr = min(_QT, J - qt * _QT)
            nisa.dma_copy(dst=bias_f[0:nqr, qt, 0:J], src=bias[h, qt * _QT:qt * _QT + nqr, 0:J])
            if n_pe > 0:
                nisa.tensor_copy(dst=bias_bf[0:nqr, qt, 0:J], src=bias_f[0:nqr, qt, 0:J])
        ident = nl.shared_identity_matrix(128, dtype=nl.bfloat16)

        for g in range(ngrp):
            b0 = h * IC + g * _G
            q_sb = nl.ndarray((128, J), dtype=nl.bfloat16, buffer=nl.sbuf)
            k_sb = nl.ndarray((128, J), dtype=nl.bfloat16, buffer=nl.sbuf)
            v_sb = nl.ndarray((_KB, _G, nkb, D), dtype=nl.bfloat16, buffer=nl.sbuf)
            for t in range(_G):
                nisa.dma_copy(dst=q_sb[t * D:(t + 1) * D, 0:J], src=qT[b0 + t, 0:D, 0:J], **dkw)
                nisa.dma_copy(dst=k_sb[t * D:(t + 1) * D, 0:J], src=kT[b0 + t, 0:D, 0:J], **dkw)
                for kb in range(nkb):
                    nk = min(_KB, J - kb * _KB)
                    nisa.dma_copy(dst=v_sb[0:nk, t, kb, 0:D], src=v[b0 + t, kb * _KB:kb * _KB + nk, 0:D], **dkw)

            for qt in range(nq):
                q0 = qt * _QT
                nqr = min(_QT, J - q0)
                o_sb = nl.ndarray((_QT, _G, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                s_sb = nl.ndarray((_QT, _G, J), dtype=nl.float32, buffer=nl.sbuf)
                mx = nl.ndarray((_QT, _G, nmm), dtype=nl.float32, buffer=nl.sbuf)
                for c in range(nmm):
                    k0 = c * _MM
                    nf = min(_MM, J - k0)
                    pss = []
                    for t in range(_G):
                        ps = nl.ndarray((_QT, _MM), dtype=nl.float32, buffer=nl.psum)
                        if t < n_pe:
                            # PSUM = bias (matmul-initialised, so the QK accumulate below is legal on NC-v3)
                            nisa.nc_matmul(dst=ps[0:nqr, 0:nf], stationary=ident[0:nqr, 0:nqr],
                                           moving=bias_bf[0:nqr, qt, k0:k0 + nf], accumulate=False)
                        pss.append(ps)
                    # ---- 4 concurrent 32-row QK^T tiles (rows 0/32/64/96), own PSUM tile each ----
                    for t in range(_G):
                        nisa.nc_matmul(
                            dst=pss[t][0:nqr, 0:nf],
                            stationary=q_sb[t * D:(t + 1) * D, q0:q0 + nqr],
                            moving=k_sb[t * D:(t + 1) * D, k0:k0 + nf],
                            accumulate=(t < n_pe),
                            tile_position=(t * D, 0),
                            tile_size=(D, 128),
                        )
                    for t in range(_G):
                        # unscaled scores s = QK + bias' (scale is applied inside exp), fused / separate row max
                        if t < n_pe:
                            nisa.tensor_scalar_reduce(
                                dst=s_sb[0:nqr, t, k0:k0 + nf], data=pss[t][0:nqr, 0:nf],
                                op0=nl.multiply, operand0=1.0, reduce_op=nl.maximum,
                                reduce_res=mx[0:nqr, t, c:c + 1])
                        else:
                            nisa.tensor_tensor(dst=s_sb[0:nqr, t, k0:k0 + nf], data1=pss[t][0:nqr, 0:nf],
                                               data2=bias_f[0:nqr, qt, k0:k0 + nf], op=nl.add)
                            nisa.tensor_reduce(dst=mx[0:nqr, t, c:c + 1], op=nl.maximum,
                                               data=s_sb[0:nqr, t, k0:k0 + nf], axis=(1,))
                pTs = [nl.ndarray((_KB, nkb, _QT), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(_G)]
                rss = [nl.ndarray((_QT, 1), dtype=nl.float32, buffer=nl.sbuf) for _ in range(_G)]
                for t in range(_G):
                    nmx = nl.ndarray((_QT, 1), dtype=nl.float32, buffer=nl.sbuf)
                    if nmm > 1:
                        nisa.tensor_reduce(dst=nmx[0:nqr, 0:1], op=nl.maximum, data=mx[0:nqr, t, 0:nmm], axis=(1,))
                        nisa.tensor_scalar(dst=nmx[0:nqr, 0:1], data=nmx[0:nqr, 0:1], op0=nl.multiply, operand0=-scale)
                    else:
                        nisa.tensor_scalar(dst=nmx[0:nqr, 0:1], data=mx[0:nqr, t, 0:1], op0=nl.multiply, operand0=-scale)
                    # ---- exp with fused row sum ----
                    p_sb = nl.ndarray((_QT, J), dtype=nl.bfloat16, buffer=nl.sbuf)
                    ssum = nl.ndarray((_QT, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(
                        dst=p_sb[0:nqr, 0:J],
                        op=nl.exp,
                        data=s_sb[0:nqr, t, 0:J],
                        bias=nmx[0:nqr, 0:1],
                        scale=scale,
                        reduce_op=nl.add,
                        reduce_res=ssum[0:nqr, 0:1],
                        reduce_cmd=nisa.reduce_cmd.reset_reduce,
                    )
                    rs = rss[t]
                    nisa.reciprocal(dst=rs[0:nqr, 0:1], data=ssum[0:nqr, 0:1])
                    # ---- P^T (keys on partitions) ----
                    pT = pTs[t]
                    # pt: pe (PE transposes) | dma (DMA transpose, sw DGE) | dman / dmah (DMA transpose, static / hw
                    # descriptors) | mix (PE for even key blocks, DMA (static) for odd)
                    if pt == "mix":
                        tp = nl.ndarray((_KB, nkb, _QT), dtype=nl.bfloat16, buffer=nl.psum)
                        for kb in range(nkb):
                            nk = min(_KB, J - kb * _KB)
                            if kb % 2 == 0:
                                nisa.nc_transpose(dst=tp[0:nk, kb, 0:nqr], data=p_sb[0:nqr, kb * _KB:kb * _KB + nk])
                                nisa.tensor_copy(dst=pT[0:nk, kb, 0:nqr], src=tp[0:nk, kb, 0:nqr], **_ptc_eng(t))
                            else:
                                nisa.dma_transpose(dst=pT[0:nk, kb, 0:nqr], src=p_sb[0:nqr, kb * _KB:kb * _KB + nk],
                                                   dge_mode=nisa.dge_mode.none)
                    elif pt == "pe":
                        tp = nl.ndarray((_KB, nkb, _QT), dtype=nl.bfloat16, buffer=nl.psum)
                        for kb in range(nkb):
                            nk = min(_KB, J - kb * _KB)
                            nisa.nc_transpose(dst=tp[0:nk, kb, 0:nqr], data=p_sb[0:nqr, kb * _KB:kb * _KB + nk])
                        nfull = J // _KB
                        if nfull > 0:
                            nisa.tensor_copy(dst=pT[0:_KB, 0:nfull, 0:nqr], src=tp[0:_KB, 0:nfull, 0:nqr], **_ptc_eng(t))
                        if nkb > nfull:
                            nk = J - nfull * _KB
                            nisa.tensor_copy(dst=pT[0:nk, nfull, 0:nqr], src=tp[0:nk, nfull, 0:nqr], **_ptc_eng(t))
                    else:
                        for kb in range(nkb):
                            nk = min(_KB, J - kb * _KB)
                            _tk = {"dman": {"dge_mode": nisa.dge_mode.none},
                                   "dmah": {"dge_mode": nisa.dge_mode.hwdge}}.get(pt, {})
                            nisa.dma_transpose(dst=pT[0:nk, kb, 0:nqr], src=p_sb[0:nqr, kb * _KB:kb * _KB + nk], **_tk)
                if pv == "col":
                    # ---- PV, 4 rows column-packed: O^T[t] = V[t]^T P[t]^T, V[t] stationary at columns 32t ----
                    ots = [nl.ndarray((D, _QT), dtype=nl.float32, buffer=nl.psum) for _ in range(_G)]
                    for kb in range(nkb):
                        nk = min(_KB, J - kb * _KB)
                        for t in range(_G):
                            nisa.nc_matmul(
                                dst=ots[t][0:D, 0:nqr],
                                stationary=v_sb[0:nk, t, kb, 0:D],
                                moving=pTs[t][0:nk, kb, 0:nqr],
                                accumulate=(kb > 0),
                                tile_position=(0, t * D),
                                tile_size=(128, D),
                            )
                    for t in range(_G):
                        ot_sb = nl.ndarray((D, _QT), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=ot_sb[0:D, 0:nqr], src=ots[t][0:D, 0:nqr],
                                         engine=nisa.scalar_engine if (t % 2) else nisa.vector_engine)
                        o_ps = nl.ndarray((_QT, D), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=o_ps[0:nqr, 0:D], data=ot_sb[0:D, 0:nqr])
                        nisa.tensor_scalar(dst=o_sb[0:nqr, t, 0:D], data=o_ps[0:nqr, 0:D], op0=nl.multiply,
                                           operand0=rss[t][0:nqr, 0:1])
                else:
                    for t in range(_G):
                        pT = pTs[t]
                        rs = rss[t]
                        # ---- PV ----
                        po = nl.ndarray((_QT, D), dtype=nl.float32, buffer=nl.psum)
                        for kb in range(nkb):
                            nk = min(_KB, J - kb * _KB)
                            nisa.nc_matmul(
                                dst=po[0:nqr, 0:D],
                                stationary=pT[0:nk, kb, 0:nqr],
                                moving=v_sb[0:nk, t, kb, 0:D],
                                accumulate=(kb > 0),
                            )
                        nisa.tensor_scalar(dst=o_sb[0:nqr, t, 0:D], data=po[0:nqr, 0:D], op0=nl.multiply,
                                           operand0=rs[0:nqr, 0:1])
                for t in range(_G):
                    nisa.dma_copy(dst=out[b0 + t, q0:q0 + nqr, 0:D], src=o_sb[0:nqr, t, 0:D], **dkw)
    return out


@nki.jit
def tri_attn_packed_v2(qT, kT, v, bias, scale=1.0, dge="none"):
    """K-62 v2: as tri_attn_packed (pe bias, P^T by static-descriptor DMA transpose) but PV runs with V stationary
    ([128 keys x 32], column-tiled tile_size=(128, 32), tile_position=(0, 32t)), so the 4 packed rows' PV matmuls run
    concurrently and write O^T into partitions 32t..32t+31 of ONE PSUM tile (one evict for 4 rows).
    Returns (oT, sums): oT [B, D, J] bf16 = UNNORMALIZED (P V)^T, sums [B, J, 1] fp32 = softmax row sums; the caller
    computes o = (oT / sums^T)^T. P = exp(scale * s - max) as in tri_attn_packed."""
    B, D, J = qT.shape
    H = bias.shape[0]
    assert D * _G == 128, "K-62 kernel needs D = 32"
    assert B % H == 0
    IC = B // H
    assert IC % _G == 0
    oT = nl.ndarray((B, D, J), dtype=qT.dtype, buffer=nl.shared_hbm)
    sums = nl.ndarray((B, J, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    dkw = {"dge_mode": nisa.dge_mode.none} if dge == "none" else {}
    if nl.program_ndim() != 0:
        nprg = nl.num_programs(axes=0)
        pid = nl.program_id(axis=0)
    else:
        nprg = 1
        pid = 0
    assert H % nprg == 0
    hpp = H // nprg
    nq = (J + _QT - 1) // _QT
    nkb = (J + _KB - 1) // _KB
    nmm = (J + _MM - 1) // _MM
    ngrp = IC // _G

    for hh in range(hpp):
        h = pid * hpp + hh
        bias_bf = nl.ndarray((_QT, nq, J), dtype=nl.bfloat16, buffer=nl.sbuf)
        bias_f = nl.ndarray((_QT, nq, J), dtype=nl.float32, buffer=nl.sbuf)
        for qt in range(nq):
            nqr = min(_QT, J - qt * _QT)
            nisa.dma_copy(dst=bias_f[0:nqr, qt, 0:J], src=bias[h, qt * _QT:qt * _QT + nqr, 0:J])
            nisa.tensor_copy(dst=bias_bf[0:nqr, qt, 0:J], src=bias_f[0:nqr, qt, 0:J])
        ident = nl.shared_identity_matrix(128, dtype=nl.bfloat16)

        for g in range(ngrp):
            b0 = h * IC + g * _G
            q_sb = nl.ndarray((128, J), dtype=nl.bfloat16, buffer=nl.sbuf)
            k_sb = nl.ndarray((128, J), dtype=nl.bfloat16, buffer=nl.sbuf)
            v_sb = nl.ndarray((_KB, _G, nkb, D), dtype=nl.bfloat16, buffer=nl.sbuf)
            for t in range(_G):
                nisa.dma_copy(dst=q_sb[t * D:(t + 1) * D, 0:J], src=qT[b0 + t, 0:D, 0:J], **dkw)
                nisa.dma_copy(dst=k_sb[t * D:(t + 1) * D, 0:J], src=kT[b0 + t, 0:D, 0:J], **dkw)
                for kb in range(nkb):
                    nk = min(_KB, J - kb * _KB)
                    nisa.dma_copy(dst=v_sb[0:nk, t, kb, 0:D], src=v[b0 + t, kb * _KB:kb * _KB + nk, 0:D], **dkw)

            for qt in range(nq):
                q0 = qt * _QT
                nqr = min(_QT, J - q0)
                s_sb = nl.ndarray((_QT, _G, J), dtype=nl.float32, buffer=nl.sbuf)
                mx = nl.ndarray((_QT, _G, nmm), dtype=nl.float32, buffer=nl.sbuf)
                for c in range(nmm):
                    k0 = c * _MM
                    nf = min(_MM, J - k0)
                    pss = []
                    for t in range(_G):
                        ps = nl.ndarray((_QT, _MM), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=ps[0:nqr, 0:nf], stationary=ident[0:nqr, 0:nqr],
                                       moving=bias_bf[0:nqr, qt, k0:k0 + nf], accumulate=False)
                        pss.append(ps)
                    for t in range(_G):
                        nisa.nc_matmul(
                            dst=pss[t][0:nqr, 0:nf],
                            stationary=q_sb[t * D:(t + 1) * D, q0:q0 + nqr],
                            moving=k_sb[t * D:(t + 1) * D, k0:k0 + nf],
                            accumulate=True,
                            tile_position=(t * D, 0),
                            tile_size=(D, 128),
                        )
                    for t in range(_G):
                        nisa.tensor_scalar_reduce(
                            dst=s_sb[0:nqr, t, k0:k0 + nf], data=pss[t][0:nqr, 0:nf],
                            op0=nl.multiply, operand0=1.0, reduce_op=nl.maximum,
                            reduce_res=mx[0:nqr, t, c:c + 1])
                pTs = [nl.ndarray((_KB, nkb, _QT), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(_G)]
                for t in range(_G):
                    nmx = nl.ndarray((_QT, 1), dtype=nl.float32, buffer=nl.sbuf)
                    if nmm > 1:
                        nisa.tensor_reduce(dst=nmx[0:nqr, 0:1], op=nl.maximum, data=mx[0:nqr, t, 0:nmm], axis=(1,))
                        nisa.tensor_scalar(dst=nmx[0:nqr, 0:1], data=nmx[0:nqr, 0:1], op0=nl.multiply, operand0=-scale)
                    else:
                        nisa.tensor_scalar(dst=nmx[0:nqr, 0:1], data=mx[0:nqr, t, 0:1], op0=nl.multiply, operand0=-scale)
                    p_sb = nl.ndarray((_QT, J), dtype=nl.bfloat16, buffer=nl.sbuf)
                    ssum = nl.ndarray((_QT, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=p_sb[0:nqr, 0:J], op=nl.exp, data=s_sb[0:nqr, t, 0:J], bias=nmx[0:nqr, 0:1],
                                    scale=scale, reduce_op=nl.add, reduce_res=ssum[0:nqr, 0:1],
                                    reduce_cmd=nisa.reduce_cmd.reset_reduce)
                    nisa.dma_copy(dst=sums[b0 + t, q0:q0 + nqr, 0:1], src=ssum[0:nqr, 0:1], **dkw)
                    for kb in range(nkb):
                        nk = min(_KB, J - kb * _KB)
                        nisa.dma_transpose(dst=pTs[t][0:nk, kb, 0:nqr], src=p_sb[0:nqr, kb * _KB:kb * _KB + nk],
                                           dge_mode=nisa.dge_mode.none)
                # ---- PV: V stationary (128 keys x 32), 4 rows column-tiled -> O^T rows 32t..32t+31 of one PSUM tile
                ot_ps = nl.ndarray((128, _QT), dtype=nl.float32, buffer=nl.psum)
                for kb in range(nkb):
                    nk = min(_KB, J - kb * _KB)
                    for t in range(_G):
                        nisa.nc_matmul(
                            dst=ot_ps[t * D:(t + 1) * D, 0:nqr],
                            stationary=v_sb[0:nk, t, kb, 0:D],
                            moving=pTs[t][0:nk, kb, 0:nqr],
                            accumulate=(kb > 0),
                            tile_position=(0, t * D),
                            tile_size=(128, D),
                        )
                ot_sb = nl.ndarray((128, _QT), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=ot_sb[0:128, 0:nqr], src=ot_ps[0:128, 0:nqr], engine=nisa.scalar_engine)
                for t in range(_G):
                    nisa.dma_copy(dst=oT[b0 + t, 0:D, q0:q0 + nqr], src=ot_sb[t * D:(t + 1) * D, 0:nqr], **dkw)
    return oT, sums


@nki.jit
def tri_attn_shift(qT, kT, v, bias, shift, scale=1.0, dge="none"):
    """K-62 v3: tri_attn_packed without the row max and without the identity-matmul bias init.

    Softmax is shift-invariant, so any per-row shift c >= max_k s works exactly as long as exp(s - c) does not
    underflow. The caller passes shift[b, q] = max_k bias'[h, q, k] + |q[b, q]| * max_k |k[b, k]|, an upper bound of
    s'[b, q, :] = q.k + bias' (Cauchy-Schwarz). So the 4 row-tiled QK^T matmuls write PSUM directly (accumulate=False),
    the fp32 bias is added on the Vector Engine during the PSUM evict (one pass, no max reduce), and exp runs with the
    per-row bias -scale * shift. Inputs as tri_attn_packed plus shift [B, J] fp32 (bias' units)."""
    B, D, J = qT.shape
    H = bias.shape[0]
    assert D * _G == 128, "K-62 kernel needs D = 32"
    assert B % H == 0
    IC = B // H
    assert IC % _G == 0
    out = nl.ndarray((B, J, D), dtype=qT.dtype, buffer=nl.shared_hbm)
    dkw = {"dge_mode": nisa.dge_mode.none} if dge == "none" else {}
    if nl.program_ndim() != 0:
        nprg = nl.num_programs(axes=0)
        pid = nl.program_id(axis=0)
    else:
        nprg = 1
        pid = 0
    assert H % nprg == 0
    hpp = H // nprg
    nq = (J + _QT - 1) // _QT
    nkb = (J + _KB - 1) // _KB
    nmm = (J + _MM - 1) // _MM
    ngrp = IC // _G

    for hh in range(hpp):
        h = pid * hpp + hh
        bias_f = nl.ndarray((_QT, nq, J), dtype=nl.float32, buffer=nl.sbuf)
        for qt in range(nq):
            nqr = min(_QT, J - qt * _QT)
            nisa.dma_copy(dst=bias_f[0:nqr, qt, 0:J], src=bias[h, qt * _QT:qt * _QT + nqr, 0:J])

        for g in range(ngrp):
            b0 = h * IC + g * _G
            q_sb = nl.ndarray((128, J), dtype=nl.bfloat16, buffer=nl.sbuf)
            k_sb = nl.ndarray((128, J), dtype=nl.bfloat16, buffer=nl.sbuf)
            v_sb = nl.ndarray((_KB, _G, nkb, D), dtype=nl.bfloat16, buffer=nl.sbuf)
            for t in range(_G):
                nisa.dma_copy(dst=q_sb[t * D:(t + 1) * D, 0:J], src=qT[b0 + t, 0:D, 0:J], **dkw)
                nisa.dma_copy(dst=k_sb[t * D:(t + 1) * D, 0:J], src=kT[b0 + t, 0:D, 0:J], **dkw)
                for kb in range(nkb):
                    nk = min(_KB, J - kb * _KB)
                    nisa.dma_copy(dst=v_sb[0:nk, t, kb, 0:D], src=v[b0 + t, kb * _KB:kb * _KB + nk, 0:D], **dkw)

            for qt in range(nq):
                q0 = qt * _QT
                nqr = min(_QT, J - q0)
                o_sb = nl.ndarray((_QT, _G, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                s_sb = nl.ndarray((_QT, _G, J), dtype=nl.float32, buffer=nl.sbuf)
                sh = nl.ndarray((_QT, _G), dtype=nl.float32, buffer=nl.sbuf)
                for t in range(_G):
                    nisa.dma_copy(dst=sh[0:nqr, t:t + 1], src=shift[b0 + t, q0:q0 + nqr], **dkw)
                nsh = nl.ndarray((_QT, _G), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=nsh[0:nqr, 0:_G], data=sh[0:nqr, 0:_G], op0=nl.multiply, operand0=-scale)
                for c in range(nmm):
                    k0 = c * _MM
                    nf = min(_MM, J - k0)
                    pss = [nl.ndarray((_QT, _MM), dtype=nl.float32, buffer=nl.psum) for _ in range(_G)]
                    for t in range(_G):
                        nisa.nc_matmul(
                            dst=pss[t][0:nqr, 0:nf],
                            stationary=q_sb[t * D:(t + 1) * D, q0:q0 + nqr],
                            moving=k_sb[t * D:(t + 1) * D, k0:k0 + nf],
                            tile_position=(t * D, 0),
                            tile_size=(D, 128),
                        )
                    for t in range(_G):
                        nisa.tensor_tensor(dst=s_sb[0:nqr, t, k0:k0 + nf], data1=pss[t][0:nqr, 0:nf],
                                           data2=bias_f[0:nqr, qt, k0:k0 + nf], op=nl.add)
                pTs = [nl.ndarray((_KB, nkb, _QT), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(_G)]
                rss = [nl.ndarray((_QT, 1), dtype=nl.float32, buffer=nl.sbuf) for _ in range(_G)]
                for t in range(_G):
                    p_sb = nl.ndarray((_QT, J), dtype=nl.bfloat16, buffer=nl.sbuf)
                    ssum = nl.ndarray((_QT, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=p_sb[0:nqr, 0:J], op=nl.exp, data=s_sb[0:nqr, t, 0:J], bias=nsh[0:nqr, t:t + 1],
                                    scale=scale, reduce_op=nl.add, reduce_res=ssum[0:nqr, 0:1],
                                    reduce_cmd=nisa.reduce_cmd.reset_reduce)
                    nisa.reciprocal(dst=rss[t][0:nqr, 0:1], data=ssum[0:nqr, 0:1])
                    for kb in range(nkb):
                        nk = min(_KB, J - kb * _KB)
                        nisa.dma_transpose(dst=pTs[t][0:nk, kb, 0:nqr], src=p_sb[0:nqr, kb * _KB:kb * _KB + nk],
                                           dge_mode=nisa.dge_mode.none)
                for t in range(_G):
                    po = nl.ndarray((_QT, D), dtype=nl.float32, buffer=nl.psum)
                    for kb in range(nkb):
                        nk = min(_KB, J - kb * _KB)
                        nisa.nc_matmul(dst=po[0:nqr, 0:D], stationary=pTs[t][0:nk, kb, 0:nqr],
                                       moving=v_sb[0:nk, t, kb, 0:D], accumulate=(kb > 0))
                    nisa.tensor_scalar(dst=o_sb[0:nqr, t, 0:D], data=po[0:nqr, 0:D], op0=nl.multiply,
                                       operand0=rss[t][0:nqr, 0:1])
                for t in range(_G):
                    nisa.dma_copy(dst=out[b0 + t, q0:q0 + nqr, 0:D], src=o_sb[0:nqr, t, 0:D], **dkw)
    return out


def shift_bound(qT, kT, bias_scaled, H, scale=1.0, margin=60.0):
    """torch helper: per-row softmax shift in bias' units (fp32, [B, J]).

    ub[b, q] = max_k bias'[h(b), q, k] + |q[b, :, q]| * max_k |k[b, :, k]| bounds every score s'[b, q, :] from above
    (Cauchy-Schwarz). The shift is ub - margin / scale: the largest exp argument is then <= margin (exp(60) = 1e26;
    x 1,408 keys stays far below fp32 max), and the row is exact unless ub exceeds the true max by more than
    margin + ~87 in exp units (fp32 underflow of the largest term). shift_gap() measures that gap."""
    B, D, J = qT.shape
    mb = bias_scaled.amax(-1)                                            # [H, J]
    qn = qT.float().pow(2).sum(1).sqrt()                                 # [B, J]
    kn = kT.float().pow(2).sum(1).sqrt().amax(-1, keepdim=True)          # [B, 1]
    return (mb.repeat_interleave(B // H, 0) + qn * kn - margin / scale).contiguous()


def shift_gap(qT, kT, bias_scaled, H, scale):
    """Diagnostic: max over rows of scale * (upper bound - true row max), the quantity that must stay below ~147."""
    import torch
    B, D, J = qT.shape
    s = torch.einsum("bdq,bdk->bqk", qT.float(), kT.float()) + bias_scaled.repeat_interleave(B // H, 0)
    ub = shift_bound(qT, kT, bias_scaled, H, scale, margin=0.0)
    real = bias_scaled.amax(-1).repeat_interleave(B // H, 0) > -1e8                    # rows with at least one real key
    gap = scale * (ub - s.amax(-1))
    return float(gap[real].max()) if bool(real.any()) else 0.0
