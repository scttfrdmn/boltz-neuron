"""K-24 v3: triangle-attention core with keys on partitions and the torch glue folded in. NKI 0.8, NeuronCore-v3.

Tutorial #79 (design 12-15, K-62 review 12-16, steps 1-2 12-16). The numerics are k24v3_ref.v3(shift="row",
g_pre=True, bound_on=True, bound_via="pe", denom="ones", gate="fused"); tests/test_k24v3_kernel.py checks the
emulator of that form against this file's structure (CPU) and tests/test_k24v3_sim.py runs it in nki.simulate.

Inputs (HBM), for one call of I pair rows i (the node's frame; transposed=True is the ending node):
  qkvg [I, J, 4 H D] bf16 (transposed: [J, I, 4 H D])  one fused projection x @ W^T of the LayerNormed pair rows,
       columns (head pair p, part in q / k / v / g, head h of the pair, d): the 256 columns of pair p are
       [q_h0 q_h1 k_h0 k_h1 v_h0 v_h1 g_h0 g_h1] (32 each), so one core reads one contiguous 512-byte run per (i, j).
       g is linear_g's output; the kernel applies the sigmoid. fused_weight() builds W from the module's weights.
  tri  [J, J, H] bf16  linear(x, w_tri) of the same pair representation: tri[q, k, h] (transposed: tri[k, q, h],
       i.e. the projection of the untransposed x, so the ending node never transposes x or tri in torch)
  tok  [1, J] fp32 0/1  key (token) mask, folded into the bias as (tok - 1) * 1e9
  rows [1, I] fp32 0/1  real rows; a padded row gives the uniform mean of v over all J keys
Output: out [I, J, H D] bf16 (transposed: [J, I, H D]) = o * sigmoid(g), the layout linear_o consumes.

Per head pair (LNC=2: one pair per core) and pair row i, the two heads are two PE slots at partitions 0 and 64:
  Q'^T, K'^T [128, J] bf16   PE transposes (bf16, 128 partitions) of the natural [j, 128] blocks of qkvg. Slot h holds
       Q^T / K^T at partitions 64h .. 64h + 31 and the 33rd contraction row at 64h + 32: K' row = 1,
       Q' row = bf16(-c[q]), c = (max_{real k} bias[h, q, k] + offset) / scale + |q| max_{real k} |k|
  S^T[k, q] = [K | 1] . [Q | -c]          PE, 2 slots in 64-row tiles (tile_position (64h, 0)), fp32 PSUM, one bank
                                          per 512 q columns
  T = S^T + B^T[h][k, q]                  DVE, the resident fp32 bias B^T = (tri + (tok - 1) 1e9) / scale (unshifted)
  P^T = bf16(exp(rs_i * T))               ACT, rs_i = scale * rows[i] (0 for a padded row: P = 1, so o = mean_k v)
  [O | l][q] = sum_kt P^T^T [V | 1]       PE, P^T stationary (<= 128 q), V' = [V | 1] moving (33 columns), fp32
                                          PSUM accumulate over the key tiles, one bank per 128-query group
  out = bf16((O * 1 / max(l, 2^-115)) * sigmoid(g))   DVE (max + reciprocal on [q, 1], one scalar_tensor_tensor)
The shift c bounds every score of query q from above (Cauchy-Schwarz, tutorial #79 step 1), so no row max is taken and
exp never overflows; it is a per-query constant, so the softmax is unchanged. Norms: |q|^2, |k|^2 per (j, head) on
GpSimd / DVE in the natural layout, the masked max over keys by a GpSimd partition reduce and a 1-row PE broadcast,
sqrt on GpSimd; c is written into the natural block before the transposes carry it to partitions 32 / 96.

Rules relied on (nki 0.8 docs; nki_strict R1-R5): every matmul / transpose writes PSUM at offset 0 of its own 2 KiB
bank (explicit addresses), with explicit accumulate; transposes are bf16 with 32 / 64 / 128 input partitions; PSUM
tiles are allocated per use, so a stale bank is never read (the simulator NaN-fills each allocation).
"""
import nki
import nki.isa as nisa
import nki.language as nl

PMAX = 128
QC = 512                 # fp32 columns per PSUM bank (matmul moving size limit on NC-v3)
BANK = 2048              # bytes per partition per PSUM bank
NBANKS = 8
SLOT = 64                # partition stride of the two head slots (64-row PE tiles)
DA = 33                  # D + 1 contraction rows per slot
L_FLOOR = 2.0 ** -115    # denominator guard (as k24v2_kernel / k24v3_ref)
INF = 1e9                # key-mask magnitude (as Boltz)
SQRT_MIN = 2.0 ** -116   # floor of |q|^2 max|k|^2 before the sqrt (its accurate input range starts there; 0 is outside)
NBLK = 8                 # 64-column blocks per natural row: q_h0 q_h1 k_h0 k_h1 v_h0 v_h1 g_h0 g_h1
PART = {"q": 0, "k": 2, "v": 4, "g": 6}


def _rup(n):
    """Partition count of a transpose input covering n rows (32 / 64 / 128)."""
    return 32 if n <= 32 else (64 if n <= 64 else PMAX)


def plan(I, J, H=4, D=32, nprog=2, unit="row", s_bufs=1, pv_bufs=2, tp_bufs=1):
    """Static tiling and PSUM bank map of one call. Pure Python (CPU tests and scripts use it too)."""
    assert D == 32 and H % 2 == 0 and (H // 2) % nprog == 0, (D, H, nprog)
    assert J % 32 == 0 and 32 <= J <= 1024, J
    assert unit in ("row", "chunk"), unit
    ktiles = [(k0, min(PMAX, J - k0)) for k0 in range(0, J, PMAX)]
    W = J if unit == "row" else QC
    units = [(q0, min(W, J - q0)) for q0 in range(0, J, W)]
    nbw = (W + QC - 1) // QC                     # PSUM banks per score tile
    for _, qn in units:
        nb = (qn + QC - 1) // QC
        assert qn % nb == 0 and (qn // nb) % 16 == 0, (J, qn)
    banks, b = {}, 0
    banks["S"] = [[b + (sb * 2 + h) * nbw for h in range(2)] for sb in range(s_bufs)]
    b += 2 * s_bufs * nbw
    banks["PV"] = b
    b += pv_bufs
    banks["TP"] = list(range(b, b + tp_bufs))
    b += tp_bufs
    banks["MISC"] = banks["TP"][-1]            # 1-row broadcasts share the last transpose bank (tiny, rare)
    assert b <= NBANKS, (b, banks)
    pairs = H // 2
    return {"ktiles": ktiles, "units": units, "qblocks": [(q0, min(PMAX, J - q0)) for q0 in range(0, J, PMAX)],
            "nbw": nbw, "banks": banks, "psum_banks": b, "pairs_per_prog": pairs // nprog, "rows": I}


def sbuf_bytes(J, I, unit="row", t_bufs=2, x_bufs=3):
    """Per-partition SBUF bytes of the kernel's allocations (the budget the design caps at ~129 of 184 KiB)."""
    nkt = (J + PMAX - 1) // PMAX
    W = J if unit == "row" else QC
    parts = {"bias B^T (2 heads fp32)": 2 * nkt * J * 4, "P^T (2 units x 2 slots bf16)": 2 * 2 * nkt * W * 2,
             "natural blocks X": x_bufs * nkt * NBLK * 64 * 2, "Q'^T / K'^T (2 rows)": 2 * 2 * J * 2,
             "T (fp32)": t_bufs * W * 4, "out rows": 2 * nkt * 64 * 2, "norm temps": nkt * 4 * 32 * 4 + nkt * 64,
             "row scales": I * 4, "prologue (tri block, key-mask row, max temp)": J * 4 * 2 + J * 4 * 2,
             "small": 2048}
    return parts, sum(parts.values())


def fused_weight(w_q, w_k, w_v, w_g, H=4):
    """[4 H D, C] weight of the fused projection in the kernel's column order (pair, part, head, d)."""
    import torch
    HD, C = w_q.shape
    D = HD // H
    blocks = []
    for p in range(H // 2):
        for w in (w_q, w_k, w_v, w_g):
            blocks.append(w.view(H, D, C)[2 * p:2 * p + 2].reshape(2 * D, C))
    return torch.cat(blocks, 0)


def unfuse(qkvg, H=4):
    """Inverse of the fused column order: qkvg [..., 4 H D] -> q, k, v, g [..., H D] (standard (h, d) order). Tests."""
    import torch
    *lead, F = qkvg.shape
    D = F // (4 * H)
    t = qkvg.reshape(*lead, H // 2, 4, 2, D)                  # pair, part, head-in-pair, d
    return tuple(t[..., i, :, :].reshape(*lead, H * D) for i in range(4))


def fuse(q, k, v, g, H=4):
    """q, k, v, g [..., H D] -> qkvg [..., 4 H D] in the kernel's column order. Tests."""
    import torch
    *lead, HD = q.shape
    D = HD // H
    parts = [t.reshape(*lead, H // 2, 2, D) for t in (q, k, v, g)]
    return torch.stack(parts, -3).reshape(*lead, 4 * HD)


@nki.jit
def k24v3_attention(qkvg, tri, tok, rows, scale=1.0, transposed=False, offset=0.0, unit="row", s_bufs=1, pv_bufs=2,
                    tp_bufs=1, t_bufs=2, tp_evict="dve", dge="none"):
    """softmax(scale q k^T + bias) v * sigmoid(g) per pair row and head; see the module docstring.
    unit: "row" = one score / exp instruction per (key tile, head) over all J queries (P^T double-buffered per row),
    "chunk" = per 512 queries. s_bufs / pv_bufs / tp_bufs: PSUM buffers (score tiles per head, PV groups, transposes).
    tp_evict: engine of the Q / K transpose evictions (dve | act | alt). offset: constant shift folded into c."""
    if transposed:
        J, I, F = qkvg.shape
    else:
        I, J, F = qkvg.shape
    H = tri.shape[2]
    D = F // (4 * H)
    HD = H * D
    assert tuple(tri.shape) == (J, J, H) and tuple(tok.shape) == (1, J) and tuple(rows.shape) == (1, I)
    assert tp_evict in ("dve", "act", "alt"), tp_evict
    if nl.program_ndim() != 0:
        nprog, pid = nl.num_programs(axes=0), nl.program_id(axis=0)
    else:
        nprog, pid = 1, 0
    pl = plan(I, J, H, D, nprog, unit, s_bufs, pv_bufs, tp_bufs)
    ktiles, units, qblocks, nbw, banks = pl["ktiles"], pl["units"], pl["qblocks"], pl["nbw"], pl["banks"]
    nkt = len(ktiles)
    nqb = len(qblocks)
    W = units[0][1]
    inv = 1.0 / scale
    out = nl.ndarray((J, I, HD) if transposed else (I, J, HD), dtype=qkvg.dtype, buffer=nl.shared_hbm)
    dkw = {"dge_mode": nisa.dge_mode.none} if dge == "none" else {}

    def psum(shape, dtype, bank):
        return nl.ndarray(shape, dtype=dtype, buffer=nl.psum, address=(0, bank * BANK))

    ctr = {"tp": 0, "ev": 0, "pv": 0, "t": 0, "s": 0}

    def tp_tile():
        t = psum((PMAX, 2 * QC), nl.bfloat16, banks["TP"][ctr["tp"] % len(banks["TP"])])
        ctr["tp"] += 1
        return t

    def evict(dst, src):
        e = tp_evict
        if e == "alt":
            e = "dve" if ctr["ev"] % 2 == 0 else "act"
        ctr["ev"] += 1
        if e == "act":
            nisa.activation(dst=dst, op=nl.copy, data=src)
        else:
            nisa.tensor_copy(dst=dst, src=src)

    # ---------------------------------------------------------------- SBUF (all allocated once: fixed budget)
    bt = [nl.ndarray((PMAX, nkt, J), dtype=nl.float32, buffer=nl.sbuf) for _ in range(2)]
    xs = [nl.ndarray((PMAX, nkt, NBLK, 64), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(3)]
    qp = [nl.ndarray((PMAX, J), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(2)]
    kp = [nl.ndarray((PMAX, J), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(2)]
    pt = [[nl.ndarray((PMAX, nkt, W), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(2)] for _ in range(2)]
    tt = [nl.ndarray((PMAX, W), dtype=nl.float32, buffer=nl.sbuf) for _ in range(t_bufs)]
    ob = [nl.ndarray((PMAX, nqb, 2, D), dtype=qkvg.dtype, buffer=nl.sbuf) for _ in range(2)]
    rr = nl.ndarray((PMAX, pv_bufs), dtype=nl.float32, buffer=nl.sbuf)
    sq = nl.ndarray((PMAX, nkt, 4, D), dtype=nl.float32, buffer=nl.sbuf)
    n2 = nl.ndarray((PMAX, nkt, 4), dtype=nl.float32, buffer=nl.sbuf)
    nk = nl.ndarray((PMAX, nkt, 2), dtype=nl.float32, buffer=nl.sbuf)
    vq = nl.ndarray((PMAX, nkt, 2), dtype=nl.float32, buffer=nl.sbuf)
    cq = nl.ndarray((PMAX, nkt, 2), dtype=nl.float32, buffer=nl.sbuf)
    mkp = nl.ndarray((PMAX, 2), dtype=nl.float32, buffer=nl.sbuf)
    mk1 = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
    ones1 = nl.ndarray((1, PMAX), dtype=nl.float32, buffer=nl.sbuf)
    tok1 = nl.ndarray((1, J), dtype=nl.float32, buffer=nl.sbuf)
    rows1 = nl.ndarray((1, I), dtype=nl.float32, buffer=nl.sbuf)
    kmr = nl.ndarray((PMAX, J), dtype=nl.float32, buffer=nl.sbuf)       # key mask (tok - 1) 1e9 on every partition
    rs = nl.ndarray((PMAX, I), dtype=nl.float32, buffer=nl.sbuf)        # scale * rows[i] on every partition
    tokc = nl.ndarray((PMAX, nkt), dtype=nl.float32, buffer=nl.sbuf)    # tok[kt * 128 + p]
    kmc = nl.ndarray((PMAX, nkt), dtype=nl.float32, buffer=nl.sbuf)     # key mask per key on its partition
    tok2 = nl.ndarray((PMAX, nkt, 2), dtype=nl.float32, buffer=nl.sbuf)
    mbn = nl.ndarray((PMAX, nkt, 2), dtype=nl.float32, buffer=nl.sbuf)  # max_{real k} bias[h, q] (q natural)
    mbp = nl.ndarray((PMAX, nkt, 2), dtype=nl.float32, buffer=nl.sbuf)  # (mbn + offset) / scale
    tr = nl.ndarray((PMAX, J, H), dtype=nl.bfloat16, buffer=nl.sbuf)    # one natural block of tri
    tmp = nl.ndarray((PMAX, J), dtype=nl.float32, buffer=nl.sbuf)
    part = nl.ndarray((PMAX, 1), dtype=nl.float32, buffer=nl.sbuf)

    # ---------------------------------------------------------------- constants (once per call)
    nisa.memset(dst=ones1, value=1.0)
    nisa.memset(dst=tr, value=0.0)
    nisa.memset(dst=tokc, value=0.0)
    nisa.memset(dst=mbn, value=0.0)
    for x in xs:        # pads (finite for the transposes), the ones of [K | 1] and [V | 1]; DMAs write cols 0:32 only
        nisa.memset(dst=x, value=0.0)
        nisa.memset(dst=x[:, :, 2:6, D:D + 1], value=1.0)
    nisa.dma_copy(dst=tok1[0:1, 0:J], src=tok[0:1, 0:J], **dkw)
    nisa.dma_copy(dst=rows1[0:1, 0:I], src=rows[0:1, 0:I], **dkw)
    for kt, (k0, kn) in enumerate(ktiles):
        nisa.dma_copy(dst=tokc[0:kn, kt:kt + 1], src=tok[0:1, k0:k0 + kn], **dkw)
    for (src, n, dst, a, b) in ((tok1, J, kmr, -1.0, INF), (rows1, I, rs, 0.0, scale)):
        for c0 in range(0, n, QC):
            cn = min(QC, n - c0)
            bc = psum((PMAX, QC), nl.float32, banks["MISC"])
            nisa.nc_matmul(dst=bc[0:PMAX, 0:cn], stationary=ones1[0:1, 0:PMAX], moving=src[0:1, c0:c0 + cn],
                           accumulate=False)
            nisa.tensor_scalar(dst=dst[0:PMAX, c0:c0 + cn], data=bc[0:PMAX, 0:cn], op0=nl.add, operand0=a,
                               op1=nl.multiply, operand1=b)
    nisa.tensor_scalar(dst=kmc, data=tokc, op0=nl.add, operand0=-1.0, op1=nl.multiply, operand1=INF)
    for h in range(2):
        nisa.tensor_copy(dst=tok2[:, :, h], src=tokc)

    for hh in range(pl["pairs_per_prog"]):
        hp = pid * pl["pairs_per_prog"] + hh
        heads = (2 * hp, 2 * hp + 1)
        cb = hp * 8 * D                          # column base of this pair in qkvg
        ocb = hp * 2 * D                         # column base in out

        # ------------------------------------------------------------ resident bias B^T and the max bias per query
        if not transposed:
            for qt, (q0, qn) in enumerate(ktiles):
                tq = _rup(qn)
                nisa.dma_copy(dst=tr[0:qn, 0:J, 0:H], src=tri[q0:q0 + qn, 0:J, 0:H], **dkw)
                for hl, h in enumerate(heads):
                    nisa.tensor_tensor(dst=tmp[0:qn, 0:J], data1=tr[0:qn, 0:J, h], data2=kmr[0:qn, 0:J], op=nl.add)
                    nisa.tensor_reduce(dst=mbn[0:qn, qt, hl:hl + 1], op=nl.maximum, data=tmp[0:qn, 0:J], axis=(1,))
                    for kt, (k0, kn) in enumerate(ktiles):
                        tp = tp_tile()
                        nisa.nc_transpose(dst=tp[0:kn, 0:tq], data=tr[0:tq, k0:k0 + kn, h])
                        nisa.tensor_scalar(dst=bt[hl][0:kn, kt, q0:q0 + qn], data=tp[0:kn, 0:qn], op0=nl.add,
                                           operand0=kmc[0:kn, kt:kt + 1], op1=nl.multiply, operand1=inv)
        else:
            for kt, (k0, kn) in enumerate(ktiles):
                tk = _rup(kn)
                nisa.dma_copy(dst=tr[0:kn, 0:J, 0:H], src=tri[k0:k0 + kn, 0:J, 0:H], **dkw)
                for hl, h in enumerate(heads):
                    nisa.tensor_scalar(dst=bt[hl][0:kn, kt, 0:J], data=tr[0:kn, 0:J, h], op0=nl.add,
                                       operand0=kmc[0:kn, kt:kt + 1], op1=nl.multiply, operand1=inv)
                    for qt, (q0, qn) in enumerate(ktiles):
                        tp = tp_tile()
                        nisa.nc_transpose(dst=tp[0:qn, 0:tk], data=tr[0:tk, q0:q0 + qn, h])
                        nisa.tensor_tensor(dst=tmp[0:qn, 0:kn], data1=tp[0:qn, 0:kn], data2=kmr[0:qn, k0:k0 + kn],
                                           op=nl.add)
                        if kt == 0:
                            nisa.tensor_reduce(dst=mbn[0:qn, qt, hl:hl + 1], op=nl.maximum, data=tmp[0:qn, 0:kn],
                                               axis=(1,))
                        else:
                            nisa.tensor_reduce(dst=part[0:qn, 0:1], op=nl.maximum, data=tmp[0:qn, 0:kn], axis=(1,))
                            nisa.tensor_tensor(dst=mbn[0:qn, qt, hl:hl + 1], data1=mbn[0:qn, qt, hl:hl + 1],
                                               data2=part[0:qn, 0:1], op=nl.maximum)
        nisa.tensor_scalar(dst=mbp, data=mbn, op0=nl.add, operand0=offset, op1=nl.multiply, operand1=inv)

        # ------------------------------------------------------------ per-row front end
        def prep(r):
            """Natural blocks of row r, the gate, the norms and the shift c (written into the q blocks' column 32).
            Returns the row's transposes as deferred jobs."""
            x = xs[r % 3]
            for jb, (j0, jn) in enumerate(ktiles):
                src = qkvg[j0:j0 + jn, r, cb:cb + 8 * D] if transposed else qkvg[r, j0:j0 + jn, cb:cb + 8 * D]
                nisa.dma_copy(dst=x[0:jn, jb, 0:NBLK, 0:D], src=src, **dkw)
            g = x[:, :, PART["g"]:PART["g"] + 2, 0:D]
            nisa.activation(dst=g, op=nl.sigmoid, data=g, engine=nisa.gpsimd_engine)
            qk = x[:, :, 0:4, 0:D]
            nisa.tensor_tensor(dst=sq, data1=qk, data2=qk, op=nl.multiply, engine=nisa.gpsimd_engine)
            nisa.tensor_reduce(dst=n2, op=nl.add, data=sq, axis=(3,))
            nisa.tensor_tensor(dst=nk, data1=n2[:, :, 2:4], data2=tok2, op=nl.multiply, engine=nisa.gpsimd_engine)
            for h in range(2):
                nisa.tensor_reduce(dst=mkp[:, h:h + 1], op=nl.maximum, data=nk[:, :, h], axis=(1,))
            nisa.tensor_partition_reduce(dst=mk1[0:1, 0:2], op=nl.maximum, data=mkp[0:PMAX, 0:2])
            bc = psum((PMAX, QC), nl.float32, banks["MISC"])
            nisa.nc_matmul(dst=bc[0:PMAX, 0:2], stationary=ones1[0:1, 0:PMAX], moving=mk1[0:1, 0:2],
                           accumulate=False)
            for h in range(2):
                nisa.tensor_scalar(dst=vq[:, :, h], data=n2[:, :, h], op0=nl.multiply, operand0=bc[0:PMAX, h:h + 1],
                                   op1=nl.maximum, operand1=SQRT_MIN)
            nisa.activation(dst=vq, op=nl.sqrt, data=vq, engine=nisa.gpsimd_engine)
            nisa.tensor_tensor(dst=cq, data1=vq, data2=mbp, op=nl.add, engine=nisa.gpsimd_engine)
            nisa.tensor_scalar(dst=x[:, :, 0:2, D], data=cq, op0=nl.multiply, operand0=-1.0,
                               engine=nisa.gpsimd_engine)
            jobs = []
            for jb, (j0, jn) in enumerate(ktiles):
                for blk, dstl in ((PART["q"], qp), (PART["k"], kp)):
                    jobs.append((x, jb, j0, jn, blk, dstl[r % 2]))
            return jobs

        def transpose_job(job):
            x, jb, j0, jn, blk, dst = job
            tp = tp_tile()
            nisa.nc_transpose(dst=tp[0:PMAX, 0:_rup(jn)], data=x[0:_rup(jn), jb, blk:blk + 2, 0:64])
            evict(dst[0:PMAX, j0:j0 + jn], tp[0:PMAX, 0:jn])

        # ------------------------------------------------------------ PV groups and output
        done = {}

        def pv_batch(batch):
            """Up to pv_bufs (row, unit, head, q-block) groups: PV matmuls (one bank each), 1 / max(l, floor), gate."""
            ps = psum((PMAX, pv_bufs, QC), nl.float32, banks["PV"])
            for gi, (r, u, ub, h, qb) in enumerate(batch):
                x = xs[r % 3]
                q0u = units[u][0]
                qb0, qbn = qblocks[qb]
                for kt, (k0, kn) in enumerate(ktiles):
                    nisa.nc_matmul(dst=ps[0:qbn, gi, 0:DA], stationary=pt[ub][h][0:kn, kt, qb0 - q0u:qb0 - q0u + qbn],
                                   moving=x[0:kn, kt, PART["v"] + h, 0:DA], accumulate=(kt > 0))
            n = len(batch)
            qn_all = min(qblocks[b[4]][1] for b in batch)
            if all(qblocks[b[4]][1] == qn_all for b in batch):
                nisa.tensor_scalar(dst=rr[0:qn_all, 0:n], data=ps[0:qn_all, 0:n, D], op0=nl.maximum,
                                   operand0=L_FLOOR)
                nisa.reciprocal(dst=rr[0:qn_all, 0:n], data=rr[0:qn_all, 0:n])
            else:
                for gi, b in enumerate(batch):
                    qbn = qblocks[b[4]][1]
                    nisa.tensor_scalar(dst=rr[0:qbn, gi:gi + 1], data=ps[0:qbn, gi, D:DA], op0=nl.maximum,
                                       operand0=L_FLOOR)
                    nisa.reciprocal(dst=rr[0:qbn, gi:gi + 1], data=rr[0:qbn, gi:gi + 1])
            for gi, (r, u, ub, h, qb) in enumerate(batch):
                x = xs[r % 3]
                qbn = qblocks[qb][1]
                nisa.scalar_tensor_tensor(dst=ob[r % 2][0:qbn, qb, h, 0:D], data=ps[0:qbn, gi, 0:D],
                                          op0=nl.multiply, operand0=rr[0:qbn, gi:gi + 1], op1=nl.multiply,
                                          operand1=x[0:qbn, qb, PART["g"] + h, 0:D])
                done[r] = done.get(r, 0) + 1
                if done[r] == 2 * nqb:
                    for qbi, (qb0, qbn2) in enumerate(qblocks):
                        dst = (out[qb0:qb0 + qbn2, r, ocb:ocb + 2 * D] if transposed
                               else out[r, qb0:qb0 + qbn2, ocb:ocb + 2 * D])
                        nisa.dma_copy(dst=dst, src=ob[r % 2][0:qbn2, qbi, 0:2, 0:D], **dkw)

        # ------------------------------------------------------------ main loop (software-pipelined in program order)
        jobs = prep(0)
        for j in jobs:
            transpose_job(j)
        pending, tjobs, gu = [], [], 0
        for r in range(I):
            if r + 1 < I:
                tjobs.extend(prep(r + 1))
            for u, (q0u, qnu) in enumerate(units):
                ub = gu % 2
                gu += 1
                nb = (qnu + QC - 1) // QC
                pw = qnu // nb
                steps = len(ktiles)
                nbatch = -(-len(pending) // pv_bufs)
                groups_per_step = -(-nbatch // steps) if pending else 0
                left_units = len(units) - u
                tr_per_step = -(-len(tjobs) // (steps * left_units)) if tjobs else 0
                for kt, (k0, kn) in enumerate(ktiles):
                    sb = ctr["s"] % s_bufs
                    ctr["s"] += 1
                    st = [psum((PMAX, nbw, QC), nl.float32, banks["S"][sb][h]) for h in range(2)]
                    for c in range(nb):
                        for h in range(2):
                            nisa.nc_matmul(dst=st[h][0:kn, c, 0:pw],
                                           stationary=kp[r % 2][SLOT * h:SLOT * h + DA, k0:k0 + kn],
                                           moving=qp[r % 2][SLOT * h:SLOT * h + DA, q0u + c * pw:q0u + (c + 1) * pw],
                                           accumulate=False, tile_position=(SLOT * h, 0), tile_size=(64, _rup(kn)))
                    for h in range(2):
                        t = tt[ctr["t"] % t_bufs]
                        ctr["t"] += 1
                        nisa.tensor_tensor(dst=t[0:kn, 0:qnu], data1=st[h][0:kn, 0:nb, 0:pw],
                                           data2=bt[h][0:kn, kt, q0u:q0u + qnu], op=nl.add)
                        nisa.activation(dst=pt[ub][h][0:kn, kt, 0:qnu], op=nl.exp, data=t[0:kn, 0:qnu],
                                        scale=rs[0:kn, r:r + 1])
                    for _ in range(groups_per_step):
                        if pending:
                            pv_batch(pending[:pv_bufs])
                            del pending[:pv_bufs]
                    for _ in range(tr_per_step):
                        if tjobs:
                            transpose_job(tjobs.pop(0))
                while pending:
                    pv_batch(pending[:pv_bufs])
                    del pending[:pv_bufs]
                pending = [(r, u, ub, h, qb) for qb, (qb0, _) in enumerate(qblocks) if q0u <= qb0 < q0u + qnu
                           for h in range(2)]
            while tjobs:
                transpose_job(tjobs.pop(0))
        while pending:
            pv_batch(pending[:pv_bufs])
            del pending[:pv_bufs]
    return out
