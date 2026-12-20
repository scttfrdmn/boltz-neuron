"""K-24 v3: triangle-attention core with keys on partitions and the torch glue folded in. NKI 0.8, NeuronCore-v3.

Tutorial #79 (design 12-15, K-62 review 12-16, steps 1-2 12-16). The numerics are k24v3_ref.v3(shift="row",
g_pre=True, bound_on=True, bound_via="pe", denom="ones", gate="fused"); tests/test_k24v3_kernel.py
checks this file's structure on CPU (strict trace, lint, budgets) and tests/test_k24v3_sim.py runs it in nki.simulate.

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
  Q'^T, K'^T [128, J] bf16   PE transposes (bf16, 128 partitions) of the natural [j, 128] blocks of qkvg, the Q and
       K blocks of one key tile into two PSUM banks and out with one DVE copy. Slot h holds Q^T / K^T at partitions
       64h .. 64h + 31 and the 33rd contraction row at 64h + 32: K' row = 1, Q' row = bf16(-c[q]),
       c = (max_{real k} bias[h, q, k] + offset) / scale + |q| max_{real k} |k|
  S^T[k, q] = [K | 1] . [Q | -c]          PE, 2 slots in 64-row tiles (tile_position (64h, 0)), fp32 PSUM, one bank
                                          per 512 q columns
  T = S^T + B^T[k, h, q]                  DVE, one instruction per (key tile, head) (bias_add="pair": both heads in
                                          one); the resident fp32 bias B^T = (tri + (tok - 1) 1e9) / scale (unshifted)
  P^T = bf16(exp(rs_i * T))               ACT, rs_i = scale * rows[i] (0 for a padded row: P = 1, so o = mean_k v)
  [O | l][q] = sum_kt P^T^T [V | 1]       PE, P^T stationary (<= 128 q), V' = [V | 1] moving (33 columns), fp32
                                          PSUM accumulate over the key tiles, one bank per 128-query group
  out = bf16((O * (1 / max(l, 2^-115))) * sigmoid(g))   per PV batch (both heads of a query block): one DVE
                                          reciprocal of l from PSUM, one DVE multiply (1 / l broadcast over d) into
                                          fp32 SBUF, one GpSimd gate multiply
  pv="vstat" (opt-in) swaps the PV operands: per (row, head, 512-query chunk)
  O'^T[d, q] = sum_kt V'^T P^T            PE, V' [keys, 33] stationary, P^T moving (<= 512 q), fp32 PSUM accumulate
                                          over the key tiles, one bank per (head, chunk): 2 matmuls per (row, head,
                                          key tile) at J = 960 instead of 8, each with a 33-column weight load
  bf16(O'^T) -> SBUF                      DVE, one copy per (head, chunk), into the tri block (free after the
                                          prologue; its partitions 32..63 are zeroed per head pair, the transpose pad)
  [O | l][q] = PE transpose               per 128-query block and head: bf16, 64 input partitions -> [q, 64] bf16 PSUM,
                                          then the epilogue above unchanged. O and l are rounded to bf16 before 1 / l
                                          (k24v3_ref.v3(o_bf16=True)).
The shift c bounds every score of query q from above (Cauchy-Schwarz, tutorial #79 step 1), so no row max is taken and
exp never overflows; it is a per-query constant, so the softmax is unchanged. The denominator floor 2^-115 is a
virtual key: when J % 128 != 0, the last key tile's first spare partition carries K' = 0, B^T = 0 (so P = 1) and
V' = [0 | 2^-115], so every l already includes it (l + 2^-115 = max(l, 2^-115) in fp32 for any l that matters);
for J % 128 == 0 one DVE max per PV batch does it. Norms:
|q|^2, |k|^2 per (j, head) on ACT (square; sq_engine) and DVE (sum) in the natural layout, the masked max over keys by
a GpSimd partition reduce and a 1-row PE broadcast, sqrt on GpSimd; c is written into the natural block before the
transposes carry it to partitions 32 / 96.

Rules relied on (nki 0.8 docs; nki_strict R1-R6): every matmul / transpose writes PSUM at offset 0 of a 2 KiB bank
(explicit addresses), with explicit accumulate; transposes are bf16 with 32 / 64 / 128 input partitions; PSUM tiles
are allocated per use, so a stale bank is never read (the simulator NaN-fills each allocation). Engines are explicit
wherever the compiler could otherwise pick ACT (the binding engine).
"""
import nki
import nki.isa as nisa
import nki.language as nl

from boltz_neuron.k24v3_ref import fuse, fused_weight, unfuse  # noqa: F401  (the layout, host side)

PMAX = 128
QC = 512                 # fp32 columns per PSUM bank (matmul moving size limit on NC-v3)
BANK = 2048              # bytes per partition per PSUM bank
NBANKS = 8
SLOT = 64                # partition stride of the two head slots (64-row PE tiles)
DA = 33                  # D + 1 contraction rows per slot
L_FLOOR = 2.0 ** -115    # denominator floor (as k24v2_kernel / k24v3_ref)
INF = 1e9                # key-mask magnitude (as Boltz)
SQRT_MIN = 2.0 ** -110   # added to |q|^2 max|k|^2 before the sqrt (its accurate input range starts at 2^-116)
GATE_MIN = -28.0         # gate_engine="exp_act": g clamped here first, so exp(-g) + 1 < 2^42 (ACT reciprocal's accurate
                         # input range); sigmoid(-28) = 6.9e-13
NBLK = 8                 # 64-column blocks per natural row: q_h0 q_h1 k_h0 k_h1 v_h0 v_h1 g_h0 g_h1
PART = {"q": 0, "k": 2, "v": 4, "g": 6}


def _rup(n):
    """Partition count of a transpose input covering n rows (32 / 64 / 128)."""
    return 32 if n <= 32 else (64 if n <= 64 else PMAX)


def plan(I, J, H=4, D=32, nprog=2, unit="row", s_bufs=1, pv_bufs=2, tp_bufs=1, pv="pt"):
    """Static tiling and PSUM bank map of one call. Pure Python (CPU tests and scripts use it too).
    ktiles: (k0, kn, kne) with kne = kn + 1 on the last tile when it carries the virtual key (J % 128 != 0).
    pv="vstat": the PV banks hold the O'^T accumulators (one bank per (head, 512-query chunk) group of a batch) and the
    bf16 transposes of O'^T back to [q, 33] get a bank pair "OT" of their own when two banks are left, else they share
    the TP pairs (row unit above 512 queries: S takes 4 banks). It needs no more PSUM or SBUF than "pt"."""
    assert D == 32 and H % 2 == 0 and (H // 2) % nprog == 0, (D, H, nprog)
    assert J % 32 == 0 and 32 <= J <= 1024, J
    assert unit in ("row", "chunk"), unit
    assert pv in ("pt", "vstat"), pv
    vk = J % PMAX != 0
    starts = list(range(0, J, PMAX))
    ktiles = [(k0, min(PMAX, J - k0), min(PMAX, J - k0) + (1 if vk and k0 == starts[-1] else 0)) for k0 in starts]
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
    banks["TP"] = [b + 2 * t for t in range(tp_bufs)]      # each: 2 banks (the Q and the K transpose of a key tile)
    b += 2 * tp_bufs
    banks["MISC"] = banks["TP"][-1]            # 1-row broadcasts share the last transpose pair (tiny, rare)
    if pv == "vstat":
        if b + 2 <= NBANKS:
            banks["OT"] = [b]                  # one pair: the two heads' [q, 64] bf16 transposes of a query block
            b += 2
        else:
            banks["OT"] = list(banks["TP"])
    assert b <= NBANKS, (b, banks)
    pairs = H // 2
    return {"ktiles": ktiles, "units": units, "qblocks": [(q0, min(PMAX, J - q0)) for q0 in range(0, J, PMAX)],
            "nbw": nbw, "banks": banks, "psum_banks": b, "pairs_per_prog": pairs // nprog, "rows": I, "vk": vk,
            "pv": pv}


def sbuf_bytes(J, I, unit="row", t_bufs=2, x_bufs=3, pv_bufs=2):
    """Per-partition SBUF bytes of the kernel's allocations (the budget the design caps at ~129 of 184 KiB).
    pv="vstat" allocates nothing more: its bf16 O'^T staging is the tri block of the prologue."""
    nkt = (J + PMAX - 1) // PMAX
    W = J if unit == "row" else QC
    parts = {"bias B^T (2 heads fp32)": 2 * nkt * J * 4, "P^T (2 units x 2 slots bf16)": 2 * 2 * nkt * W * 2,
             "natural blocks X": x_bufs * nkt * NBLK * 64 * 2, "Q'^T / K'^T (2 rows)": 2 * 2 * (J + 1) * 2,
             "T (2 heads fp32)": max(2, t_bufs) * 2 * W * 4, "out rows": 2 * nkt * 64 * 2,
             "norm temps": nkt * 4 * 32 * 4 + nkt * 64, "row scales": I * 4,
             "prologue (tri block; key-mask row and max temp alias T in the row unit)":
                 J * 4 * 2 + (0 if unit == "row" else 3 * J * 4),
             "small": 2048 + 2 * pv_bufs * 32 * 4}
    return parts, sum(parts.values())




@nki.jit
def k24v3_attention(qkvg, tri, tok, rows, scale=1.0, transposed=False, offset=0.0, unit="row", s_bufs=1, pv_bufs=2,
                    tp_bufs=1, t_bufs=2, tp_evict="dve", bias_add="head", sq_engine="act", dge="none",
                    gate_engine="exp", pv="pt", gate_mul="gps", dma="row"):
    """softmax(scale q k^T + bias) v * sigmoid(g) per pair row and head; see the module docstring.
    unit: "row" = one score / exp instruction per (key tile, head) over all J queries (P^T double-buffered per row),
    "chunk" = per 512 queries. s_bufs / pv_bufs / tp_bufs: PSUM buffers (score tiles per head, PV groups, transpose
    pairs). tp_evict: engine of the Q / K transpose evictions (dve | act | alt). offset: constant shift folded into c.
    bias_add: "head" = one score tile and one DVE bias add per head (the PE computes the other head's scores while
    DVE adds), "pair" = both heads in one tile and one DVE add (half the DVE instructions; with one score buffer the PE
    and DVE then alternate per key tile). sq_engine: engine of the per-row |q|^2 / |k|^2 squares (act | dve | gps).
    gate_engine: the per-row gate sigmoid. exp (default) = 1 / (1 + exp(-g)): exp on ACT, which already holds the exp
    table for P^T, then a DVE add and reciprocal, fp32 until the bf16 result; exp_act = ACT only for the
    transcendentals: DVE clamps g at GATE_MIN, ACT exp(-g), ACT reciprocal(e + 1) (the + 1 as the activation bias; no
    DVE reciprocal, which the compiler's model puts at 3.3 us per row at 960 on the DVE critical path); act = ACT
    sigmoid (a second activation table, so a table switch per row); gps = GpSimd sigmoid (window 12, N=960: ~23 us per
    row, GpSimd alone on the core for 19 of the 80 ms per call; tutorial #79).
    pv: layout of the PV matmuls. pt (default) = P^T stationary (<= 128 queries), [V | 1] moving (33 columns), one
    128 x 128 weight load per (row, head, query block, key tile); vstat = [V | 1] stationary, P^T moving (<= 512
    queries) into O'^T, then a bf16 eviction and one bf16 PE transpose per (head, 128-query block) back to [q, 33]
    before the same epilogue (O and l rounded to bf16 before 1 / l; module docstring).
    gate_mul: the epilogue's gate multiply. gps (default) = O / l on DVE into fp32 SBUF, then the gate multiply on
    GpSimd (window 12, N=960: ~5 ms per call per core on GpSimd); dve = one DVE scalar_tensor_tensor per head,
    (O * 1/l) * g straight from PSUM (same operations and order, nothing on GpSimd).
    dma: the per-row natural-block loads and output stores. row (default) = one DMA per key tile / query block (2 x 8
    per row at 960, all on the sync queue; window 12: Sync alone ~5 ms per call per core); coalesced = the 128-row
    tiles in one access pattern plus the tail tile (2 + 2 per row at 960; same bytes and descriptors); coalesced_hw =
    coalesced, with the stores on the ACT queue's hardware DGE (dge_mode=hwdge, engine=scalar)."""
    if transposed:
        J, I, F = qkvg.shape
    else:
        I, J, F = qkvg.shape
    H = tri.shape[2]
    D = F // (4 * H)
    HD = H * D
    assert tuple(tri.shape) == (J, J, H) and tuple(tok.shape) == (1, J) and tuple(rows.shape) == (1, I)
    assert tp_evict in ("dve", "act", "alt") and bias_add in ("head", "pair") and sq_engine in ("act", "dve", "gps"), (
        tp_evict, bias_add, sq_engine)
    assert gate_engine in ("exp", "exp_act", "act", "gps"), gate_engine
    assert pv in ("pt", "vstat") and gate_mul in ("gps", "dve"), (pv, gate_mul)
    assert dma in ("row", "coalesced", "coalesced_hw"), dma
    if nl.program_ndim() != 0:
        nprog, pid = nl.num_programs(axes=0), nl.program_id(axis=0)
    else:
        nprog, pid = 1, 0
    pl = plan(I, J, H, D, nprog, unit, s_bufs, pv_bufs, tp_bufs, pv)
    ktiles, units, qblocks, nbw, banks, vk = pl["ktiles"], pl["units"], pl["qblocks"], pl["nbw"], pl["banks"], pl["vk"]
    nkt = len(ktiles)
    nqb = len(qblocks)
    knl = ktiles[-1][1]
    W = units[0][1]
    inv = 1.0 / scale
    out = nl.ndarray((J, I, HD) if transposed else (I, J, HD), dtype=qkvg.dtype, buffer=nl.shared_hbm)
    dkw = {"dge_mode": nisa.dge_mode.none} if dge == "none" else {}
    skw = {"dge_mode": nisa.dge_mode.hwdge, "engine": nisa.scalar_engine} if dma == "coalesced_hw" else dkw
    dve, gps = nisa.vector_engine, nisa.gpsimd_engine
    # dma != "row": the leading full 128-row key tiles / query blocks go as one DMA each way per row (HBM access
    # pattern [partition = row in tile, tile, 64-column block, column]); a tail tile keeps its own DMA
    nfk = sum(1 for _, kn, _ in ktiles if kn == PMAX) if dma != "row" else 0
    nfq = sum(1 for _, qn in qblocks if qn == PMAX) if dma != "row" else 0
    assert all(ktiles[t][0] == t * PMAX for t in range(nfk)) and all(qblocks[t][0] == t * PMAX for t in range(nfq))
    ps_in, ps_out = (I * F, I * HD) if transposed else (F, HD)       # HBM partition strides (elements)

    def psum(shape, dtype, bank):
        return nl.ndarray(shape, dtype=dtype, buffer=nl.psum, address=(0, bank * BANK))

    ctr = {"tp": 0, "ev": 0, "pv": 0, "t": 0, "s": 0, "ot": 0}

    def tp_tile():
        t = psum((PMAX, 2, 2 * QC), nl.bfloat16, banks["TP"][ctr["tp"] % len(banks["TP"])])
        ctr["tp"] += 1
        return t

    def ot_tile():
        """pv="vstat": the [q, 64] bf16 transposes of O'^T for the two heads of a query block (one bank each)."""
        t = psum((PMAX, 2, 2 * QC), nl.bfloat16, banks["OT"][ctr["ot"] % len(banks["OT"])])
        ctr["ot"] += 1
        return t

    def evict(dst, src):
        e = tp_evict
        if e == "alt":
            e = "dve" if ctr["ev"] % 2 == 0 else "act"
        ctr["ev"] += 1
        if e == "act":
            nisa.activation(dst=dst, op=nl.copy, data=src)
        else:
            nisa.tensor_copy(dst=dst, src=src, engine=dve)

    # ---------------------------------------------------------------- SBUF (all allocated once: fixed budget)
    bt = nl.ndarray((PMAX, nkt, 2, J), dtype=nl.float32, buffer=nl.sbuf)                     # B^T [k, kt, h, q]
    xs = [nl.ndarray((PMAX, nkt, NBLK, 64), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(3)]
    qkp = [nl.ndarray((PMAX, 2, J + 1), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(2)]   # [Q'^T | K'^T]
    pt = [[nl.ndarray((PMAX, nkt, W), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(2)] for _ in range(2)]
    tt = [nl.ndarray((PMAX, 2, W), dtype=nl.float32, buffer=nl.sbuf) for _ in range(max(2, t_bufs))]
    ob = [nl.ndarray((PMAX, nqb, 2, D), dtype=qkvg.dtype, buffer=nl.sbuf) for _ in range(2)]
    tmo = [nl.ndarray((PMAX, pv_bufs, D), dtype=nl.float32, buffer=nl.sbuf) for _ in range(2)]
    lf = nl.ndarray((PMAX, pv_bufs), dtype=nl.float32, buffer=nl.sbuf)
    sq = nl.ndarray((PMAX, nkt, 4, D), dtype=nl.float32, buffer=nl.sbuf)
    n2 = nl.ndarray((PMAX, nkt, 4), dtype=nl.float32, buffer=nl.sbuf)
    nk = nl.ndarray((PMAX, nkt, 2), dtype=nl.float32, buffer=nl.sbuf)
    vq = nl.ndarray((PMAX, nkt, 2), dtype=nl.float32, buffer=nl.sbuf)
    cq = nl.ndarray((PMAX, nkt, 2), dtype=nl.float32, buffer=nl.sbuf)
    mkp = nl.ndarray((PMAX, 2), dtype=nl.float32, buffer=nl.sbuf)
    mk1 = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
    ones1 = nl.ndarray((1, PMAX), dtype=nl.float32, buffer=nl.sbuf)
    onec = nl.ndarray((PMAX, 1), dtype=nl.float32, buffer=nl.sbuf)       # the activation bias of exp_act's 1 / (e + 1)
    tok1 = nl.ndarray((1, J), dtype=nl.float32, buffer=nl.sbuf)
    rows1 = nl.ndarray((1, I), dtype=nl.float32, buffer=nl.sbuf)
    if W == J:          # prologue-only temporaries alias the T buffers (the main loop has not started)
        kmr, tmp = tt[0][:, 0, 0:J], tt[1]
    else:
        kmr = nl.ndarray((PMAX, J), dtype=nl.float32, buffer=nl.sbuf)
        tmp = nl.ndarray((PMAX, 2, J), dtype=nl.float32, buffer=nl.sbuf)
    # kmr: key mask (tok - 1) 1e9 on every partition; tmp: masked bias rows (start node)
    rs = nl.ndarray((PMAX, I), dtype=nl.float32, buffer=nl.sbuf)        # scale * rows[i] on every partition
    tokc = nl.ndarray((PMAX, nkt), dtype=nl.float32, buffer=nl.sbuf)    # tok[kt * 128 + p]
    kmc = nl.ndarray((PMAX, nkt), dtype=nl.float32, buffer=nl.sbuf)     # key mask per key on its partition
    tok2 = nl.ndarray((PMAX, nkt, 2), dtype=nl.float32, buffer=nl.sbuf)
    mbn = nl.ndarray((PMAX, nkt, 2), dtype=nl.float32, buffer=nl.sbuf)  # max_{real k} bias[h, q] (q natural)
    mbp = nl.ndarray((PMAX, nkt, 2), dtype=nl.float32, buffer=nl.sbuf)  # (mbn + offset) / scale
    tr = nl.ndarray((PMAX, J, H), dtype=nl.bfloat16, buffer=nl.sbuf)    # one natural block of tri
    part = nl.ndarray((PMAX, 2), dtype=nl.float32, buffer=nl.sbuf)

    # ---------------------------------------------------------------- constants (once per call)
    nisa.memset(dst=ones1, value=1.0)
    nisa.memset(dst=onec, value=1.0)
    nisa.memset(dst=tr, value=0.0)
    nisa.memset(dst=tokc, value=0.0)
    nisa.memset(dst=mbn, value=0.0)
    for x in xs:        # pads (finite for the transposes), the ones of [K | 1] and [V | 1]; DMAs write cols 0:32 only
        nisa.memset(dst=x, value=0.0)
        nisa.memset(dst=x[:, :, 2:6, D:D + 1], value=1.0)
        if vk:          # the virtual key (row knl of the last tile): K' = 0, V' = [0 | floor]
            nisa.memset(dst=x[knl:knl + 1, nkt - 1, 2:4, D:D + 1], value=0.0)
            nisa.memset(dst=x[knl:knl + 1, nkt - 1, 4:6, D:D + 1], value=L_FLOOR)
    if vk:
        nisa.memset(dst=bt[knl:knl + 1, nkt - 1, 0:2, 0:J], value=0.0)
    nisa.dma_copy(dst=tok1[0:1, 0:J], src=tok[0:1, 0:J], **dkw)
    nisa.dma_copy(dst=rows1[0:1, 0:I], src=rows[0:1, 0:I], **dkw)
    for kt, (k0, kn, _) in enumerate(ktiles):
        nisa.dma_copy(dst=tokc[0:kn, kt:kt + 1], src=tok[0:1, k0:k0 + kn], **dkw)
    def bcast_rows(src, n, dst, a, b):
        """dst[p, :] = (src[0, :] + a) * b on every partition (1-row PE broadcast)."""
        for c0 in range(0, n, QC):
            cn = min(QC, n - c0)
            bc = psum((PMAX, QC), nl.float32, banks["MISC"])
            nisa.nc_matmul(dst=bc[0:PMAX, 0:cn], stationary=ones1[0:1, 0:PMAX], moving=src[0:1, c0:c0 + cn],
                           accumulate=False)
            nisa.tensor_scalar(dst=dst[0:PMAX, c0:c0 + cn], data=bc[0:PMAX, 0:cn], op0=nl.add, operand0=a,
                               op1=nl.multiply, operand1=b, engine=dve)

    bcast_rows(rows1, I, rs, 0.0, scale)
    nisa.tensor_scalar(dst=kmc, data=tokc, op0=nl.add, operand0=-1.0, op1=nl.multiply, operand1=INF, engine=dve)
    for h in range(2):
        nisa.tensor_copy(dst=tok2[:, :, h], src=tokc, engine=dve)

    for hh in range(pl["pairs_per_prog"]):
        hp = pid * pl["pairs_per_prog"] + hh
        heads = (2 * hp, 2 * hp + 1)
        cb = hp * 8 * D                          # column base of this pair in qkvg
        ocb = hp * 2 * D                         # column base in out

        # ------------------------------------------------------------ resident bias B^T and the max bias per query
        if not transposed:
            bcast_rows(tok1, J, kmr, -1.0, INF)
        hs = slice(heads[0], heads[0] + 2)
        if not transposed:
            for qt, (q0, qn, _) in enumerate(ktiles):
                tq = _rup(qn)
                nisa.dma_copy(dst=tr[0:qn, 0:J, 0:H], src=tri[q0:q0 + qn, 0:J, 0:H], **dkw)
                nisa.tensor_tensor(dst=tmp[0:qn, 0:2, 0:J], data1=tr[0:qn, 0:J, hs].permute((0, 2, 1)),
                                   data2=kmr[0:qn, 0:J].expand_dim(1).broadcast(1, 2), op=nl.add, engine=dve)
                nisa.tensor_reduce(dst=mbn[0:qn, qt, 0:2], op=nl.maximum, data=tmp[0:qn, 0:2, 0:J], axis=(2,),
                                   engine=dve)
                for kt, (k0, kn, _) in enumerate(ktiles):
                    tp = tp_tile()
                    for hl, h in enumerate(heads):
                        nisa.nc_transpose(dst=tp[0:kn, hl, 0:tq], data=tr[0:tq, k0:k0 + kn, h])
                    nisa.tensor_scalar(dst=bt[0:kn, kt, 0:2, q0:q0 + qn], data=tp[0:kn, 0:2, 0:qn], op0=nl.add,
                                       operand0=kmc[0:kn, kt:kt + 1], op1=nl.multiply, operand1=inv, engine=dve)
        else:
            for kt, (k0, kn, _) in enumerate(ktiles):
                tk = _rup(kn)
                nisa.dma_copy(dst=tr[0:kn, 0:J, 0:H], src=tri[k0:k0 + kn, 0:J, 0:H], **dkw)
                # masked in place (bf16: real keys exact, masked keys ~ -1e9), then scaled into B^T
                nisa.tensor_scalar(dst=tr[0:kn, 0:J, hs], data=tr[0:kn, 0:J, hs], op0=nl.add,
                                   operand0=kmc[0:kn, kt:kt + 1], engine=dve)
                nisa.tensor_scalar(dst=bt[0:kn, kt, 0:2, 0:J], data=tr[0:kn, 0:J, hs].permute((0, 2, 1)),
                                   op0=nl.multiply, operand0=inv, engine=dve)
                for qt, (q0, qn, _) in enumerate(ktiles):
                    tp = tp_tile()
                    for hl, h in enumerate(heads):
                        nisa.nc_transpose(dst=tp[0:qn, hl, 0:tk], data=tr[0:tk, q0:q0 + qn, h])
                    if kt == 0:
                        nisa.tensor_reduce(dst=mbn[0:qn, qt, 0:2], op=nl.maximum, data=tp[0:qn, 0:2, 0:kn],
                                           axis=(2,), engine=dve)
                    else:
                        nisa.tensor_reduce(dst=part[0:qn, 0:2], op=nl.maximum, data=tp[0:qn, 0:2, 0:kn], axis=(2,),
                                           engine=dve)
                        nisa.tensor_tensor(dst=mbn[0:qn, qt, 0:2], data1=mbn[0:qn, qt, 0:2], data2=part[0:qn, 0:2],
                                           op=nl.maximum, engine=dve)
        nisa.tensor_scalar(dst=mbp, data=mbn, op0=nl.add, operand0=offset, op1=nl.multiply, operand1=inv, engine=dve)
        if pv == "vstat":   # the tri block is now the bf16 O'^T staging [d, q, head]: zero its transpose pad rows
            nisa.memset(dst=tr[32:_rup(DA), 0:J, 0:2], value=0.0)

        # ------------------------------------------------------------ per-row front end
        def prep(r):
            """Natural blocks of row r, the gate, the norms and the shift c (written into the q blocks' column 32).
            Returns the row's transposes as deferred jobs (one per key tile: its Q and K blocks)."""
            x = xs[r % 3]
            if nfk > 1:
                off = r * F + cb if transposed else r * J * F + cb
                nisa.dma_copy(dst=x[0:PMAX, 0:nfk, 0:NBLK, 0:D],
                              src=qkvg.ap(pattern=[[ps_in, PMAX], [PMAX * ps_in, nfk], [D, NBLK], [1, D]], offset=off),
                              **dkw)
            for jb, (j0, jn, _) in enumerate(ktiles):
                if jb < nfk and nfk > 1:
                    continue
                src = qkvg[j0:j0 + jn, r, cb:cb + 8 * D] if transposed else qkvg[r, j0:j0 + jn, cb:cb + 8 * D]
                nisa.dma_copy(dst=x[0:jn, jb, 0:NBLK, 0:D], src=src, **dkw)
            g = x[:, :, PART["g"]:PART["g"] + 2, 0:D]
            if gate_engine == "gps":
                nisa.activation(dst=g, op=nl.sigmoid, data=g, engine=gps)
            elif gate_engine == "act":
                nisa.activation(dst=g, op=nl.sigmoid, data=g)
            elif gate_engine == "exp_act":  # fp32 in the squares' scratch, as exp
                e = sq[:, :, 0:2, :]
                nisa.tensor_scalar(dst=e, data=g, op0=nl.maximum, operand0=GATE_MIN, engine=dve)
                nisa.activation(dst=e, op=nl.exp, data=e, scale=-1.0)
                nisa.activation(dst=g, op=nl.reciprocal, data=e, bias=onec)
            else:           # fp32 in the squares' scratch (free until the squares below); exp(-g) = inf -> 1 / inf = 0
                e = sq[:, :, 0:2, :]
                nisa.activation(dst=e, op=nl.exp, data=g, scale=-1.0)
                nisa.tensor_scalar(dst=e, data=e, op0=nl.add, operand0=1.0, engine=dve)
                nisa.reciprocal(dst=g, data=e)
            qk = x[:, :, 0:4, 0:D]
            if sq_engine == "act":
                nisa.activation(dst=sq, op=nl.square, data=qk)
            else:                                                    # GpSimd elementwise is ~9 ns / element
                nisa.tensor_tensor(dst=sq, data1=qk, data2=qk, op=nl.multiply,
                                   engine=dve if sq_engine == "dve" else gps)
            nisa.tensor_reduce(dst=n2, op=nl.add, data=sq, axis=(3,), engine=dve)
            nisa.tensor_tensor(dst=nk, data1=n2[:, :, 2:4], data2=tok2, op=nl.multiply, engine=gps)
            nisa.tensor_reduce(dst=mkp[:, 0:2], op=nl.maximum, data=nk.permute((0, 2, 1)), axis=(2,), engine=dve)
            nisa.tensor_partition_reduce(dst=mk1[0:1, 0:2], op=nl.maximum, data=mkp[0:PMAX, 0:2])
            bc = psum((PMAX, QC), nl.float32, banks["MISC"])
            nisa.nc_matmul(dst=bc[0:PMAX, 0:2], stationary=ones1[0:1, 0:PMAX], moving=mk1[0:1, 0:2],
                           accumulate=False)
            nisa.tensor_tensor(dst=vq, data1=n2[:, :, 0:2], data2=bc[0:PMAX, 0:2].expand_dim(1).broadcast(1, nkt),
                               op=nl.multiply, engine=dve)
            nisa.tensor_scalar(dst=vq, data=vq, op0=nl.add, operand0=SQRT_MIN, engine=gps)
            nisa.activation(dst=vq, op=nl.sqrt, data=vq, engine=gps)
            nisa.tensor_tensor(dst=cq, data1=vq, data2=mbp, op=nl.add, engine=gps)
            nisa.tensor_scalar(dst=x[:, :, 0:2, D], data=cq, op0=nl.multiply, operand0=-1.0, engine=gps)
            return [(x, jb, j0, kne, qkp[r % 2]) for jb, (j0, _, kne) in enumerate(ktiles)]

        def transpose_job(job):
            x, jb, j0, w, dst = job                 # w: columns (the tile's keys incl. the virtual one)
            tp = tp_tile()
            rp = _rup(w)
            for s_, blk in enumerate((PART["q"], PART["k"])):
                nisa.nc_transpose(dst=tp[0:PMAX, s_, 0:rp], data=x[0:rp, jb, blk:blk + 2, 0:64])
            evict(dst[0:PMAX, 0:2, j0:j0 + w], tp[0:PMAX, 0:2, 0:w])

        # ------------------------------------------------------------ PV groups and output
        done = {}

        def runs_of(batch):
            """Runs of consecutive groups (r, u, ub, h, block) with the same row and block and consecutive heads."""
            runs = []
            for gi, b in enumerate(batch):
                if runs and runs[-1][1][0] == b[0] and runs[-1][1][4] == b[4] and b[3] == runs[-1][1][3] + runs[-1][2]:
                    runs[-1][2] += 1
                else:
                    runs.append([gi, b, 1])
            return runs

        def finish(src, s0, tm, r, qb, h, n):
            """Heads h .. h + n - 1 of row r's query block qb, [O | l] in src[0:qbn, s0:s0 + n, 0:DA] (PSUM): 1 / l and
            O / l on DVE (lf / tm slots s0 ..), the gate multiply on GpSimd (gate_mul="dve": both in one DVE op per
            head);
            the output DMAs once the row is done."""
            x = xs[r % 3]
            qbn = qblocks[qb][1]
            if vk:          # l >= 2^-115 already (the virtual key)
                nisa.reciprocal(dst=lf[0:qbn, s0:s0 + n], data=src[0:qbn, s0:s0 + n, D])
            else:
                nisa.tensor_scalar(dst=lf[0:qbn, s0:s0 + n], data=src[0:qbn, s0:s0 + n, D], op0=nl.maximum,
                                   operand0=L_FLOOR, engine=dve)
                nisa.reciprocal(dst=lf[0:qbn, s0:s0 + n], data=lf[0:qbn, s0:s0 + n])
            if gate_mul == "dve":       # (O * 1/l) * g per head, O from PSUM, the 1 / l per partition
                for k in range(n):
                    nisa.scalar_tensor_tensor(dst=ob[r % 2][0:qbn, qb, h + k, 0:D], data=src[0:qbn, s0 + k, 0:D],
                                              op0=nl.multiply, operand0=lf[0:qbn, s0 + k:s0 + k + 1],
                                              op1=nl.multiply, operand1=x[0:qbn, qb, PART["g"] + h + k, 0:D],
                                              engine=dve)
            else:
                nisa.tensor_tensor(dst=tm[0:qbn, s0:s0 + n, 0:D], data1=src[0:qbn, s0:s0 + n, 0:D],
                                   data2=lf[0:qbn, s0:s0 + n].expand_dim(2).broadcast(2, D), op=nl.multiply,
                                   engine=dve)
                nisa.tensor_tensor(dst=ob[r % 2][0:qbn, qb, h:h + n, 0:D], data1=tm[0:qbn, s0:s0 + n, 0:D],
                                   data2=x[0:qbn, qb, PART["g"] + h:PART["g"] + h + n, 0:D], op=nl.multiply,
                                   engine=gps)
            done[r] = done.get(r, 0) + n
            if done[r] == 2 * nqb:
                if nfq > 1:
                    off = r * HD + ocb if transposed else r * J * HD + ocb
                    dst = out.ap(pattern=[[ps_out, PMAX], [PMAX * ps_out, nfq], [D, 2], [1, D]], offset=off)
                    nisa.dma_copy(dst=dst, src=ob[r % 2][0:PMAX, 0:nfq, 0:2, 0:D], **skw)
                for qbi, (qb0, qbn2) in enumerate(qblocks):
                    if qbi < nfq and nfq > 1:
                        continue
                    dst = (out[qb0:qb0 + qbn2, r, ocb:ocb + 2 * D] if transposed
                           else out[r, qb0:qb0 + qbn2, ocb:ocb + 2 * D])
                    nisa.dma_copy(dst=dst, src=ob[r % 2][0:qbn2, qbi, 0:2, 0:D], **skw)

        def pv_batch_pt(batch):
            """Up to pv_bufs (row, unit, head, q-block) groups: PV matmuls (one bank each), then per run of groups
            with the same row and q-block (the two heads): 1 / l and O / l on DVE, the gate multiply on GpSimd."""
            ps = psum((PMAX, pv_bufs, QC), nl.float32, banks["PV"])
            for gi, (r, u, ub, h, qb) in enumerate(batch):
                x = xs[r % 3]
                q0u = units[u][0]
                qb0, qbn = qblocks[qb]
                for kt, (k0, kn, kne) in enumerate(ktiles):
                    nisa.nc_matmul(dst=ps[0:qbn, gi, 0:DA], stationary=pt[ub][h][0:kne, kt, qb0 - q0u:qb0 - q0u + qbn],
                                   moving=x[0:kne, kt, PART["v"] + h, 0:DA], accumulate=(kt > 0))
            tm = tmo[ctr["pv"] % 2]
            ctr["pv"] += 1
            for g0, (r, u, ub, h, qb), n in runs_of(batch):
                finish(ps, g0, tm, r, qb, h, n)

        def pv_batch_vstat(batch):
            """Up to pv_bufs (row, unit, head, chunk start c0) groups: O'^T [33, <= 512 q] = V'^T P^T, one fp32 bank
            each, accumulated over the key tiles. Per run of groups with the same row and chunk (the two heads): the
            bf16 evictions into the staging tr[0:33, q, head] (DVE), then per 128-query block one bf16 PE transpose
            per head (64 input partitions: rows 33..63 are the zero pad) into an OT pair, and finish()."""
            ps = psum((PMAX, pv_bufs, QC), nl.float32, banks["PV"])
            for gi, (r, u, ub, h, c0) in enumerate(batch):
                x = xs[r % 3]
                q0u, qnu = units[u]
                cn = min(QC, q0u + qnu - c0)
                for kt, (k0, kn, kne) in enumerate(ktiles):
                    nisa.nc_matmul(dst=ps[0:DA, gi, 0:cn], stationary=x[0:kne, kt, PART["v"] + h, 0:DA],
                                   moving=pt[ub][h][0:kne, kt, c0 - q0u:c0 - q0u + cn], accumulate=(kt > 0))
            for g0, (r, u, ub, h, c0), n in runs_of(batch):
                q0u, qnu = units[u]
                cn = min(QC, q0u + qnu - c0)
                for i in range(n):
                    nisa.tensor_copy(dst=tr[0:DA, c0:c0 + cn, h + i], src=ps[0:DA, g0 + i, 0:cn], engine=dve)
                for qb, (qb0, qbn) in enumerate(qblocks):
                    if not c0 <= qb0 < c0 + cn:
                        continue
                    ot = ot_tile()
                    for i in range(n):
                        nisa.nc_transpose(dst=ot[0:qbn, i, 0:_rup(DA)], data=tr[0:_rup(DA), qb0:qb0 + qbn, h + i])
                    tm = tmo[ctr["pv"] % 2]
                    ctr["pv"] += 1
                    finish(ot, 0, tm, r, qb, h, n)

        pv_batch = pv_batch_vstat if pv == "vstat" else pv_batch_pt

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
                for kt, (k0, kn, kne) in enumerate(ktiles):
                    sb = ctr["s"] % s_bufs
                    ctr["s"] += 1
                    if bias_add == "pair":
                        st = psum((PMAX, 2, nbw, QC), nl.float32, banks["S"][sb][0])     # both heads' banks
                        sth = [st[0:PMAX, h] for h in range(2)]
                    else:
                        sth = [psum((PMAX, nbw, QC), nl.float32, banks["S"][sb][h]) for h in range(2)]
                    for c in range(nb):
                        for h in range(2):
                            nisa.nc_matmul(dst=sth[h][0:kne, c, 0:pw],
                                           stationary=qkp[r % 2][SLOT * h:SLOT * h + DA, 1, k0:k0 + kne],
                                           moving=qkp[r % 2][SLOT * h:SLOT * h + DA, 0,
                                                             q0u + c * pw:q0u + (c + 1) * pw],
                                           accumulate=False, tile_position=(SLOT * h, 0), tile_size=(64, _rup(kne)))
                    t = tt[ctr["t"] % len(tt)]
                    ctr["t"] += 1
                    if bias_add == "pair":
                        nisa.tensor_tensor(dst=t[0:kne, 0:2, 0:qnu], data1=st[0:kne, 0:2, 0:nb, 0:pw],
                                           data2=bt[0:kne, kt, 0:2, q0u:q0u + qnu], op=nl.add, engine=dve)
                    else:
                        for h in range(2):
                            nisa.tensor_tensor(dst=t[0:kne, h, 0:qnu], data1=sth[h][0:kne, 0:nb, 0:pw],
                                               data2=bt[0:kne, kt, h, q0u:q0u + qnu], op=nl.add, engine=dve)
                    for h in range(2):
                        nisa.activation(dst=pt[ub][h][0:kne, kt, 0:qnu], op=nl.exp, data=t[0:kne, h, 0:qnu],
                                        scale=rs[0:kne, r:r + 1])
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
                if pv == "vstat":       # one group per (head, 512-query chunk of the unit)
                    pending = [(r, u, ub, h, c0) for c0 in range(q0u, q0u + qnu, QC) for h in range(2)]
                else:
                    pending = [(r, u, ub, h, qb) for qb, (qb0, _) in enumerate(qblocks) if q0u <= qb0 < q0u + qnu
                               for h in range(2)]
            while tjobs:
                transpose_job(tjobs.pop(0))
        while pending:
            pv_batch(pending[:pv_bufs])
            del pending[:pv_bufs]
    return out
