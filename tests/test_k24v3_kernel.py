"""SP-K24V3(kernel): boltz_neuron/k24v3_kernel.py on CPU without nki (tutorial #79, step 3). The kernel's helpers, its
PSUM / SBUF budget, the emulator form it implements (k24v3_ref.v3 shift="row", g_pre=True), and the strict rules:
nki_strict.trace() at the production shapes (J = 416 / 960, both nodes, both units) and lint(). The numerics against
the emulator run in nki.simulate on a host with the SDK (tests/test_k24v3_sim.py, scripts/k24v3_sim.py)."""
import math
import os

import pytest
import torch

from boltz_neuron import k24v3_ref as R
from boltz_neuron import nki_strict as S

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KF = os.path.join(HERE, "boltz_neuron", "k24v3_kernel.py")
K = S.load_kernel_module(KF)
H, D = 4, 32


@pytest.mark.parametrize("J", [32, 64, 96, 416, 512, 672, 704, 960, 1024])
@pytest.mark.parametrize("unit", ["row", "chunk"])
@pytest.mark.parametrize("pv", ["pt", "vstat"])
def test_plan_fits(J, unit, pv):
    p = K.plan(4, J, unit=unit, pv=pv)
    assert p["psum_banks"] <= 8 and p["pairs_per_prog"] == 1 and p["pv"] == pv
    assert sum(t[1] for t in p["ktiles"]) == J and sum(n for _, n in p["units"]) == J
    assert p["vk"] == (J % 128 != 0) and [t[2] - t[1] for t in p["ktiles"]][-1] == int(p["vk"])
    banks = [b for sb in p["banks"]["S"] for b in sb]
    assert len(set(banks)) == len(banks) and p["banks"]["PV"] not in banks
    if pv == "vstat":
        # O'^T: the PV banks; its transposes: a pair of their own, or the TP pairs when S takes 4 banks (row, J > 512)
        nbw = p["nbw"]
        s = {b + c for b in banks for c in range(nbw)}
        pvb = set(range(p["banks"]["PV"], p["banks"]["PV"] + 2))
        ot = {b + c for b in p["banks"]["OT"] for c in range(2)}
        assert not (s & pvb) and not (s & ot) and not (pvb & ot)
        assert (p["banks"]["OT"] == p["banks"]["TP"]) == (unit == "row" and J > 512)
        assert {k: v for k, v in K.plan(4, J, unit=unit).items() if k not in ("pv", "banks", "psum_banks")} == {
            k: v for k, v in p.items() if k not in ("pv", "banks", "psum_banks")}
    _, tot = K.sbuf_bytes(J, 8, unit=unit)
    if J <= 960 or unit == "chunk":
        assert tot <= 184 * 1024, tot                   # the design's usable SBUF per partition (#79)


def test_plan_rejects():
    for J in (16, 100, 1056):
        with pytest.raises(AssertionError):
            K.plan(2, J)
    with pytest.raises(AssertionError):
        K.plan(2, 1024, s_bufs=2, pv_bufs=2)            # 2 x 2 x 2 S banks + PV + TP > 8


def test_fuse_roundtrip_and_weight():
    g = torch.Generator().manual_seed(0)
    q, k, v, gg = (torch.randn(3, 5, H * D, generator=g) for _ in range(4))
    f = K.fuse(q, k, v, gg, H)
    assert f.shape == (3, 5, 4 * H * D)
    for a, b in zip(K.unfuse(f, H), (q, k, v, gg)):
        assert torch.equal(a, b)
    # one core's 256 columns of head pair p: [q_h0 q_h1 k_h0 k_h1 v_h0 v_h1 g_h0 g_h1]
    assert torch.equal(f[..., 256 + 64:256 + 96], k[..., 64:96])
    assert torch.equal(f[..., 192 + 32:256], gg[..., 32:64])
    C = 16
    ws = [torch.randn(H * D, C, generator=g) for _ in range(4)]
    x = torch.randn(7, C, generator=g)
    Wf = K.fused_weight(*ws, H)
    assert torch.allclose(x @ Wf.T, K.fuse(*(x @ w.T for w in ws), H), atol=1e-5)


@pytest.mark.parametrize("starting", [True, False], ids=["start", "end"])
def test_row_shift_form(starting):
    """shift="row" (the kernel: unshifted resident bias, the whole shift as one bf16 PE row) is as accurate as the
    designed shift="bias" form, and g_pre applies the sigmoid as the kernel does."""
    from test_k24v3_ref import inputs
    (q, k, v, g, tri, tok, rr), (x, mask, W, ri) = inputs(64, 60, None, starting)
    gp = R.module_inputs(x, mask, W, starting, rows=ri, g_pre=True)[3]
    assert torch.allclose(torch.sigmoid(gp.float()).to(torch.bfloat16).float(), g.float(), atol=1e-2)
    ex = R.exact(q, k, v, gp, tri, tok, rr, H, g_pre=True)
    a = R.v3(q, k, v, gp, tri, tok, rr, H, g_pre=True)
    b = R.v3(q, k, v, gp, tri, tok, rr, H, shift="row", g_pre=True)
    ea, eb = R.rel_l2(a, ex), R.rel_l2(b, ex)
    assert eb < 4e-3 and eb < 1.2 * ea, (ea, eb)
    assert R.rel_l2(b, a) < 3e-3
    with pytest.raises(AssertionError):
        R.v3(q, k, v, gp, tri, tok, rr, H, shift="row", bound_via="dve")


def _trace(J, I, transposed, **kw):
    args = [S.hbm((J, I, 4 * H * D) if transposed else (I, J, 4 * H * D)), S.hbm((J, J, H)),
            S.hbm((1, J), "float32"), S.hbm((1, I), "float32")]
    return S.trace(KF, "k24v3_attention", args, dict(scale=D ** -0.5, transposed=transposed, **kw), grid=2,
                   strict=True)


@pytest.mark.parametrize("J,I", [(32, 3), (64, 2), (416, 2), (960, 2)])
@pytest.mark.parametrize("transposed", [False, True], ids=["start", "end"])
@pytest.mark.parametrize("unit", ["row", "chunk"])
def test_strict_trace_clean(J, I, transposed, unit):
    if J <= 64 and unit == "chunk":
        pytest.skip("one unit")
    tr = _trace(J, I, transposed, unit=unit)
    assert tr.report() == [], S.format_trace(tr)
    nkt = math.ceil(J / 128)
    # per core and row: 2 heads x nkt key tiles x ceil(J / 512) QK matmuls, 2 x nkt x nqb PV matmuls
    per_row = 2 * nkt * math.ceil(J / 512) + 2 * nkt * nkt
    assert tr.ops["nc_matmul"] >= 2 * I * per_row
    assert tr.ops["activation"] >= 2 * I * 2 * nkt


@pytest.mark.parametrize("J,kw", [(416, dict(pv_bufs=1, tp_bufs=2)), (416, dict(s_bufs=2, pv_bufs=1)),
                                  (416, dict(tp_evict="alt")), (416, dict(t_bufs=1, tp_evict="act")),
                                  (512, {}), (384, dict(unit="chunk", pv_bufs=3)), (960, dict(bias_add="pair")),
                                  (960, dict(bias_add="pair", unit="chunk", s_bufs=2)),
                                  (416, dict(sq_engine="dve")), (416, dict(sq_engine="gps")),
                                  (960, dict(gate_engine="gps")), (416, dict(gate_engine="act")),
                                  (960, dict(gate_engine="exp_act")),
                                  (416, dict(gate_engine="exp_act", unit="chunk")),
                                  (960, dict(pv_bufs=1, tp_evict="alt", sq_engine="dve")),
                                  (960, dict(unit="chunk", s_bufs=2, t_bufs=3, tp_evict="act")),
                                  (960, dict(unit="chunk", pv_bufs=4, sq_engine="dve")),
                                  (960, dict(unit="chunk", tp_bufs=2, t_bufs=4)),
                                  (704, dict(unit="chunk", s_bufs=2, pv_bufs=2)),
                                  (416, dict(pv="vstat")), (960, dict(pv="vstat")),
                                  (416, dict(pv="vstat", unit="chunk")), (960, dict(pv="vstat", unit="chunk")),
                                  (416, dict(pv="vstat", pv_bufs=1, tp_bufs=2)),
                                  (384, dict(pv="vstat", unit="chunk", pv_bufs=3)),
                                  (960, dict(pv="vstat", bias_add="pair", unit="chunk", s_bufs=2)),
                                  (672, dict(pv="vstat", tp_evict="alt", gate_engine="gps"))], ids=str)
def test_strict_trace_knobs(J, kw):
    tr = _trace(J, 2, False, **kw)
    assert tr.report() == [], S.format_trace(tr)


@pytest.mark.parametrize("J,I", [(32, 3), (416, 2), (672, 2), (960, 2)])
@pytest.mark.parametrize("transposed", [False, True], ids=["start", "end"])
@pytest.mark.parametrize("unit", ["row", "chunk"])
def test_strict_trace_vstat(J, I, transposed, unit):
    """pv="vstat" on both nodes: clean, 2 x ceil(J / 512) x nkt PV matmuls per row and head pair (pt: 2 x nkt x nkt),
    plus one bf16 64-partition transpose per (head, 128-query block)."""
    if J <= 64 and unit == "chunk":
        pytest.skip("one unit")
    a, b = _trace(J, I, transposed, unit=unit), _trace(J, I, transposed, unit=unit, pv="vstat")
    assert b.report() == [], S.format_trace(b)
    nkt, nch = math.ceil(J / 128), math.ceil(J / 512)
    rows = 2 * I                                        # 2 programs (one head pair each)
    assert a.ops["nc_matmul"] - b.ops["nc_matmul"] == rows * 2 * nkt * (nkt - nch)
    assert b.ops["nc_transpose"] - a.ops["nc_transpose"] == rows * 2 * nkt
    assert b.ops["tensor_copy"] - a.ops["tensor_copy"] == rows * 2 * nch     # the O'^T evictions (DVE)


_MAKE_FAKE = S._make_fake


def _census(monkeypatch, J, I, **kw):
    """trace() with the PE instructions classified and the SBUF allocations summed per partition: (trace, census,
    SBUF bytes per partition). census["pv"]: the PV matmuls (an operand is the [V | 1] block of a natural block tile
    [128, nkt, 8, 64]); census["w128x128"]: PE instructions whose stationary (a transpose's input) is a full
    128 x 128 weight load (> 64 partitions and > 64 free elements); census["w_small"]: the others."""
    pe, sbuf = {}, [0]

    def fake():
        nki, nl, nisa = _MAKE_FAKE()
        mm, tp, nd = nisa.nc_matmul, nisa.nc_transpose, nl.ndarray

        def count(key):
            pe[key] = pe.get(key, 0) + 1

        def weights(st):
            v = S._v(st)
            count("w128x128" if v.partitions() > 64 and math.prod(v.shape[1:]) > 64 else "w_small")

        def nc_matmul(dst, stationary, moving, **k):
            if any(S._v(x).tile.shape[2:] == (K.NBLK, 64) for x in (stationary, moving)):
                count("pv")
            weights(stationary)
            return mm(dst, stationary, moving, **k)

        def nc_transpose(dst, data, **k):
            weights(data)
            return tp(dst, data, **k)

        def ndarray(shape, dtype, buffer="sbuf", **k):
            t = nd(shape, dtype, buffer, **k)
            if t.buffer == "sbuf":
                sbuf[0] += math.prod(t.shape[1:]) * t.dtype.bytes
            return t

        nisa.nc_matmul, nisa.nc_transpose, nl.ndarray = nc_matmul, nc_transpose, ndarray
        return nki, nl, nisa

    monkeypatch.setattr(S, "_make_fake", fake)
    tr = _trace(J, I, False, **kw)
    return tr, pe, sbuf[0] // 2                         # per program (the 2 programs allocate the same tiles)


@pytest.mark.parametrize("unit", ["row", "chunk"])
def test_vstat_pe_counts(monkeypatch, unit):
    """J = 960 (window 12's shape): pv="vstat" cuts the PV matmuls 4x (2 x 8 -> 2 x 2 per row, head and key tile)
    and the 128 x 128 weight loads (PV stationaries P^T [128 keys, 128 queries]) 8x, with no extra SBUF."""
    J, I = 960, 4
    a, pa, sa = _census(monkeypatch, J, I, unit=unit)
    b, pb, sb = _census(monkeypatch, J, I, unit=unit, pv="vstat")
    rows = 2 * I
    assert pa["pv"] == rows * 2 * 8 * 8 and pb["pv"] == rows * 2 * 2 * 8           # 1024 -> 256 at I = 4
    assert pa["pv"] >= 3 * pb["pv"]
    assert pa["w128x128"] >= 3 * pb["w128x128"], (pa, pb)
    assert a.ops["nc_matmul"] - b.ops["nc_matmul"] == pa["pv"] - pb["pv"]
    assert b.ops["nc_transpose"] - a.ops["nc_transpose"] == rows * 2 * 8          # the O'^T transposes back
    assert b.nins < a.nins and sb == sa, (a.nins, b.nins, sa, sb)


def test_lint_clean():
    bad = [x for x in S.lint(KF, {"D": 32}) if x.severity != "info"]
    assert bad == [], bad
