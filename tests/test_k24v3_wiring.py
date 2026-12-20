"""K-24 v3 (BOLTZ_NEURON_K24_IMPL=v3, tutorial #79 step 5) off device: the flag and its dispatch (v3 for
N > K62_MAX_N where supported, K-62 / the current kernel otherwise, chosen before tracing), the host-side support rule
against the kernel's plan and SBUF budget, the module graph with the kernel emulated (k24v3_ref.Emulated) against the
bench's fp64 reference, and the bench knobs. The graph with the kernel in nki.simulate: tests/test_k24v3_sim.py."""
import importlib
import importlib.util
import os

import pytest

torch = pytest.importorskip("torch")

from boltz_neuron import k24v3_ref as R  # noqa: E402
from boltz_neuron import nki_strict as S  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H, D = 4, 32
V3_KNOBS = ("UNIT", "S_BUFS", "PV_BUFS", "TP_BUFS", "T_BUFS", "TP_EVICT", "SQ_ENGINE", "I_CHUNK", "PV", "GATE_MUL",
            "DMA")
ENV = ("BOLTZ_NEURON_K24_IMPL", "BOLTZ_NEURON_K24_V3_BIAS_ADD", "BOLTZ_NEURON_K24_V3_GATE", "BOLTZ_NEURON_K62_MAX_N",
       "BOLTZ_NEURON_K24_I_CHUNK", "NEURON_LOGICAL_NC_CONFIG", "BOLTZ_NEURON_K24_LAYOUT",
       *("BOLTZ_NEURON_K24_V3_" + k for k in V3_KNOBS))


@pytest.fixture
def tri(monkeypatch):
    """k24_tri_attn re-imported with the given env (read at import); restored afterwards."""
    import boltz_neuron.k24_tri_attn as K

    def load(**env):
        for k in ENV:
            monkeypatch.delenv(k, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        return importlib.reload(K)

    yield load
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    importlib.reload(K)


def bench():
    spec = importlib.util.spec_from_file_location("k24_bench_v3", os.path.join(ROOT, "scripts", "k24_bench.py"))
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    return B


def test_impl_v3_dispatch(tri):
    K = tri()
    assert K._use_v3(960, H, D) == (False, "BOLTZ_NEURON_K24_IMPL != v3")
    K = tri(BOLTZ_NEURON_K24_IMPL="v3")
    assert K.IMPL == "v3" and K.V3_BIAS_ADD == "head" and K.K62_MAX_N == 512
    for start in (True, False):
        for n in (544, 704, 960, 992, 1024):
            assert K._graph_fn(start, n, H, D) is K._forward_fn_k24v3, (start, n)
    assert K.CALLS["v3_unsupported"] == 0
    for start in (True, False):
        for n in (128, 416, 512):                      # N <= K62_MAX_N: K-62 or the current kernel, as before
            assert K._graph_fn(start, n, H, D) is (K._forward_fn if start else K._forward_fn_v2)
    assert K.CALLS["v3_unsupported"] == 6
    assert [K._v3_unit(n) for n in (544, 960, 992, 1024)] == ["row", "row", "chunk", "chunk"]
    K = tri(BOLTZ_NEURON_K24_IMPL=" V3 ", BOLTZ_NEURON_K62_MAX_N="384", BOLTZ_NEURON_K24_V3_BIAS_ADD=" Pair ")
    assert K.V3_BIAS_ADD == "pair" and K._graph_fn(True, 416, H, D) is K._forward_fn_k24v3
    with pytest.raises(ValueError, match="BOLTZ_NEURON_K24_V3_BIAS_ADD"):
        tri(BOLTZ_NEURON_K24_IMPL="v3", BOLTZ_NEURON_K24_V3_BIAS_ADD="both")
    assert K.V3_GATE == "exp"                          # default: ACT exp + one DVE op, not the GpSimd sigmoid
    assert tri(BOLTZ_NEURON_K24_IMPL="v3", BOLTZ_NEURON_K24_V3_GATE=" GPS ").V3_GATE == "gps"
    assert tri(BOLTZ_NEURON_K24_IMPL="v3", BOLTZ_NEURON_K24_V3_GATE="Exp_Act").V3_GATE == "exp_act"
    with pytest.raises(ValueError, match="BOLTZ_NEURON_K24_V3_GATE"):
        tri(BOLTZ_NEURON_K24_IMPL="v3", BOLTZ_NEURON_K24_V3_GATE="dve")
    assert K.V3_PV == "pt" and tri(BOLTZ_NEURON_K24_V3_PV="").V3_PV == "pt"      # default: today's PV layout
    assert tri(BOLTZ_NEURON_K24_IMPL="v3", BOLTZ_NEURON_K24_V3_PV=" VStat ").V3_PV == "vstat"
    for bad in ("v", "pv", "stat", "1"):
        with pytest.raises(ValueError, match="BOLTZ_NEURON_K24_V3_PV"):
            tri(BOLTZ_NEURON_K24_IMPL="v3", BOLTZ_NEURON_K24_V3_PV=bad)
    assert K.V3_GATE_MUL == "gps" and tri(BOLTZ_NEURON_K24_V3_GATE_MUL="").V3_GATE_MUL == "gps"
    assert tri(BOLTZ_NEURON_K24_IMPL="v3", BOLTZ_NEURON_K24_V3_GATE_MUL=" DVE ").V3_GATE_MUL == "dve"
    for bad in ("act", "gpsimd"):
        with pytest.raises(ValueError, match="BOLTZ_NEURON_K24_V3_GATE_MUL"):
            tri(BOLTZ_NEURON_K24_IMPL="v3", BOLTZ_NEURON_K24_V3_GATE_MUL=bad)
    assert K.V3_DMA == "row"
    assert tri(BOLTZ_NEURON_K24_IMPL="v3", BOLTZ_NEURON_K24_V3_DMA=" Coalesced ").V3_DMA == "coalesced"
    with pytest.raises(ValueError, match="BOLTZ_NEURON_K24_V3_DMA"):
        tri(BOLTZ_NEURON_K24_IMPL="v3", BOLTZ_NEURON_K24_V3_DMA="hw")


def test_unsupported_shapes_fall_back(tri, capsys):
    K = tri(BOLTZ_NEURON_K24_IMPL="v3")
    assert K._graph_fn(True, 1000, H, D) is K._forward_fn             # N % 32
    assert K._graph_fn(False, 1056, H, D) is K._forward_fn_v2         # > 1,024
    assert K._graph_fn(True, 960, H, 64) is K._forward_fn             # D
    assert K._graph_fn(True, 960, 8, D) is K._forward_fn              # H
    assert K._graph_fn(True, 960, H, D, inf=1e5) is K._forward_fn     # the kernel's key-mask constant is 1e9
    assert K.CALLS["v3_unsupported"] == 5
    out = capsys.readouterr().out
    assert "K-24 v3: not used for N=1000" in out and "inf=100000.0" in out
    K = tri(BOLTZ_NEURON_K24_IMPL="v3", NEURON_LOGICAL_NC_CONFIG="1")
    assert K._use_v3(960, H, D) == (False, "LNC=1 (v3: 2)") and K._graph_fn(True, 960, H, D) is K._forward_fn


def test_support_rule_matches_kernel_plan(tri):
    K = tri(BOLTZ_NEURON_K24_IMPL="v3")
    KK = S.load_kernel_module(os.path.join(ROOT, "boltz_neuron", "k24v3_kernel.py"))
    for J in range(16, 1100, 16):
        for ic in (32, 64):
            ok = K.v3_supported(J, D, H, ic)[0]
            try:
                p = KK.plan(ic, J, unit=K._v3_unit(J))
            except AssertionError:
                p = None
            assert ok == (p is not None), J
            if ok:
                assert p["psum_banks"] <= 8 and KK.sbuf_bytes(J, ic, K._v3_unit(J))[1] <= 184 * 1024, J
    n = K.V3_ROW_MAX_N                                 # the one-row unit wherever it fits
    assert KK.sbuf_bytes(n, 64, "row")[1] <= 184 * 1024 < KK.sbuf_bytes(n + 32, 64, "row")[1]
    assert KK.fused_weight is R.fused_weight and KK.unfuse is R.unfuse


def test_v3_tiling_knobs_parse(tri):
    K = tri(BOLTZ_NEURON_K24_IMPL="v3")
    assert (K.V3_UNIT, K.V3_S_BUFS, K.V3_PV_BUFS, K.V3_TP_BUFS, K.V3_T_BUFS, K.V3_TP_EVICT, K.V3_SQ_ENGINE,
            K.V3_I_CHUNK) == ("auto", 1, 2, 1, 2, "dve", "act", 0)          # the kernel's defaults
    K = tri(BOLTZ_NEURON_K24_IMPL="v3", BOLTZ_NEURON_K24_V3_UNIT=" Chunk ", BOLTZ_NEURON_K24_V3_S_BUFS=" 2",
            BOLTZ_NEURON_K24_V3_PV_BUFS="1", BOLTZ_NEURON_K24_V3_TP_BUFS="", BOLTZ_NEURON_K24_V3_T_BUFS="3",
            BOLTZ_NEURON_K24_V3_TP_EVICT="ALT", BOLTZ_NEURON_K24_V3_SQ_ENGINE="dve", BOLTZ_NEURON_K24_V3_I_CHUNK="1024")
    assert (K.V3_UNIT, K.V3_S_BUFS, K.V3_PV_BUFS, K.V3_TP_BUFS, K.V3_T_BUFS, K.V3_TP_EVICT, K.V3_SQ_ENGINE,
            K.V3_I_CHUNK) == ("chunk", 2, 1, 1, 3, "alt", "dve", 1024)
    assert [K._v3_unit(n) for n in (544, 960, 1024)] == ["chunk"] * 3
    for name, bad in (("UNIT", "half"), ("S_BUFS", "0"), ("S_BUFS", "two"), ("PV_BUFS", "9"), ("TP_BUFS", "5"),
                      ("T_BUFS", "1"), ("TP_EVICT", "gps"), ("SQ_ENGINE", "pe"), ("I_CHUNK", "-1"),
                      ("I_CHUNK", "2048")):
        with pytest.raises(ValueError, match="BOLTZ_NEURON_K24_V3_" + name):
            tri(BOLTZ_NEURON_K24_IMPL="v3", **{"BOLTZ_NEURON_K24_V3_" + name: bad})


def test_v3_knobs_checked_against_the_kernel_budget(tri, capsys):
    """v3_fit is the kernel's plan() / sbuf_bytes(); a knob combination that does not fit a shape falls back there."""
    K = tri(BOLTZ_NEURON_K24_IMPL="v3")
    KK = S.load_kernel_module(os.path.join(ROOT, "boltz_neuron", "k24v3_kernel.py"))
    for J in (544, 704, 960, 1024):
        for unit in ("row", "chunk"):
            for ic in (64, 192, J):
                for sb, pv, tp, tb in ((1, 2, 1, 2), (2, 2, 1, 2), (1, 1, 1, 2), (1, 4, 1, 2), (1, 2, 2, 2),
                                       (2, 1, 1, 4), (1, 2, 1, 3)):
                    ok = K.v3_fit(J, ic, unit, sb, pv, tp, tb)[0]
                    try:
                        KK.plan(ic, J, unit=unit, s_bufs=sb, pv_bufs=pv, tp_bufs=tp)
                        fits = KK.sbuf_bytes(J, ic, unit, t_bufs=tb, pv_bufs=pv)[1] <= 184 * 1024
                    except AssertionError:
                        fits = False
                    assert ok == fits, (J, unit, ic, sb, pv, tp, tb)
    # N = 960, one-row unit: PSUM 8 / 8 banks and SBUF 183.3 / 184 KiB at the defaults
    assert K.v3_fit(960, 64, "row") == (True, "")
    assert not K.v3_fit(960, 64, "row", s_bufs=2)[0] and not K.v3_fit(960, 64, "row", tp_bufs=2)[0]
    assert not K.v3_fit(960, 64, "row", t_bufs=3)[0] and "SBUF" in K.v3_fit(960, 64, "row", t_bufs=3)[1]
    assert not K.v3_fit(960, 960, "row")[0] and K.v3_fit(960, 192, "row")[0]   # rows on every partition: I x 4 B
    assert K.v3_fit(960, 960, "chunk", s_bufs=2)[0] and K.v3_fit(960, 64, "chunk", pv_bufs=4)[0]
    K = tri(BOLTZ_NEURON_K24_IMPL="v3", BOLTZ_NEURON_K24_V3_S_BUFS="2")
    ok, why = K._use_v3(960, H, D)
    assert not ok and "plan rejects" in why and K._graph_fn(True, 960, H, D) is K._forward_fn
    assert "K-24 v3: not used for N=960" in capsys.readouterr().out
    assert K._use_v3(1024, H, D) == (True, "")                                 # 512-query unit there: 4 + 2 + 2 banks
    K = tri(BOLTZ_NEURON_K24_IMPL="v3", BOLTZ_NEURON_K24_V3_S_BUFS="2", BOLTZ_NEURON_K24_V3_UNIT="chunk")
    assert all(K._use_v3(n, H, D)[0] for n in (544, 704, 960, 1024))
    K = tri(BOLTZ_NEURON_K24_IMPL="v3", BOLTZ_NEURON_K24_V3_I_CHUNK="1024")
    assert [K._v3_chunk(n) for n in (544, 960, 1024)] == [544, 960, 1024]
    assert K._use_v3(704, H, D)[0] and not K._use_v3(960, H, D)[0]          # one 960-row call: row unit SBUF
    K = tri(BOLTZ_NEURON_K24_IMPL="v3", BOLTZ_NEURON_K24_V3_I_CHUNK="192")
    assert [K._v3_chunk(n) for n in (544, 960, 1024)] == [32, 192, 64]       # 192 divides 960 only; else I_CHUNK
    assert K._use_v3(960, H, D)[0]


def test_emulated_kernel_layouts():
    """k24v3_ref.Emulated in the kernel's HBM layouts (both nodes) = v3() of the natural layouts."""
    g = torch.Generator().manual_seed(3)
    I, J = 3, 40
    q, k, v, gp = (torch.randn(I, J, H * D, generator=g).to(torch.bfloat16) for _ in range(4))
    tri_ = (2 * torch.randn(J, J, H, generator=g)).to(torch.bfloat16)
    tok = torch.ones(J, dtype=torch.bool)
    tok[-5:] = False
    rows = torch.tensor([True, False, True])
    ref = R.v3(q, k, v, gp, tri_, tok, rows, H, shift="row", g_pre=True)
    emu = R.Emulated()
    args = (tok.float().view(1, J), rows.float().view(1, I))
    o = emu[2](R.fuse(q, k, v, gp, H), tri_, *args, scale=D ** -0.5)
    oT = emu[2](R.fuse(q, k, v, gp, H).transpose(0, 1).contiguous(), tri_.transpose(0, 1).contiguous(), *args,
                scale=D ** -0.5, transposed=True)
    assert torch.equal(o, ref) and torch.equal(oT.transpose(0, 1), ref)
    assert [c["transposed"] for c in emu.calls] == [False, True]
    # pv="vstat": the emulator rounds O and l to bf16 before 1 / l, as the kernel does
    ref_b = R.v3(q, k, v, gp, tri_, tok, rows, H, shift="row", g_pre=True, o_bf16=True)
    ob = emu[2](R.fuse(q, k, v, gp, H), tri_, *args, scale=D ** -0.5, pv="vstat")
    assert torch.equal(ob, ref_b) and not torch.equal(ob, ref) and R.rel_l2(ob, ref) < 1e-2
    assert [c["pv"] for c in emu.calls] == ["pt", "pt", "vstat"]
    with pytest.raises(AssertionError):
        emu[2](R.fuse(q, k, v, gp, H), tri_, *args, scale=D ** -0.5, pv="v")


def test_module_graph_with_emulated_kernel(tri):
    """_forward_fn_k24v3 (both nodes, padding, I_CHUNK, both bias adds) with k24v3_ref.Emulated vs the bench's fp64
    reference of Algorithms 13/14; every pair row reaches the kernel exactly once, in the kernel's layouts."""
    pytest.importorskip("boltz.model.layers.triangular_attention.attention")
    B = bench()
    torch.set_grad_enabled(False)
    for ba, chunk, pv in (("head", "16", "pt"), ("pair", "64", "pt"), ("head", "32", "vstat")):
        K = tri(BOLTZ_NEURON_K24_IMPL="v3", BOLTZ_NEURON_K24_I_CHUNK=chunk, BOLTZ_NEURON_K24_V3_BIAS_ADD=ba,
                BOLTZ_NEURON_K24_V3_PV=pv)
        emu = R.Emulated()
        K._kernel_v3 = lambda: emu
        for i, node in enumerate(B.NODES):
            mod = B.randomize(B.node_class(node)(B.C_Z, B.C_HIDDEN, B.HEADS, inf=B.INF).eval(), 31 + i)
            for n, pad in ((32, 0), (64, 7), (48, 5)):
                z, mask = B.make_input(n, 5, pad)
                emu.calls.clear()
                o = B.k24_call(K._forward_fn_k24v3, mod, z, mask)
                e = B.errors(o, B.reference64(mod, z, mask), n - pad)
                assert e["rel_l2"] < 0.02 and torch.isfinite(o).all(), (ba, node, n, pad, e)
                ic = int(chunk) if n % int(chunk) == 0 else (32 if n % 32 == 0 else n)
                assert [c["rows"] for c in emu.calls] == [ic] * (n // ic)
                assert all(c["J"] == n and c["transposed"] is (node == "end") and c["bias_add"] == ba
                           and c["unit"] == "row" and c["dge"] == "none" and c["gate_engine"] == "exp"
                           and c["pv"] == pv for c in emu.calls), emu.calls
                res = B.k24_call(K._res_wrap(K._forward_fn_k24v3), mod, z, mask)
                assert (res - z - o).abs().max() < 1e-5


def test_module_graph_passes_the_tiling_knobs(tri):
    """The V3_* tiling knobs reach every kernel call; V3_I_CHUNK = 1024 makes one call per graph (no torch.cat)."""
    pytest.importorskip("boltz.model.layers.triangular_attention.attention")
    B = bench()
    torch.set_grad_enabled(False)
    K = tri(BOLTZ_NEURON_K24_IMPL="v3", BOLTZ_NEURON_K24_V3_UNIT="chunk", BOLTZ_NEURON_K24_V3_S_BUFS="2",
            BOLTZ_NEURON_K24_V3_PV_BUFS="1", BOLTZ_NEURON_K24_V3_T_BUFS="3", BOLTZ_NEURON_K24_V3_TP_EVICT="alt",
            BOLTZ_NEURON_K24_V3_SQ_ENGINE="dve", BOLTZ_NEURON_K24_V3_I_CHUNK="1024",
            BOLTZ_NEURON_K24_V3_GATE_MUL="dve", BOLTZ_NEURON_K24_V3_DMA="coalesced_hw")
    emu = R.Emulated()
    K._kernel_v3 = lambda: emu
    want = dict(unit="chunk", s_bufs=2, pv_bufs=1, tp_bufs=1, t_bufs=3, tp_evict="alt", sq_engine="dve",
                bias_add="head", dge="none", gate_engine="exp", gate_mul="dve", dma="coalesced_hw")
    for i, node in enumerate(B.NODES):
        mod = B.randomize(B.node_class(node)(B.C_Z, B.C_HIDDEN, B.HEADS, inf=B.INF).eval(), 41 + i)
        for n, pad in ((64, 7), (96, 0)):
            z, mask = B.make_input(n, 3, pad)
            emu.calls.clear()
            o = B.k24_call(K._forward_fn_k24v3, mod, z, mask)
            e = B.errors(o, B.reference64(mod, z, mask), n - pad)
            assert e["rel_l2"] < 0.02 and torch.isfinite(o).all(), (node, n, pad, e)
            assert [c["rows"] for c in emu.calls] == [n]
            assert all({k: c[k] for k in want} == want for c in emu.calls), emu.calls


def test_bench_knobs_accept_v3():
    B = bench()
    P = B.P
    assert B.validate({P + "IMPL": "v3"}) == ([], [])
    assert B.validate({P + "IMPL": "v3", P + "V3_BIAS_ADD": "pair"}) == ([], [])
    assert any("valid" in e for e in B.validate({P + "IMPL": "v3", P + "V3_BIAS_ADD": "both"})[0])
    assert any("no effect without K24_IMPL=v3" in w for w in B.validate({P + "V3_BIAS_ADD": "pair"})[1])
    assert any("only for shapes v3 does not support and N <= K62_MAX_N" in w
               for w in B.validate({P + "IMPL": "v3", P + "PT": "pe"})[1])
    assert any("K62_V3_MIN_N" in w for w in B.validate({P + "IMPL": "v3", "BOLTZ_NEURON_K62_V3_MIN_N": "544"})[1])
    assert any("no effect without K24_IMPL=v2" in w for w in B.validate({P + "IMPL": "v3", P + "V2_NORM": "dve"})[1])
    assert B.validate({P + "IMPL": "v3", P + "V3_PV": "vstat"}) == ([], [])
    assert any("valid" in e for e in B.validate({P + "IMPL": "v3", P + "V3_PV": "stat"})[0])
    assert any("no effect without K24_IMPL=v3" in w for w in B.validate({P + "V3_PV": "vstat"})[1])
    assert B.validate({P + "IMPL": "v3", P + "V3_GATE_MUL": "dve"}) == ([], [])
    assert any("valid" in e for e in B.validate({P + "IMPL": "v3", P + "V3_GATE_MUL": "act"})[0])
    assert any("no effect without K24_IMPL=v3" in w for w in B.validate({P + "V3_GATE_MUL": "dve"})[1])
    assert B.validate({P + "IMPL": "v3", P + "V3_DMA": "coalesced_hw"}) == ([], [])
    assert any("valid" in e for e in B.validate({P + "IMPL": "v3", P + "V3_DMA": "hw"})[0])
    names = [c["name"] for c in B.build_matrix()]
    assert "K24_IMPL=v3" in names and "K24_IMPL=v3+K24_V3_BIAS_ADD=pair" in names
    for knob, val in (("V3_UNIT", "chunk"), ("V3_PV_BUFS", "1"), ("V3_TP_EVICT", "alt"), ("V3_SQ_ENGINE", "dve"),
                      ("V3_I_CHUNK", "192")):
        assert B.validate({P + "IMPL": "v3", P + knob: val}) == ([], []), knob
        assert any("no effect without K24_IMPL=v3" in w for w in B.validate({P + knob: val})[1]), knob
        assert f"K24_IMPL=v3+K24_{knob}={val}" in names, knob
    assert any("valid" in e for e in B.validate({P + "IMPL": "v3", P + "V3_T_BUFS": "1"})[0])
    w = B.validate({P + "IMPL": "v3", P + "V3_S_BUFS": "2"})[1]
    assert any("do not fit" in x and "N = 544, 704, 960" in x for x in w), w
    assert B.validate({P + "IMPL": "v3", P + "V3_S_BUFS": "2", P + "V3_UNIT": "chunk"}) == ([], [])
    w = B.validate({P + "IMPL": "v3", P + "V3_I_CHUNK": "1024"})[1]
    assert any("N = 960" in x for x in w), w
    assert "K24_IMPL=v3+K24_V3_PV=vstat" in names


@pytest.mark.parametrize("env, J, start, impl, unit", [
    ({}, 960, True, "cte", None),
    ({"BOLTZ_NEURON_K24_IMPL": "v3"}, 960, True, "v3", "row"),
    ({"BOLTZ_NEURON_K24_IMPL": "v3"}, 416, False, "cte", None),
    ({"BOLTZ_NEURON_K24_IMPL": "v3", "BOLTZ_NEURON_K24_V3_BIAS_ADD": "pair"}, 1024, False, "v3", "chunk"),
    ({"BOLTZ_NEURON_K24_IMPL": "v3", "BOLTZ_NEURON_K62_MAX_N": "384"}, 416, True, "v3", "row"),
    ({"BOLTZ_NEURON_K24_IMPL": "v3"}, 1000, True, "cte", None),
    ({"BOLTZ_NEURON_K24_IMPL": "v3", "BOLTZ_NEURON_K24_V3_S_BUFS": "2"}, 960, True, "cte", None),
    ({"BOLTZ_NEURON_K24_IMPL": "v3", "BOLTZ_NEURON_K24_V3_S_BUFS": "2", "BOLTZ_NEURON_K24_V3_UNIT": "chunk",
      "BOLTZ_NEURON_K24_V3_I_CHUNK": "1024", "BOLTZ_NEURON_K24_V3_TP_EVICT": "alt"}, 960, False, "v3", "chunk"),
    ({"BOLTZ_NEURON_K24_IMPL": "v3", "BOLTZ_NEURON_K24_V3_I_CHUNK": "192", "BOLTZ_NEURON_K24_V3_PV_BUFS": "1",
      "BOLTZ_NEURON_K24_V3_SQ_ENGINE": "dve"}, 960, True, "v3", "row"),
    ({"BOLTZ_NEURON_K24_IMPL": "v3", "BOLTZ_NEURON_K24_V3_I_CHUNK": "1024"}, 960, True, "cte", None),
    ({"BOLTZ_NEURON_K24_IMPL": "v3", "BOLTZ_NEURON_K24_V3_PV": "vstat"}, 960, False, "v3", "row"),
    ({"BOLTZ_NEURON_K24_V3_PV": "vstat"}, 960, True, "cte", None),
])
def test_bench_expected_matches_effective(tri, env, J, start, impl, unit):
    """The bench's restatement of the dispatch rule (_expected) agrees with what the module does (_effective)."""
    B = bench()
    K = tri(**env)
    eff, exp = B._effective(K, start, J), B._expected(env, J, start)
    assert {k: (exp[k], eff[k]) for k in exp if k in eff and eff[k] != exp[k]} == {}
    assert (eff["impl"], eff["v3_unit"]) == (impl, unit)
    if impl == "v3":
        assert eff["kernel_calls"] * eff["v3_rows_per_call"] == J and eff["rows_per_call"] == [eff["v3_rows_per_call"]]


def test_compile_only_assumes_the_pair_mask(tri, monkeypatch):
    """TORCH_NEURONX_COMPILE_ONLY=1: device tensors hold placeholder data (the mask check read garbage and k24_bench fell
    back to stock attention off-box, 2026-12-16), so a device mask counts as Boltz's outer-product pair mask and the
    warm compiles the K-24 graphs the device runs. CPU masks are still checked."""
    bad = torch.ones(1, 8, 8)
    bad[0, 2, 3] = 0                                     # not an outer product
    dev = torch.empty(1, 8, 8, device="meta")            # stands in for a device tensor (no data)
    monkeypatch.setenv("TORCH_NEURONX_COMPILE_ONLY", "1")
    K = tri()
    assert K._is_outer_product(dev) and not K._is_outer_product(bad) and K._is_outer_product(torch.ones(1, 8, 8))
    monkeypatch.delenv("TORCH_NEURONX_COMPILE_ONLY")
    K = tri()
    assert not K._COMPILE_ONLY and not K._is_outer_product(bad)
