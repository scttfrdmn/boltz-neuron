"""K-24 v2 (BOLTZ_NEURON_K24_IMPL=v2, tutorial #79) off device: flag wiring and fallback rules, the stabiliser bound,
the kernel's arithmetic emulated on CPU against fp64 (incl. large logits and fully masked keys), the module graph
with the kernel emulated, the bench knobs, and (only where nki is installed) the NKI simulator."""
import importlib
import importlib.util
import math
import os

import pytest

torch = pytest.importorskip("torch")

from boltz_neuron import k24v2 as V  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H, D = 4, 32
V2_ENV = ("BOLTZ_NEURON_K24_IMPL", "BOLTZ_NEURON_K24_V2_BIAS_DVE", "BOLTZ_NEURON_K24_V2_NORM",
          "BOLTZ_NEURON_K24_V2_ROWTILE", "BOLTZ_NEURON_K24_V2_BIAS", "BOLTZ_NEURON_K24_V3_BIAS_ADD",
          "BOLTZ_NEURON_K24_V3_GATE", *("BOLTZ_NEURON_K24_V3_" + k for k in ("UNIT", "S_BUFS", "PV_BUFS", "TP_BUFS",
                                                                              "T_BUFS", "TP_EVICT", "SQ_ENGINE",
                                                                              "I_CHUNK", "PV", "GATE_MUL", "DMA")))


@pytest.fixture
def tri(monkeypatch):
    """k24_tri_attn re-imported with the given env (IMPL is read at import); restored afterwards."""
    import boltz_neuron.k24_tri_attn as K

    def load(**env):
        for k in V2_ENV:
            monkeypatch.delenv(k, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        return importlib.reload(K)

    yield load
    for k in V2_ENV:
        monkeypatch.delenv(k, raising=False)
    importlib.reload(K)


def case(J, rows=2, seed=0, kind="normal", pad=None):
    g = torch.Generator().manual_seed(seed)
    pad = max(1, J // 10) if pad is None else pad
    sd, sb = (3.0, 10.0) if kind == "stress" else (1.0, 2.0)
    q = (sd * torch.randn(H, rows, J, D, generator=g)).to(torch.bfloat16)
    k = (sd * torch.randn(H, rows, J, D, generator=g)).to(torch.bfloat16)
    v = torch.randn(H, rows, J, D, generator=g).to(torch.bfloat16)
    key_ok = torch.ones(J, dtype=torch.bool)
    if kind == "allmask":
        key_ok[:] = False
    else:
        key_ok[J - pad:] = False
    t = sb * torch.randn(H, J, J, generator=g)
    if kind == "stress":       # one +40 spike per row on a real key
        idx = torch.randint(0, J - pad, (H, J), generator=g)
        t.scatter_add_(-1, idx[..., None], torch.full((H, J, 1), 40.0))
    bias = t.to(torch.bfloat16).float() + (1e9 * (key_ok.float() - 1.0))[None, None, :]
    return q, k, v, bias, key_ok


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp(min=1e-30)).item()


# ------------------------------------------------------------------------------------------- flag and fallback

def test_impl_flag_default_v2_and_invalid(tri):
    K = tri()
    assert K.IMPL == "cte" and K._use_v2(960, H, D) == (False, "BOLTZ_NEURON_K24_IMPL != v2")
    assert K._graph_fn(True, 416, H, D) is K._forward_fn and K._graph_fn(False, 960, H, D) is K._forward_fn_v2
    K = tri(BOLTZ_NEURON_K24_IMPL="v2")
    assert K.IMPL == "v2" and K.V2_BIAS_DVE == 0.75 and K.V2_NORM == "pe" and K.V2_ROWTILE is False
    assert K.V2_BIAS == "scaled"
    for start in (True, False):
        for n in (128, 416, 960, 1024):
            assert K._graph_fn(start, n, H, D) is K._forward_fn_k24v2
    assert K.CALLS["v2_unsupported"] == 0
    K = tri(BOLTZ_NEURON_K24_IMPL=" V2 ", BOLTZ_NEURON_K24_V2_BIAS_DVE="0.25", BOLTZ_NEURON_K24_V2_NORM="dve",
            BOLTZ_NEURON_K24_V2_ROWTILE="1", BOLTZ_NEURON_K24_V2_BIAS="exact")
    assert K.IMPL == "v2" and K.V2_BIAS_DVE == 0.25 and K.V2_NORM == "dve" and K.V2_ROWTILE is True
    assert K.V2_BIAS == "exact"
    with pytest.raises(ValueError, match="BOLTZ_NEURON_K24_V2_BIAS"):
        tri(BOLTZ_NEURON_K24_IMPL="v2", BOLTZ_NEURON_K24_V2_BIAS="hilo")
    with pytest.raises(ValueError, match="BOLTZ_NEURON_K24_IMPL"):
        tri(BOLTZ_NEURON_K24_IMPL="v4")


@pytest.mark.parametrize("J, d, h, rows, ok", [
    (416, 32, 4, 64, True), (960, 32, 4, 64, True), (128, 32, 4, 64, True), (2048, 32, 4, 32, True),
    (1000, 32, 4, 40, False),      # N % 32
    (2080, 32, 4, 32, False),      # > MAX_J (SBUF budget)
    (416, 64, 4, 64, False),       # D
    (416, 32, 8, 64, False),       # H (kernel generic, not validated)
    (416, 32, 4, 0, False),
])
def test_supported(J, d, h, rows, ok):
    assert V.supported(J, d, h, rows)[0] is ok


def test_unsupported_shape_falls_back_to_current_kernel(tri, capsys):
    K = tri(BOLTZ_NEURON_K24_IMPL="v2")
    assert K._graph_fn(True, 1000, H, D) is K._forward_fn            # N % 32 != 0: current kernel, v1 layout
    assert K._graph_fn(False, 1000, H, D) is K._forward_fn_v2
    assert K._graph_fn(True, 416, H, 64) is K._forward_fn             # other D
    assert K._graph_fn(True, 416, 8, D) is K._forward_fn              # other H
    assert K.CALLS["v2_unsupported"] == 4
    assert "K-24 v2: current kernel for N=1000" in capsys.readouterr().out


def test_v2_flag_is_registered_and_off_by_default(monkeypatch):
    from boltz_neuron import sp_tuning
    sp_tuning.enabled()
    f = sp_tuning.FEATURES["BOLTZ_NEURON_K24_IMPL"]
    assert f.stage == "info" and f.install is None
    monkeypatch.delenv("BOLTZ_NEURON_K24_IMPL", raising=False)
    assert "BOLTZ_NEURON_K24_IMPL" not in sp_tuning.enabled()
    monkeypatch.setenv("BOLTZ_NEURON_K24_IMPL", "v2")
    assert "BOLTZ_NEURON_K24_IMPL" in sp_tuning.enabled()
    installed = {"patches": []}
    assert "BOLTZ_NEURON_K24_IMPL" in sp_tuning.apply(installed, "info")


def test_bench_knobs_accept_v2():
    spec = importlib.util.spec_from_file_location("k24_bench_v2", os.path.join(ROOT, "scripts", "k24_bench.py"))
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    P = B.P
    assert B.validate({P + "IMPL": "v2"}) == ([], [])
    assert B.parse_config("v2:K24_IMPL=v2,K24_V2_BIAS_DVE=0.25")["env"] == {P + "IMPL": "v2",
                                                                            P + "V2_BIAS_DVE": "0.25"}
    assert B.validate({P + "IMPL": "v2", P + "V2_NORM": "dve", P + "V2_BIAS_DVE": "0"})[0] == []
    assert any("valid" in e for e in B.validate({P + "IMPL": "v4"})[0])
    assert any("no effect without K24_IMPL=v2" in w for w in B.validate({P + "V2_BIAS_DVE": "0.25"})[1])
    assert any("no effect without K24_IMPL=v2" in w for w in B.validate({P + "V2_ROWTILE": "1"})[1])
    assert B.validate({P + "IMPL": "v2", P + "V2_ROWTILE": "1"}) == ([], [])
    assert B.validate({P + "IMPL": "v2", P + "V2_BIAS": "exact"}) == ([], [])
    assert any("valid" in e for e in B.validate({P + "IMPL": "v2", P + "V2_BIAS": "hilo"})[0])
    assert any("only for shapes v2 does not support" in w
               for w in B.validate({P + "IMPL": "v2", P + "PT": "pe"})[1])
    names = [c["name"] for c in B.build_matrix()]
    assert "K24_IMPL=v2" in names and "K24_IMPL=v2+K24_V2_BIAS_DVE=0" in names
    exp = B._expected({P + "IMPL": "v2"}, 960, True)
    assert exp["impl"] == "v2" and exp["v2_norm"] == "pe" and exp["v2_bias_dve"] == 0.75 and not exp["v2_rowtile"]
    assert exp["v2_bias"] == "scaled"
    assert B._expected({P + "IMPL": "v2"}, 1000, True)["impl"] == "cte"
    assert B._expected({}, 960, True)["impl"] == "cte"


# ------------------------------------------------------------------------------------------------- stabiliser

@pytest.mark.parametrize("kind", ["normal", "stress"])
def test_stabiliser_is_a_safe_bound(kind):
    """m >= max_k logit - O_MARGIN (no overflow) and m <= max_k logit + UNDERFLOW (no underflow) on these inputs."""
    q, k, v, bias, key_ok = case(256, kind=kind, seed=3)
    scale = 1.0 / math.sqrt(D)
    st = V.looseness(q, k, bias, key_ok, scale)
    assert st["overflow_rows"] == 0 and st["underflow_rows"] == 0
    assert 0.0 <= st["cs_gap_mean"] <= st["cs_gap_max"] < V.O_MARGIN + V.UNDERFLOW
    m, m_up = V.stabiliser(q, k, bias, key_ok, scale, detail=True)
    assert torch.equal(m, (m_up - V.O_MARGIN).clamp(min=V.M_FLOOR))


def test_stabiliser_adversarial_bound_is_detected():
    """Large, mutually orthogonal q and k: the Cauchy-Schwarz bound is ~scale |q| |k| above the true max. The gap
    exceeds the 143 window (rows underflow to 0), and the cheap diagonal check flags those rows."""
    J, scale = 64, 1.0 / math.sqrt(D)
    q = torch.zeros(1, 1, J, D)
    k = torch.zeros(1, 1, J, D)
    q[..., 0] = 120.0
    k[..., 1] = 120.0                       # q.k = 0 for every pair, |q| |k| scale = 2546
    key_ok = torch.ones(J, dtype=torch.bool)
    bias = torch.zeros(1, J, J)
    st = V.looseness(q, k, bias, key_ok, scale)
    assert st["cs_gap_max"] > V.O_MARGIN + V.UNDERFLOW and st["underflow_rows"] == J
    assert st["at_risk_rows"] == J          # m_up - (diagonal logit) > 143: detectable without QK^T
    qT, kT, vb, negm, biasT = V.kernel_inputs(q, k, torch.ones(1, 1, J, D), bias, key_ok, scale)
    # (the kernel would return 0 for those rows: finite, but wrong; see the K-24 v2 report)
    o = V.emulate(qT, kT, vb, negm, biasT, scale=scale)
    assert torch.isfinite(o).all() and o.abs().max() == 0


def test_stabiliser_masks_and_floor():
    q, k, v, bias, key_ok = case(128, kind="allmask")
    m = V.stabiliser(q, k, bias, key_ok, 1.0 / math.sqrt(D))
    assert (m == V.M_FLOOR).all()           # no real key: clamped, so -m/scale cannot cancel the -1e9 bias


# ----------------------------------------------------------------------------- the kernel's arithmetic on CPU

@pytest.mark.parametrize("J", [128, 256, 416])
@pytest.mark.parametrize("kind", ["normal", "stress"])
@pytest.mark.parametrize("norm", ["pe", "dve"])
@pytest.mark.parametrize("exact", [False, True])
def test_emulated_kernel_matches_fp64(J, kind, norm, exact):
    q, k, v, bias, key_ok = case(J, kind=kind, seed=J)
    scale = 1.0 / math.sqrt(D)
    o = V.emulate(*V.kernel_inputs(q, k, v, bias, key_ok, scale, exact=exact), scale=scale, norm=norm,
                  bias_exact=exact)
    o = o.view(H, 2, J, D) if norm == "pe" else o.view(H, 2, D, J).transpose(-1, -2)
    ref = V.reference(q, k, v, bias, scale)
    # exact: the bias enters unrounded (bf16 bias x bf16(1/scale) in fp32): ~ the bf16 output rounding (0.0017);
    # rounding bias / scale to bf16 (scaled, as the current kernel) gives 0.006-0.011 on these inputs
    assert rel(o, ref) < (0.005 if exact else 0.02) and torch.isfinite(o).all()


def test_bf16_round():
    assert V.bf16_round(math.sqrt(32)) == 5.65625 and V.bf16_round(1.0 + 2 ** -8) == 1.0      # ties to even
    assert V.bf16_round(1.0 + 3 * 2 ** -9) == 1.0 + 2 ** -7 and V.bf16_round(-3.0) == -3.0
    src = open(os.path.join(ROOT, "boltz_neuron", "k24v2_kernel.py")).read()
    body = lambda s: s[s.index("def bf16_round"):].split('"""')[2].split("\n\n")[0]  # noqa: E731
    assert body(src) == body(open(os.path.join(ROOT, "boltz_neuron", "k24v2.py")).read())   # kernel's copy


def test_emulated_kernel_all_keys_masked_gives_zero():
    q, k, v, bias, key_ok = case(128, kind="allmask")
    o = V.emulate(*V.kernel_inputs(q, k, v, bias, key_ok, 1.0 / math.sqrt(D)), scale=1.0 / math.sqrt(D))
    assert torch.isfinite(o).all() and o.abs().max() == 0


def test_kernel_plan_partial_tiles():
    kp = importlib.util.find_spec("nki")
    if kp is None:      # plan() is pure python, but lives in the NKI module: re-implement the check from the source
        src = open(os.path.join(ROOT, "boltz_neuron", "k24v2_kernel.py")).read()
        assert "def plan(" in src and "is_transpose=True" in src and "accumulate=False" in src
        pytest.skip("nki not installed")
    from boltz_neuron.k24v2_kernel import plan
    p = plan(256, D, 960, H, group=2, nprog=2)
    assert p["ktiles"][-1] == (896, 64) and p["qblks"] == [(0, 512), (512, 448)]
    assert p["groups"] == [[0, 1], [2, 3], [4, 5], [6], [7]] and p["batches"][1][0] == 128
    assert plan(256, D, 416, H)["groups"] == [[0, 1], [2], [3]]


# ---------------------------------------------------------------------------------- module graph, emulated

def test_module_graph_with_emulated_kernel(tri):
    """_forward_fn_k24v2 (both nodes, both output layouts, padding) with k24v2.Emulated vs the bench's fp64
    reference of Algorithms 13/14; every pair row reaches the kernel exactly once, batch = H x rows."""
    pytest.importorskip("boltz.model.layers.triangular_attention.attention")
    spec = importlib.util.spec_from_file_location("k24_bench_v2m", os.path.join(ROOT, "scripts", "k24_bench.py"))
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    torch.set_grad_enabled(False)
    for norm, rt, bm in (("pe", "0", "scaled"), ("dve", "1", "exact"), ("pe", "0", "exact")):
        K = tri(BOLTZ_NEURON_K24_IMPL="v2", BOLTZ_NEURON_K24_V2_NORM=norm, BOLTZ_NEURON_K24_I_CHUNK="16",
                BOLTZ_NEURON_K24_V2_ROWTILE=rt, BOLTZ_NEURON_K24_V2_BIAS=bm)
        emu = V.Emulated()
        K._kernel_v2 = lambda: emu
        for i, node in enumerate(B.NODES):
            mod = B.randomize(B.node_class(node)(B.C_Z, B.C_HIDDEN, B.HEADS, inf=B.INF).eval(), 21 + i)
            for n, pad in ((32, 0), (64, 7)):
                z, mask = B.make_input(n, 5, pad)
                emu.calls.clear()
                o = B.k24_call(K._forward_fn_k24v2, mod, z, mask)
                e = B.errors(o, B.reference64(mod, z, mask), n - pad)
                assert e["rel_l2"] < 0.02 and torch.isfinite(o).all(), (norm, bm, node, n, pad, e)
                assert sum(c["batch"] for c in emu.calls) == H * n and {c["norm"] for c in emu.calls} == {norm}
                assert all(c["batch"] == H * 16 and c["bias_dve"] == 0.75 and c["dge"] == "none"
                           and c["rowtile"] is (rt == "1") and c["bias_exact"] is (bm == "exact") for c in emu.calls)
                res = B.k24_call(K._res_wrap(K._forward_fn_k24v2), mod, z, mask)
                assert (res - z - o).abs().max() < 1e-5


# --------------------------------------------------------------------------------- NKI simulator (if present)

@pytest.mark.parametrize("J", [128, 416])
@pytest.mark.parametrize("kw", [{}, {"rowtile": True, "norm": "dve"}, {"bias_exact": True, "bias_dve": 0.5}])
def test_simulator_matches_emulation(J, kw, monkeypatch):
    nki = pytest.importorskip("nki")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    from boltz_neuron.k24v2_kernel import k24v2_attention
    for kind in ("normal", "stress", "allmask"):
        q, k, v, bias, key_ok = case(J, kind=kind, seed=7)
        scale = 1.0 / math.sqrt(D)
        args = V.kernel_inputs(q, k, v, bias, key_ok, scale, exact=kw.get("bias_exact", False))
        o = nki.simulate(k24v2_attention)(*args, scale=scale, **kw)
        emu = V.emulate(*args, scale=scale, norm=kw.get("norm", "pe"), bias_exact=kw.get("bias_exact", False))
        assert torch.isfinite(o).all()
        if kind == "allmask":
            assert o.abs().max() == 0
        else:
            o4 = o.view(H, 2, J, D) if "norm" not in kw else o.view(H, 2, D, J).transpose(-1, -2)
            assert rel(o, emu) < 1e-3 and rel(o4, V.reference(q, k, v, bias, scale)) < 0.02
