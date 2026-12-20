"""SP-TUNE(trimul-nki): registry, flags-off behaviour and the dispatch plumbing of BOLTZ_NEURON_TRIMUL_NKI (#80).

CPU only, no Neuron SDK needed: the kernels are replaced by a torch emulation of their flat-tensor contract (the
stock graph functions on reshaped inputs), and `_DEVICE_TYPES` is set to ("cpu",) so the replaced graph functions
take the kernel path on CPU. That checks the reshapes, views and argument order around the kernels bit-exactly;
the kernels themselves are checked against the stock functions by the simulator tests (test_trimul_nki_sim.py).
"""
import importlib
import math
import os
import sys

import pytest
import torch

pytest.importorskip("boltz.model.layers.pairformer")

import boltz_neuron.patches as P  # noqa: E402
from boltz_neuron import sp_trimul_layout as L  # noqa: E402
from boltz_neuron import sp_trimul_nki as T  # noqa: E402
from boltz_neuron import sp_tuning  # noqa: E402

C = 128
FLAG = "BOLTZ_NEURON_TRIMUL_NKI"


def _w(*shape, g):
    return torch.randn(*shape, generator=g) / shape[-1] ** 0.5


def _tm_weights(g, dtype):
    pro = (1 + 0.1 * torch.randn(C, generator=g), 0.1 * torch.randn(C, generator=g), _w(2 * C, C, g=g), _w(2 * C, C, g=g))
    epi = (1 + 0.1 * torch.randn(C, generator=g), 0.1 * torch.randn(C, generator=g), _w(C, C, g=g), _w(C, C, g=g))
    return tuple(t.to(dtype) for t in pro), tuple(t.to(dtype) for t in epi)


def _inputs(n, dtype, seed=0, pad=3):
    g = torch.Generator().manual_seed(seed + n)
    z = torch.randn(1, n, n, C, generator=g).to(dtype)
    tok = torch.ones(n)
    tok[n - pad:] = 0
    mask = (tok[:, None] * tok[None, :])[None].to(dtype)
    return g, z, mask


def emulated_kernels(orig, calls):
    """The kernels' flat contract (x [NN, C], mask [NN], o/a/b [D, NN]) computed by the stock graph functions."""

    def sq(t2):
        n = math.isqrt(t2.shape[-1] if t2.dim() == 1 else t2.shape[0])
        return n

    def pro(x, mask, ln_w, ln_b, w_p, w_g, emit_xn=True):
        calls["trimul_prologue"] = calls.get("trimul_prologue", 0) + 1
        n = sq(x)
        xn, a, b = orig["_tm_prologue"](x.view(1, n, n, -1), mask.view(1, n, n), ln_w, ln_b, w_p, w_g)
        return xn.reshape(n * n, -1), a.reshape(a.shape[0], -1), b.reshape(b.shape[0], -1)

    def epi(o, xn, ln_w, ln_b, w_po, w_go, res=None, ln_in_w=None, ln_in_b=None):
        calls["trimul_epilogue"] = calls.get("trimul_epilogue", 0) + 1
        n = sq(xn)
        o3, xn4 = o.view(o.shape[0], n, n), xn.view(1, n, n, -1)
        z = orig["_tm_epilogue"](o3, xn4, ln_w, ln_b, w_po, w_go)
        if res is not None:   # as stock _tm_epilogue_res (whose _tm_epilogue is a global lookup)
            z = res.view(1, n, n, -1) + z
        return z.reshape(n * n, -1)

    def mid(o, xn, ln_w, ln_b, w_po, w_go, res, mask, ln_w2, ln_b2, w_p2, w_g2, emit_xn=True):
        calls["trimul_mid"] = calls.get("trimul_mid", 0) + 1
        n = sq(xn)
        z = res.view(1, n, n, -1) + orig["_tm_epilogue"](o.view(o.shape[0], n, n), xn.view(1, n, n, -1), ln_w, ln_b,
                                                         w_po, w_go)   # _tm_mid without its global lookups
        xn2, a2, b2 = orig["_tm_prologue"](z, mask.view(1, n, n), ln_w2, ln_b2, w_p2, w_g2)
        return z.reshape(n * n, -1), xn2.reshape(n * n, -1), a2.reshape(a2.shape[0], -1), b2.reshape(b2.shape[0], -1)

    return {"trimul_prologue": pro, "trimul_epilogue": epi, "trimul_mid": mid}


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    monkeypatch.delenv("BOLTZ_NEURON_TRIMUL_LAYOUT", raising=False)
    T.uninstall()
    L.uninstall()
    stock = {s: getattr(P, s) for s in T._SLOTS}
    assert all(fn.__name__ == s for s, fn in stock.items())
    yield stock
    T.uninstall()
    L.uninstall()
    assert {s: getattr(P, s) for s in T._SLOTS} == stock


@pytest.fixture
def emulated(clean, monkeypatch):
    """Installed with the torch emulation; kernel path taken for CPU tensors."""
    calls = {}
    monkeypatch.setattr(T, "_DEVICE_TYPES", ("cpu",))
    T.install(kernels=emulated_kernels(dict(clean), calls))
    return calls


def _pair_chain(z, mask, out_w, in_w):
    """trimul_out + trimul_in as _tm_pair_forward / _layer_pair_from_pro run them, uncompiled."""
    xn, a, b = P._tm_prologue(z, mask, *out_w[0])
    o = torch.bmm(a, b.transpose(1, 2))
    z2, xn2, a2, b2 = P._tm_mid(o, xn, *out_w[1], z, mask, *in_w[0])
    o2 = torch.bmm(a2.transpose(1, 2), b2)
    return P._tm_epilogue_res(o2, xn2, *in_w[1], z2)


def test_registered():
    sp_tuning.enabled()
    f = sp_tuning.FEATURES[FLAG]
    assert f.stage == "sampler-inner" and f.order == 1 and f.install is not None
    order = [x.env for x in sorted(sp_tuning.FEATURES.values(), key=lambda f: f.order) if x.stage == "sampler-inner"]
    assert order.index("BOLTZ_NEURON_TRIMUL_LAYOUT") < order.index(FLAG)


def test_flag_off_installs_nothing(clean):
    installed = {"patches": []}
    for stage in sp_tuning.STAGES:
        assert FLAG not in sp_tuning.apply(installed, stage)
    assert {s: getattr(P, s) for s in T._SLOTS} == clean
    assert T.KERNELS == {}


def test_flag_on_cpu_tensors_unchanged(clean, monkeypatch):
    """With the flag set the feature installs if the Neuron SDK is importable (else it is reported SKIPPED and
    nothing changes); either way CPU tensors take the previous path, bit for bit."""
    g, z, mask = _inputs(32, torch.bfloat16)
    out_w, in_w = _tm_weights(g, torch.bfloat16), _tm_weights(g, torch.bfloat16)
    ref = _pair_chain(z, mask, out_w, in_w)
    monkeypatch.setenv(FLAG, "1")
    installed = {"patches": []}
    done = sp_tuning.apply(installed, "sampler-inner")
    try:
        import torch_neuronx  # noqa: F401
        import nki  # noqa: F401
        have_sdk = True
    except Exception:
        have_sdk = False
    if have_sdk:
        assert done == [FLAG] and P._tm_mid.__module__ == T.__name__
    else:
        assert done == [] and installed["patches"][0].startswith(f"{FLAG} SKIPPED")
        assert {s: getattr(P, s) for s in T._SLOTS} == clean
    assert torch.equal(_pair_chain(z, mask, out_w, in_w), ref)


def _calls(mid, pro, epi, n_mid):
    """Kernel calls expected for `pro` prologues, `epi` epilogues and `n_mid` _tm_mid calls in the given mid mode."""
    out = ({"trimul_prologue": pro, "trimul_epilogue": epi, "trimul_mid": n_mid} if mid == "fused" else
           {"trimul_prologue": pro + n_mid, "trimul_epilogue": epi + n_mid})
    return {k: v for k, v in out.items() if v}


@pytest.mark.parametrize("mid", T.MID_MODES)
@pytest.mark.parametrize("n", (32, 48, 64))
def test_kernel_path_plumbing_bit_exact(n, mid, clean, monkeypatch):
    """Prologue, _tm_mid and epilogue_res through the kernel contract == the stock functions (bf16)."""
    emulated = {}
    monkeypatch.setattr(T, "_DEVICE_TYPES", ("cpu",))
    T.install(kernels=emulated_kernels(dict(clean), emulated), mid=mid)
    g, z, mask = _inputs(n, torch.bfloat16)
    out_w, in_w = _tm_weights(g, torch.bfloat16), _tm_weights(g, torch.bfloat16)
    stock = dict(clean)  # stock _tm_mid/_tm_epilogue_res resolve _tm_prologue/_tm_epilogue as globals: compose them
    xn, a, b = stock["_tm_prologue"](z, mask, *out_w[0])
    o = torch.bmm(a, b.transpose(1, 2))
    ref_epi = stock["_tm_epilogue"](o, xn, *out_w[1])
    z2 = ref_res = z + ref_epi
    ref_mid = (z2, *stock["_tm_prologue"](z2, mask, *in_w[0]))
    emulated.clear()
    for r, x in zip((xn, a, b), P._tm_prologue(z, mask, *out_w[0])):
        assert r.shape == x.shape and r.dtype == x.dtype and torch.equal(r, x)
    for r, x in zip(ref_mid, P._tm_mid(o, xn, *out_w[1], z, mask, *in_w[0])):
        assert r.shape == x.shape and torch.equal(r, x)
    assert torch.equal(P._tm_epilogue(o, xn, *out_w[1]), ref_epi)
    assert torch.equal(P._tm_epilogue_res(o, xn, *out_w[1], z), ref_res)
    assert emulated == _calls(mid, pro=1, epi=2, n_mid=1)


@pytest.mark.parametrize("mid", T.MID_MODES)
def test_pair_chain_via_kernels_bit_exact(mid, clean, monkeypatch):
    g, z, mask = _inputs(64, torch.bfloat16)
    out_w, in_w = _tm_weights(g, torch.bfloat16), _tm_weights(g, torch.bfloat16)
    ref = _pair_chain(z, mask, out_w, in_w)
    calls = {}
    monkeypatch.setattr(T, "_DEVICE_TYPES", ("cpu",))
    T.install(kernels=emulated_kernels(dict(clean), calls), mid=mid)
    assert torch.equal(_pair_chain(z, mask, out_w, in_w), ref)
    assert calls == _calls(mid, pro=1, epi=1, n_mid=1)


@pytest.mark.parametrize("value, mid", (("1", "split"), ("split", "split"), ("fused", "fused"), ("FUSED", "fused")))
def test_flag_value_selects_mid_mode(value, mid, clean, monkeypatch):
    calls = {}
    monkeypatch.setattr(T, "_nki_kernels", lambda lnc: emulated_kernels(dict(clean), calls))
    monkeypatch.setattr(T, "_DEVICE_TYPES", ("cpu",))
    monkeypatch.setenv(FLAG, value)
    installed = {"patches": []}
    assert sp_tuning.apply(installed, "sampler-inner") == [FLAG]
    assert f"_tm_mid {mid};" in installed["patches"][0]
    g, z, mask = _inputs(32, torch.bfloat16)
    out_w, in_w = _tm_weights(g, torch.bfloat16), _tm_weights(g, torch.bfloat16)
    xn, a, b = P._tm_prologue(z, mask, *out_w[0])
    P._tm_mid(torch.bmm(a, b.transpose(1, 2)), xn, *out_w[1], z, mask, *in_w[0])
    assert calls == _calls(mid, pro=1, epi=0, n_mid=1)
    with pytest.raises(ValueError):
        T.make_slots(dict(clean), mid="other")


def test_unsupported_falls_back(clean, emulated):
    """fp32, c != 128, batch 2, N*N % 128 != 0: the stock functions run, the kernels are not called."""
    g, z, mask = _inputs(32, torch.float32)
    w, e = _tm_weights(g, torch.float32)
    assert all(torch.equal(r, x) for r, x in zip(P._tm_prologue(z, mask, *w), clean["_tm_prologue"](z, mask, *w)))
    zb, mb = z.bfloat16(), mask.bfloat16()
    wb = tuple(t.bfloat16() for t in w)
    z2, m2 = torch.cat([zb, zb]), torch.cat([mb, mb])                     # batch 2
    assert all(torch.equal(r, x) for r, x in zip(P._tm_prologue(z2, m2, *wb), clean["_tm_prologue"](z2, m2, *wb)))
    _, z3, m3 = _inputs(36, torch.bfloat16)                                # 36 * 36 = 1296, not a multiple of 128
    assert all(torch.equal(r, x) for r, x in zip(P._tm_prologue(z3, m3, *wb), clean["_tm_prologue"](z3, m3, *wb)))
    c = 64                                                                 # c_z != 128
    g4 = torch.Generator().manual_seed(4)
    z4 = torch.randn(1, 32, 32, c, generator=g4).bfloat16()
    w4 = (torch.ones(c).bfloat16(), torch.zeros(c).bfloat16(), _w(2 * c, c, g=g4).bfloat16(), _w(2 * c, c, g=g4).bfloat16())
    assert all(torch.equal(r, x) for r, x in zip(P._tm_prologue(z4, mb, *w4), clean["_tm_prologue"](z4, mb, *w4)))
    assert emulated == {}


def _tail_case(n):
    from boltz.model.layers.pairformer import PairformerLayer

    g, z, mask2 = _inputs(n, torch.float32)
    torch.manual_seed(n)
    lay = PairformerLayer(token_s=64, token_z=C, num_heads=4, v2=True).eval().bfloat16()
    s = torch.randn(1, n, 64, generator=g).bfloat16()
    zb, mb = z.bfloat16(), mask2.bfloat16()
    smask = mb[0, 0].clone()[None]
    w_pro, _ = _tm_weights(g, torch.bfloat16)
    return s, zb, smask, mb, lay, w_pro


@pytest.mark.parametrize("tail,calls", (("stock", {}), ("nki", {"trimul_prologue": 1})))
@pytest.mark.parametrize("n", (32, 64))
def test_tail_plus_pro_prologue_by_tail_mode(n, tail, calls, clean, monkeypatch):
    """tail=stock (default): `_tail_plus_pro` keeps the replaced prologue inside its graph (device: the NKI prologue
    there made the graph 4.4 ms slower at N = 960); tail=nki: the kernel prologue. Same values either way."""
    seen = {}
    monkeypatch.setattr(T, "_DEVICE_TYPES", ("cpu",))
    stock_tpp = P._tail_plus_pro
    T.install(kernels=emulated_kernels(dict(clean), seen), tail=tail)
    assert (P._tail_plus_pro is stock_tpp) == (tail == "nki")
    args = _tail_case(n)
    with torch.no_grad():
        new = P._tail_plus_pro(*args)
        T.uninstall()
        assert P._tail_plus_pro is stock_tpp
        ref = P._tail_plus_pro(*args)
    for r, x in zip(ref, new):
        assert torch.equal(r, x)
    assert seen == calls


def _msa_case(n):
    from boltz.model.modules.trunkv2 import MSALayer

    g, z, mask2 = _inputs(n, torch.float32)
    torch.manual_seed(n)
    lay = MSALayer(64, C, 0.0, 0.0).eval().bfloat16()
    s_msa = 3
    m = torch.randn(1, s_msa, n, 64, generator=g).bfloat16()
    msa_mask = torch.ones(1, s_msa, n).bfloat16()
    tr, op, to = lay.msa_transition, lay.outer_product_mean, lay.pairformer_layer.tri_mul_out
    return (m, z.bfloat16(), msa_mask, mask2.bfloat16(), tr.norm.weight, tr.norm.bias, tr.fc1.weight,
            tr.fc2.weight, tr.fc3.weight, op.norm.weight, op.norm.bias, op.proj_a.weight, op.proj_b.weight,
            op.proj_o.weight, op.proj_o.bias, to.norm_in.weight, to.norm_in.bias, to.p_in.weight, to.g_in.weight)


@pytest.mark.parametrize("msa,calls", (("stock", {}), ("nki", {"trimul_prologue": 1})))
@pytest.mark.parametrize("n", (32, 64))
def test_msa_graph_prologue_by_msa_mode(n, msa, calls, clean, monkeypatch):
    """msa=stock (default): `_msa_mtr_opm_pro` keeps the replaced prologue (window 11: the NKI prologue inside made the
    graph 18 ms slower per call at T1061) through the same code object; msa=nki: the kernel prologue. Same values."""
    seen = {}
    monkeypatch.setattr(T, "_DEVICE_TYPES", ("cpu",))
    stock_msa = P._msa_mtr_opm_pro
    T.install(kernels=emulated_kernels(dict(clean), seen), msa=msa)
    if msa == "stock":
        assert P._msa_mtr_opm_pro is not stock_msa and P._msa_mtr_opm_pro.__wrapped__ is stock_msa
        assert P._msa_mtr_opm_pro.__code__ is stock_msa.__code__            # stock's graph and source locations
        assert P._msa_mtr_opm_pro.__globals__["_tm_prologue"] is clean["_tm_prologue"]
    else:
        assert P._msa_mtr_opm_pro is stock_msa
    args = _msa_case(n)
    with torch.no_grad():
        new = P._msa_mtr_opm_pro(*args)
        T.uninstall()
        assert P._msa_mtr_opm_pro is stock_msa
        ref = P._msa_mtr_opm_pro(*args)
    for r, x in zip(ref, new):
        assert torch.equal(r, x)
    assert seen == calls


@pytest.mark.parametrize("env,mode", ((None, "stock"), ("nki", "nki"), ("stock", "stock")))
def test_msa_env_selects_mode(env, mode, clean, monkeypatch):
    monkeypatch.setattr(T, "_nki_kernels", lambda lnc: emulated_kernels(dict(clean), {}))
    monkeypatch.setenv(FLAG, "1")
    if env is None:
        monkeypatch.delenv("BOLTZ_NEURON_TRIMUL_NKI_MSA", raising=False)
    else:
        monkeypatch.setenv("BOLTZ_NEURON_TRIMUL_NKI_MSA", env)
    installed = {"patches": []}
    sp_tuning.apply(installed, "sampler-inner")
    assert f"_msa_mtr_opm_pro prologue {mode};" in installed["patches"][0]
    assert ("_msa_mtr_opm_pro" in P._sp_trimul_nki_orig) == (mode == "stock")
    T.uninstall()


def test_msa_mode_invalid(clean):
    with pytest.raises(ValueError):
        T.install(kernels=emulated_kernels(dict(clean), {}), msa="split")
    assert T.KERNELS == {} and P._msa_mtr_opm_pro.__module__ == P.__name__


def test_tail_mode_default_is_stock_and_kernels_still_run_elsewhere(clean, emulated):
    """Default install: the XLAYER tail graph uses the previous prologue; `_tm_prologue` / `_tm_mid` use the kernels."""
    assert P._tail_plus_pro.__module__ == T.__name__
    with torch.no_grad():
        P._tail_plus_pro(*_tail_case(32))
    assert emulated == {}
    g, z, mask = _inputs(32, torch.bfloat16)
    w, _ = _tm_weights(g, torch.bfloat16)
    P._tm_prologue(z, mask, *w)
    assert emulated == {"trimul_prologue": 1}


@pytest.mark.parametrize("env,mode", ((None, "stock"), ("stock", "stock"), ("nki", "nki"), ("NKI", "nki")))
def test_tail_env_selects_mode(env, mode, clean, monkeypatch):
    monkeypatch.setattr(T, "_nki_kernels", lambda lnc: emulated_kernels(dict(clean), {}))
    monkeypatch.setenv(FLAG, "fused")
    if env is None:
        monkeypatch.delenv("BOLTZ_NEURON_TRIMUL_NKI_TAIL", raising=False)
    else:
        monkeypatch.setenv("BOLTZ_NEURON_TRIMUL_NKI_TAIL", env)
    installed = {"patches": []}
    assert sp_tuning.apply(installed, "sampler-inner") == [FLAG]
    assert f"_tail_plus_pro prologue {mode};" in installed["patches"][0]
    assert ("_tail_plus_pro" in P._sp_trimul_nki_orig) == (mode == "stock")


def test_tail_mode_invalid(clean):
    with pytest.raises(ValueError):
        T.install(kernels=emulated_kernels(dict(clean), {}), tail="split")
    assert T.KERNELS == {} and P._tail_plus_pro.__module__ == P.__name__


def test_with_trimul_layout_wraps_its_prologue(clean, monkeypatch):
    """Both flags: layout installs first (order 0); the NKI slots fall back to the bmm-layout prologue."""
    monkeypatch.setattr(T, "_nki_kernels", lambda lnc: emulated_kernels(dict(clean), {}))
    monkeypatch.setenv("BOLTZ_NEURON_TRIMUL_LAYOUT", "1")
    monkeypatch.setenv(FLAG, "1")
    installed = {"patches": []}
    assert sp_tuning.apply(installed, "sampler-inner") == ["BOLTZ_NEURON_TRIMUL_LAYOUT", FLAG]
    assert P._sp_trimul_nki_orig["_tm_prologue"] is L.tm_prologue_bmm_layout
    g, z, mask = _inputs(32, torch.bfloat16)
    w, _ = _tm_weights(g, torch.bfloat16)
    for r, x in zip(P._tm_prologue(z, mask, *w), L.tm_prologue_bmm_layout(z, mask, *w)):  # CPU: the fallback
        assert torch.equal(r, x)
    T.uninstall()
    assert P._tm_prologue is L.tm_prologue_bmm_layout


def test_install_patches_every_loaded_copy_and_drops_compiled_graphs(clean, monkeypatch):
    """The preamble imports patches.py as top-level `patches`: a second module copy."""
    here = os.path.join(os.path.dirname(P.__file__))
    monkeypatch.syspath_prepend(here)
    monkeypatch.delitem(sys.modules, "patches", raising=False)
    top = importlib.import_module("patches")
    try:
        assert top is not P
        top._TM_COMPILED["stale"] = object()
        top._XLAYER_COMPILED["stale"] = object()
        assert T.install(kernels=emulated_kernels(dict(clean), {})) == 2
        for mod in (top, P):
            assert all(getattr(mod, s).__module__ == T.__name__ for s in T._SLOTS + ("_tail_plus_pro",))
        assert top._TM_COMPILED == {} and top._XLAYER_COMPILED == {}
        T.uninstall()
        assert all(getattr(top, s).__name__ == s and getattr(top, s).__module__ == "patches"
                   for s in T._SLOTS + ("_tail_plus_pro",))
    finally:
        sys.modules.pop("patches", None)


@pytest.mark.parametrize("env,rstd", ((None, "act"), ("act", "act"), ("DVE", "dve")))
def test_rstd_env_reaches_every_kernel(env, rstd, clean, monkeypatch):
    """BOLTZ_NEURON_TRIMUL_NKI_RSTD: "act" (default) calls the kernels exactly as before (no rstd kwarg); "dve"
    passes rstd="dve" to all three."""
    seen = {}

    def kernels(lnc):
        def k(name):
            def f(*a, **kw):
                seen[name] = kw.get("rstd")
                return None
            return f
        return {n: k(n) for n in ("trimul_prologue", "trimul_epilogue", "trimul_mid")}

    monkeypatch.setattr(T, "_nki_kernels", kernels)
    monkeypatch.setenv(FLAG, "1")
    if env is None:
        monkeypatch.delenv("BOLTZ_NEURON_TRIMUL_NKI_RSTD", raising=False)
    else:
        monkeypatch.setenv("BOLTZ_NEURON_TRIMUL_NKI_RSTD", env)
    installed = {"patches": []}
    sp_tuning.apply(installed, "sampler-inner")
    assert f"LayerNorm rstd {rstd};" in installed["patches"][0]
    for name in ("trimul_prologue", "trimul_epilogue", "trimul_mid"):
        T.KERNELS[name]()
    assert seen == {n: (None if rstd == "act" else rstd) for n in ("trimul_prologue", "trimul_epilogue", "trimul_mid")}
    T.uninstall()


def test_rstd_mode_invalid(clean):
    with pytest.raises(ValueError, match="rstd"):
        T.install(kernels=emulated_kernels(dict(clean), {}), rstd="gps")
