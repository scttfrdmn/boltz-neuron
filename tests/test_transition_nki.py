"""SP-TRANSITION(nki): registry, flag validation, flags-off behaviour and the dispatch plumbing of
BOLTZ_NEURON_TRANSITION_NKI (#80).

CPU only, no Neuron SDK needed: the kernel is replaced by a torch emulation of its flat-tensor contract (the stock
`_noseq_transition` on reshaped inputs), and `_DEVICE_TYPES` is set to ("cpu",) so the replaced graph functions take
the kernel path on CPU. That checks the reshapes, the weights' order and the layer-tail rewrite bit-exactly, also
through torch.compile(fullgraph=True) (no graph break from the dispatch check); the kernel itself is checked against
the stock function by the simulator tests (test_transition_nki_sim.py).
"""
import math

import pytest
import torch

import boltz_neuron.patches as P
from boltz_neuron import sp_transition_nki as T
from boltz_neuron import sp_tuning

C = 128
FLAG = T.FLAG


def emulated(orig, calls):
    def pair_transition(z, ln_w, ln_b, w1, w2, w3, hidden="fused", residual=True):
        calls.append((tuple(z.shape), hidden))
        n = math.isqrt(z.shape[0])
        out = orig["_noseq_transition"](z.view(1, n, n, -1), ln_w, ln_b, w1, w2, w3)
        return out.reshape(n * n, -1)

    return {T.KERNEL: pair_transition}


def _w(g, dtype=torch.bfloat16, c=C):
    return tuple(t.to(dtype) for t in (1 + 0.1 * torch.randn(c, generator=g), 0.1 * torch.randn(c, generator=g),
                                       torch.randn(4 * c, c, generator=g) / c ** 0.5,
                                       torch.randn(4 * c, c, generator=g) / c ** 0.5,
                                       torch.randn(c, 4 * c, generator=g) / (4 * c) ** 0.5))


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    T.uninstall()
    stock = {s: getattr(P, s) for s in T._SLOTS}
    assert all(fn.__name__ == s and fn.__module__ == P.__name__ for s, fn in stock.items())
    yield stock
    T.uninstall()
    assert {s: getattr(P, s) for s in T._SLOTS} == stock


@pytest.fixture
def emu(clean, monkeypatch):
    calls = []
    monkeypatch.setattr(T, "_DEVICE_TYPES", ("cpu",))
    T.install(kernels=emulated(dict(clean), calls))
    return calls


def test_registered():
    sp_tuning.enabled()
    f = sp_tuning.FEATURES[FLAG]
    assert f.stage == "sampler-inner" and f.order == 2 and f.install is not None


def test_flag_off_installs_nothing(clean):
    installed = {"patches": []}
    for stage in sp_tuning.STAGES:
        assert FLAG not in sp_tuning.apply(installed, stage)
    assert {s: getattr(P, s) for s in T._SLOTS} == clean and T.KERNELS == {}


@pytest.mark.parametrize("value,mode", [("1", "fused"), ("on", "fused"), ("FUSED", "fused"), (" stock ", "stock")])
def test_parse(value, mode):
    assert T.parse(value) == mode


@pytest.mark.parametrize("value", ["2", "fast", "bf16", "nki"])
def test_bad_value_rejected(clean, monkeypatch, value):
    with pytest.raises(ValueError):
        T.parse(value)
    monkeypatch.setenv(FLAG, value)
    with pytest.raises(ValueError):                    # sp_tuning.apply only swallows ImportError / AttributeError
        sp_tuning.apply({"patches": []}, "sampler-inner")
    assert {s: getattr(P, s) for s in T._SLOTS} == clean
    with pytest.raises(ValueError):
        T.install(kernels={T.KERNEL: None}, hidden="bf16")


def test_flag_on_cpu_tensors_unchanged(clean, monkeypatch):
    """With the flag set the feature installs if the Neuron SDK is importable (else it is reported SKIPPED); either
    way CPU tensors take the previous path, bit for bit."""
    g = torch.Generator().manual_seed(1)
    z, w = torch.randn(1, 32, 32, C, generator=g).bfloat16(), _w(g)
    ref = P._noseq_transition(z, *w)
    monkeypatch.setenv(FLAG, "1")
    installed = {"patches": []}
    done = sp_tuning.apply(installed, "sampler-inner")
    try:
        assert torch.equal(P._noseq_transition(z, *w), ref)
        if FLAG in done:
            assert P._noseq_transition.__module__ == T.__name__ and T.KERNELS
        else:
            assert any(FLAG in p and "SKIPPED" in p for p in installed["patches"]), installed
    finally:
        T.uninstall()


@pytest.mark.parametrize("hidden", ["fused", "stock"])
def test_noseq_kernel_path_bit_exact(clean, emu, hidden):
    T._STATE["hidden"] = hidden
    g = torch.Generator().manual_seed(2)
    z, w = torch.randn(1, 48, 48, C, generator=g).bfloat16(), _w(g)
    out = P._noseq_transition(z, *w)
    assert emu == [((48 * 48, C), hidden)]
    assert torch.equal(out, clean["_noseq_transition"](z, *w))
    f = torch.compile(P._noseq_transition, backend="eager", fullgraph=True, dynamic=False)
    assert torch.equal(f(z, *w), out) and len(emu) == 2


@pytest.mark.parametrize("bad", ["fp32", "c64", "batch2", "nonsquare", "nn"])
def test_unsupported_falls_back(clean, emu, bad, capsys):
    g = torch.Generator().manual_seed(3)
    z, w = torch.randn(1, 32, 32, C, generator=g).bfloat16(), _w(g)
    if bad == "fp32":
        z, w = z.float(), tuple(t.float() for t in w)
    elif bad == "c64":
        z, w = z[..., :64].contiguous(), _w(g, c=64)
    elif bad == "batch2":
        z = torch.cat([z, z])
    elif bad == "nonsquare":
        z = z[:, :16]
    elif bad == "nn":
        z = z[:, :20, :20].contiguous()                # 400 pairs: not a multiple of 128
    out = P._noseq_transition(z, *w)
    assert emu == [] and torch.equal(out, clean["_noseq_transition"](z, *w))
    msg = capsys.readouterr().out
    assert FLAG in msg and "stock pair transition" in msg
    P._noseq_transition(z, *w)
    assert capsys.readouterr().out == ""               # printed once per reason


def test_neuron_only_by_default(clean, monkeypatch, capsys):
    calls = []
    T.install(kernels=emulated(dict(clean), calls))    # _DEVICE_TYPES = ("neuron",): CPU calls are the stock path
    g = torch.Generator().manual_seed(4)
    z, w = torch.randn(1, 32, 32, C, generator=g).bfloat16(), _w(g)
    assert torch.equal(P._noseq_transition(z, *w), clean["_noseq_transition"](z, *w)) and calls == []
    assert capsys.readouterr().out == ""               # the normal CPU path is not reported


@pytest.fixture
def layer():
    pytest.importorskip("boltz.model.layers.pairformer")
    from boltz.model.layers.pairformer import PairformerLayer
    torch.manual_seed(0)
    lay = PairformerLayer(token_s=384, token_z=C, num_heads=16, v2=True).eval()
    with torch.no_grad():
        for p in lay.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return lay.to(torch.bfloat16)


def _tail_inputs(n, seed=5):
    g = torch.Generator().manual_seed(seed)
    s = torch.randn(1, n, 384, generator=g).bfloat16()
    z = torch.randn(1, n, n, C, generator=g).bfloat16()
    mask = torch.ones(1, n).bfloat16()
    mask[:, n - 3:] = 0
    return s, z, mask


def test_layer_tail_kernel_path_bit_exact(clean, emu, layer):
    s, z, mask = _tail_inputs(32)
    with torch.inference_mode():
        ref = clean["_layer_tail"](layer, s, z, mask)
        out = P._layer_tail(layer, s, z, mask)
        assert len(emu) == 1
        f = torch.compile(P._layer_tail, backend="eager", fullgraph=True, dynamic=False)
        out2 = f(layer, s, z, mask)
    for a, b, c in zip(ref, out, out2):
        assert torch.equal(a, b) and torch.equal(a, c)


def test_tail_plus_pro_uses_the_kernel(clean, emu, layer):
    """`_tail_plus_pro` is not replaced: its global `_layer_tail` lookup picks up the kernel version (also under
    torch.compile, as the XLAYER trunk compiles it), and the result is the stock graph's."""
    assert P._tail_plus_pro.__module__ == P.__name__
    s, z, mask = _tail_inputs(32, seed=6)
    pm = (mask[0, :, None] * mask[0, None, :])[None]
    to = layer.tri_mul_out
    w_pro = (to.norm_in.weight, to.norm_in.bias, to.p_in.weight, to.g_in.weight)
    with torch.inference_mode():
        out = torch.compile(P._tail_plus_pro, backend="eager", fullgraph=True, dynamic=False)(s, z, mask, pm, layer,
                                                                                             w_pro)
        assert len(emu) == 1
        T.uninstall()
        ref = P._tail_plus_pro(s, z, mask, pm, layer, w_pro)
    for a, b in zip(ref, out):
        assert torch.equal(a, b)


def test_composes_with_trimul_nki(clean, emu, layer, monkeypatch):
    """BOLTZ_NEURON_TRIMUL_NKI's `_tail_plus_pro` (tail=stock) calls the module's `_layer_tail` too."""
    from boltz_neuron import sp_trimul_nki as TM
    from test_trimul_nki import emulated_kernels
    monkeypatch.setattr(TM, "_DEVICE_TYPES", ("cpu",))
    TM.install(kernels=emulated_kernels({s: getattr(P, s) for s in TM._SLOTS}, {}))
    try:
        s, z, mask = _tail_inputs(32, seed=7)
        pm = (mask[0, :, None] * mask[0, None, :])[None]
        to = layer.tri_mul_out
        w_pro = (to.norm_in.weight, to.norm_in.bias, to.p_in.weight, to.g_in.weight)
        with torch.inference_mode():
            out = P._tail_plus_pro(s, z, mask, pm, layer, w_pro)
            assert len(emu) == 1
            TM.uninstall()
            T.uninstall()
            ref = P._tail_plus_pro(s, z, mask, pm, layer, w_pro)
        for a, b in zip(ref, out):
            assert torch.equal(a, b)
    finally:
        TM.uninstall()


def test_install_clears_graph_caches(clean, monkeypatch):
    for c in T._CACHES:
        getattr(P, c)["sentinel"] = object()
    T.install(kernels={T.KERNEL: lambda *a, **k: None})
    assert all("sentinel" not in getattr(P, c) for c in T._CACHES)
    for c in T._CACHES:
        getattr(P, c)["sentinel"] = object()
    T.uninstall()
    assert all("sentinel" not in getattr(P, c) for c in T._CACHES)
