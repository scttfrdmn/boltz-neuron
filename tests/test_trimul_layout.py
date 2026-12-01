"""SP-TUNE(trimul-layout): the bmm-layout prologue is bit-identical to the stock glue graphs (tutorial #80).

Runs the uncompiled graph functions of patches.py on CPU (eager), stock prologue vs BOLTZ_NEURON_TRIMUL_LAYOUT=1.
"""
import importlib
import os
import sys

import pytest
import torch

pytest.importorskip("boltz.model.layers.pairformer")

import boltz_neuron.patches as P  # noqa: E402
from boltz_neuron import sp_trimul_layout as L  # noqa: E402
from boltz_neuron import sp_tuning  # noqa: E402

C = 128
NS = (32, 48, 64, 96)


@pytest.fixture(autouse=True)
def stock():
    """The stock prologue (looked up per test: other tests importlib.reload(patches), which rebinds it)."""
    L.uninstall()
    fn = P._tm_prologue
    assert fn.__name__ == "_tm_prologue"
    yield fn
    L.uninstall()
    assert P._tm_prologue is fn


def _w(*shape, g):
    return torch.randn(*shape, generator=g) / shape[-1] ** 0.5


def _tm_weights(g, dtype):
    """(ln_w, ln_b, w_p, w_g) of a prologue, (ln_w, ln_b, w_po, w_go) of an epilogue."""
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


def _pair_chain(z, mask, out_w, in_w):
    """trimul_out + trimul_in as _tm_pair_forward / _layer_pair_from_pro run them, uncompiled."""
    xn, a, b = P._tm_prologue(z, mask, *out_w[0])
    o = torch.bmm(a, b.transpose(1, 2))
    z2, xn2, a2, b2 = P._tm_mid(o, xn, *out_w[1], z, mask, *in_w[0])
    o2 = torch.bmm(a2.transpose(1, 2), b2)
    return P._tm_epilogue_res(o2, xn2, *in_w[1], z2)


def _install_via_registry(monkeypatch):
    monkeypatch.setenv("BOLTZ_NEURON_TRIMUL_LAYOUT", "1")
    installed = {"patches": []}
    assert sp_tuning.apply(installed, "sampler-inner") == ["BOLTZ_NEURON_TRIMUL_LAYOUT"]
    assert P._tm_prologue is L.tm_prologue_bmm_layout
    return installed


@pytest.mark.parametrize("n", NS)
def test_prologue_bit_exact_fp32(n, stock):
    g, z, mask = _inputs(n, torch.float32)
    w, _ = _tm_weights(g, torch.float32)
    old, new = stock(z, mask, *w), L.tm_prologue_bmm_layout(z, mask, *w)
    for o, x in zip(old, new):
        assert o.shape == x.shape and o.dtype == x.dtype
        assert torch.equal(o, x)
    assert new[1].is_contiguous() and new[2].is_contiguous()


@pytest.mark.parametrize("n", NS)
def test_prologue_bf16(n, stock):
    """bf16: same dot products and elementwise order; bit-identical on the CPUs we ran (arm64 / Accelerate).
    A BLAS that blocks the 128-deep reduction differently by output layout could differ in the last bit only."""
    g, z, mask = _inputs(n, torch.bfloat16)
    w, _ = _tm_weights(g, torch.bfloat16)
    old, new = stock(z, mask, *w), L.tm_prologue_bmm_layout(z, mask, *w)
    for o, x in zip(old, new):
        assert o.dtype == x.dtype == torch.bfloat16
        torch.testing.assert_close(x, o, rtol=2 ** -7, atol=1e-6)  # <= 1 bf16 ulp


def test_traced_prologue_has_no_permute_or_copy(stock):
    from torch.fx.experimental.proxy_tensor import make_fx

    g, z, mask = _inputs(32, torch.float32)
    w, _ = _tm_weights(g, torch.float32)

    def ops(fn):
        gm = make_fx(fn)(z, mask, *w)
        return [str(nd.target) for nd in gm.graph.nodes if nd.op == "call_function"]

    copies = ("aten.permute", "aten.clone", "aten._to_copy", "aten.copy_", "aten.contiguous")
    old = ops(stock)
    assert any(o.startswith("aten.permute") for o in old) and sum(o.startswith("aten.clone") for o in old) == 2
    new = ops(L.tm_prologue_bmm_layout)
    assert not [o for o in new if o.startswith(copies)], new
    assert sum(o.startswith("aten.bmm") for o in new) == 4


@pytest.mark.parametrize("n", (32, 64, 96))
def test_pair_chain_bit_exact_when_installed(n, monkeypatch):
    g, z, mask = _inputs(n, torch.float32)
    out_w, in_w = _tm_weights(g, torch.float32), _tm_weights(g, torch.float32)
    ref = _pair_chain(z, mask, out_w, in_w)
    _install_via_registry(monkeypatch)
    assert torch.equal(_pair_chain(z, mask, out_w, in_w), ref)


def test_pair_chain_matches_stock_modules():
    """Sanity: the split chain is the stock TriangleMultiplication{Out,In}going math (fp32, reduction order differs)."""
    from boltz.model.layers.triangular_mult import TriangleMultiplicationIncoming, TriangleMultiplicationOutgoing

    g, z, mask = _inputs(48, torch.float32)
    to, ti = TriangleMultiplicationOutgoing(C).eval(), TriangleMultiplicationIncoming(C).eval()
    with torch.no_grad():
        for m in (to, ti):
            for p in m.parameters():
                p.copy_(torch.randn(p.shape, generator=g) / (p.shape[-1] ** 0.5 if p.dim() > 1 else 10.0) + (p.dim() == 1))
        stock = z + to(z, mask)
        stock = stock + ti(stock, mask)
        L.install()
        W = lambda m: ((m.norm_in.weight, m.norm_in.bias, m.p_in.weight, m.g_in.weight),
                       (m.norm_out.weight, m.norm_out.bias, m.p_out.weight, m.g_out.weight))
        split = _pair_chain(z, mask, W(to), W(ti))
    torch.testing.assert_close(split, stock, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("n", (32, 64))
def test_tail_plus_pro_bit_exact(n, monkeypatch):
    """XLAYER graph: layer tail + the next layer's prologue."""
    from boltz.model.layers.pairformer import PairformerLayer

    g, z, mask2 = _inputs(n, torch.float32)
    torch.manual_seed(n)
    lay = PairformerLayer(token_s=64, token_z=C, num_heads=4, v2=True).eval()
    s = torch.randn(1, n, 64, generator=g)
    smask = mask2[0, 0].clone()[None]  # token mask (row 0 is a real token)
    w_pro, _ = _tm_weights(g, torch.float32)
    with torch.no_grad():
        ref = P._tail_plus_pro(s, z, smask, mask2, lay, w_pro)
        _install_via_registry(monkeypatch)
        new = P._tail_plus_pro(s, z, smask, mask2, lay, w_pro)
    for r, x in zip(ref, new):
        assert torch.equal(r, x)


def test_msa_mtr_opm_pro_bit_exact(monkeypatch):
    """MSA_FUSE graph: MSA transition + outer product mean + the pair stack's prologue."""
    n, S, cm, ch = 32, 8, 64, 32
    g, z, pm = _inputs(n, torch.float32)
    m = torch.randn(1, S, n, cm, generator=g)
    msa_mask = (torch.rand(1, S, n, generator=g) > 0.2).float()
    tr = (1 + 0.1 * torch.randn(cm, generator=g), 0.1 * torch.randn(cm, generator=g),
          _w(4 * cm, cm, g=g), _w(4 * cm, cm, g=g), _w(cm, 4 * cm, g=g))
    opm = (1 + 0.1 * torch.randn(cm, generator=g), 0.1 * torch.randn(cm, generator=g), _w(ch, cm, g=g), _w(ch, cm, g=g),
           _w(C, ch * ch, g=g), 0.1 * torch.randn(C, generator=g))
    w_pro, _ = _tm_weights(g, torch.float32)
    ref = P._msa_mtr_opm_pro(m, z, msa_mask, pm, *tr, *opm, *w_pro)
    _install_via_registry(monkeypatch)
    new = P._msa_mtr_opm_pro(m, z, msa_mask, pm, *tr, *opm, *w_pro)
    for r, x in zip(ref, new):
        assert torch.equal(r, x)


def test_flag_off_installs_nothing(monkeypatch, stock):
    monkeypatch.delenv("BOLTZ_NEURON_TRIMUL_LAYOUT", raising=False)
    installed = {"patches": []}
    for stage in sp_tuning.STAGES:
        assert "BOLTZ_NEURON_TRIMUL_LAYOUT" not in sp_tuning.apply(installed, stage)
    assert P._tm_prologue is stock


def test_install_patches_every_loaded_copy_and_drops_compiled_graphs(monkeypatch):
    """The preamble imports patches.py as top-level `patches`: a second module copy."""
    here = os.path.join(os.path.dirname(P.__file__))
    monkeypatch.syspath_prepend(here)
    monkeypatch.delitem(sys.modules, "patches", raising=False)
    top = importlib.import_module("patches")
    try:
        assert top is not P
        top._TM_COMPILED["stale"] = object()
        installed = _install_via_registry(monkeypatch)
        assert top._tm_prologue is L.tm_prologue_bmm_layout
        assert top._TM_COMPILED == {}
        assert "2 patches module(s)" in installed["patches"][0]
        L.uninstall()
        assert top._tm_prologue is not L.tm_prologue_bmm_layout and top._tm_prologue.__name__ == "_tm_prologue"
    finally:
        sys.modules.pop("patches", None)
