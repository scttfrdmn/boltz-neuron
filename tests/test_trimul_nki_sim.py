"""SP-TUNE(trimul-nki): the NKI kernels in the NKI CPU simulator against the stock graph functions (#80).

Needs the Neuron SDK's `nki` package (skipped in CI). Runs on any x86 host with the SDK, no device:
    NEURON_PLATFORM_TARGET_OVERRIDE=trn2 NEURON_LOGICAL_NC_CONFIG=2 python -m pytest -q -s tests/test_trimul_nki_sim.py
Inputs and weights are bf16 (as the port's trunk); the stock functions run on CPU in bf16, and once more in fp32 from
the same bf16 inputs as the accuracy reference. The kernels may differ from the bf16 stock only by fp32 summation
order: single bf16 ulps in a small fraction of elements, and the same error against fp32.
"""
import os

import pytest
import torch

nki = pytest.importorskip("nki")
pytest.importorskip("boltz.model.layers.pairformer")

import boltz_neuron.patches as P  # noqa: E402
from boltz_neuron import sp_trimul_nki as T  # noqa: E402
from boltz_neuron import trimul_nki_kernels as K  # noqa: E402

C = 128
NAMES = ("trimul_prologue", "trimul_epilogue", "trimul_mid")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")


def sim(name):
    return nki.simulate(getattr(K, name))


def _w(*shape, g):
    return torch.randn(*shape, generator=g) / shape[-1] ** 0.5


def _weights(g):
    pro = (1 + 0.1 * torch.randn(C, generator=g), 0.1 * torch.randn(C, generator=g), _w(2 * C, C, g=g), _w(2 * C, C, g=g))
    epi = (1 + 0.1 * torch.randn(C, generator=g), 0.1 * torch.randn(C, generator=g), _w(C, C, g=g), _w(C, C, g=g))
    return tuple(t.bfloat16() for t in pro), tuple(t.bfloat16() for t in epi)


def _inputs(n, seed=0, pad=3):
    g = torch.Generator().manual_seed(seed + n)
    z = torch.randn(1, n, n, C, generator=g).bfloat16()
    tok = torch.ones(n)
    tok[n - pad:] = 0
    mask = (tok[:, None] * tok[None, :])[None].bfloat16()
    return g, z, mask


def f32(ts):
    return tuple(t.float() for t in ts)


def _t(x):
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(x.astype("float32"))


def check(tag, out, ref, ref32, max_rel=5e-4, max_frac=5e-3, max_ulps=2):
    """out ~ ref (bf16 stock) up to fp32 summation order; error vs ref32 no worse than the stock's."""
    out, ref, ref32 = _t(out).float().reshape(ref.shape), ref.float(), ref32.float()
    d = out - ref
    rel = float(d.norm() / ref.norm())
    frac = float((d != 0).float().mean())
    ulp = 2.0 ** (torch.floor(torch.log2(ref.abs().max())) - 7)            # one bf16 ulp at the largest |ref|
    rel32, stock32 = float((out - ref32).norm() / ref32.norm()), float((ref - ref32).norm() / ref32.norm())
    print(f"{tag}: max-abs {float(d.abs().max()):.2e}, rel-L2 {rel:.2e}, mismatched {frac:.2e} | rel-L2 vs fp32 "
          f"{rel32:.3e} (stock bf16 {stock32:.3e})")
    assert float(d.abs().max()) <= max_ulps * float(ulp), tag
    assert rel <= max_rel and frac <= max_frac, tag
    assert rel32 <= stock32 * 1.05 + 1e-6, tag


@pytest.mark.parametrize("n", (32, 48, 64, 128))  # 48: a 256-pair tail chunk, 5 chunks over 2 programs
def test_prologue(n):
    g, z, mask = _inputs(n)
    w, _ = _weights(g)
    out = sim("trimul_prologue")(z.reshape(n * n, C), mask.reshape(-1), *w)
    ref, ref32 = P._tm_prologue(z, mask, *w), P._tm_prologue(z.float(), mask.float(), *f32(w))
    for nm, o, r, r32 in zip(("xn", "a", "b"), out, ref, ref32):
        check(f"prologue N={n} {nm}", o, r, r32)


def test_prologue_without_xn():
    n = 32
    g, z, mask = _inputs(n)
    w, _ = _weights(g)
    a, b = sim("trimul_prologue")(z.reshape(n * n, C), mask.reshape(-1), *w, emit_xn=False)
    a2, b2 = sim("trimul_prologue")(z.reshape(n * n, C), mask.reshape(-1), *w)[1:]
    assert torch.equal(_t(a), _t(a2)) and torch.equal(_t(b), _t(b2))


@pytest.mark.parametrize("n", (32, 48, 64, 128))
def test_epilogue_and_mid(n):
    g, z, mask = _inputs(n, seed=100)
    (pro1, epi1), (pro2, _) = _weights(g), _weights(g)
    xn, a, b = P._tm_prologue(z, mask, *pro1)
    o = torch.bmm(a, b.transpose(1, 2))
    NN = n * n
    o2, xn2 = o.reshape(C, NN), xn.reshape(NN, C)
    out = sim("trimul_epilogue")(o2, xn2, *epi1)
    check(f"epilogue N={n}", out, P._tm_epilogue(o, xn, *epi1), P._tm_epilogue(o.float(), xn.float(), *f32(epi1)))
    ref = P._tm_epilogue_res(o, xn, *epi1, z)
    ref32 = P._tm_epilogue_res(o.float(), xn.float(), *f32(epi1), z.float())
    check(f"epilogue_res N={n}", sim("trimul_epilogue")(o2, xn2, *epi1, res=z.reshape(NN, C)), ref, ref32)
    # gate LayerNorm recomputed from x (= res) instead of reading xn
    out = sim("trimul_epilogue")(o2, z.reshape(NN, C), *epi1, res=z.reshape(NN, C), ln_in_w=pro1[0], ln_in_b=pro1[1])
    check(f"epilogue_res recompute-LN N={n}", out, ref, ref32)
    outs = sim("trimul_mid")(o2, xn2, *epi1, z.reshape(NN, C), mask.reshape(-1), *pro2)
    refs = P._tm_mid(o, xn, *epi1, z, mask, *pro2)
    refs32 = P._tm_mid(o.float(), xn.float(), *f32(epi1), z.float(), mask.float(), *f32(pro2))
    for nm, ot, r, r32 in zip(("z", "xn2", "a2", "b2"), outs, refs, refs32):
        check(f"mid N={n} {nm}", ot, r, r32)


@pytest.fixture
def simulated(monkeypatch):
    """Installs BOLTZ_NEURON_TRIMUL_NKI with the simulated kernels (call with the mid mode); kernel path for CPU."""
    T.uninstall()
    monkeypatch.setattr(T, "_DEVICE_TYPES", ("cpu",))
    yield lambda mid: T.install(kernels={name: sim(name) for name in NAMES}, mid=mid)
    T.uninstall()


def _pair_chain(z, mask, out_w, in_w):
    xn, a, b = P._tm_prologue(z, mask, *out_w[0])
    o = torch.bmm(a, b.transpose(1, 2))
    z2, xn2, a2, b2 = P._tm_mid(o, xn, *out_w[1], z, mask, *in_w[0])
    o2 = torch.bmm(a2.transpose(1, 2), b2)
    return P._tm_epilogue_res(o2, xn2, *in_w[1], z2)


@pytest.mark.parametrize("n, mid", ((32, "split"), (64, "split"), (32, "fused")))
def test_pair_chain_through_patches(n, mid, simulated):
    """trimul_out + trimul_in (prologue, bmm, _tm_mid, bmm, epilogue_res) through the installed graph functions."""
    simulated(mid)
    g, z, mask = _inputs(n, seed=7)
    out_w, in_w = _weights(g), _weights(g)
    out = _pair_chain(z, mask, out_w, in_w)
    T.uninstall()
    ref = _pair_chain(z, mask, out_w, in_w)
    ref32 = _pair_chain(z.float(), mask.float(), tuple(f32(t) for t in out_w), tuple(f32(t) for t in in_w))
    # Through two bmm + LayerNorm reductions single-ulp differences in a/b re-round many downstream elements: the
    # kernel chain and the stock chain differ by bf16 rounding noise (measured rel 1.8e-3, ~16% of elements at
    # N = 32/64), well below their common error against fp32 (4.7e-3), which must stay the same.
    stock32 = float((ref.float() - ref32).norm() / ref32.norm())
    check(f"pair chain N={n} mid={mid} z", out, ref, ref32, max_rel=0.5 * stock32, max_frac=0.3, max_ulps=4)


@pytest.mark.parametrize("n", (48, 128))
def test_rstd_dve(n):
    """rstd="dve" ((var + eps) ^ -0.5 on DVE): within the same bounds against stock bf16 and fp32 as "act"."""
    g, z, mask = _inputs(n, seed=200)
    (pro1, epi1), (pro2, _) = _weights(g), _weights(g)
    NN = n * n
    out = sim("trimul_prologue")(z.reshape(NN, C), mask.reshape(-1), *pro1, rstd="dve")
    ref, ref32 = P._tm_prologue(z, mask, *pro1), P._tm_prologue(z.float(), mask.float(), *f32(pro1))
    for nm, o, r, r32 in zip(("xn", "a", "b"), out, ref, ref32):
        check(f"prologue rstd=dve N={n} {nm}", o, r, r32)
    xn, a, b = ref
    o = torch.bmm(a, b.transpose(1, 2))
    o2, xn2 = o.reshape(C, NN), xn.reshape(NN, C)
    ref = P._tm_epilogue_res(o, xn, *epi1, z)
    ref32 = P._tm_epilogue_res(o.float(), xn.float(), *f32(epi1), z.float())
    check(f"epilogue_res rstd=dve N={n}", sim("trimul_epilogue")(o2, xn2, *epi1, res=z.reshape(NN, C), rstd="dve"),
          ref, ref32)
    outs = sim("trimul_mid")(o2, xn2, *epi1, z.reshape(NN, C), mask.reshape(-1), *pro2, rstd="dve")
    refs = P._tm_mid(o, xn, *epi1, z, mask, *pro2)
    refs32 = P._tm_mid(o.float(), xn.float(), *f32(epi1), z.float(), mask.float(), *f32(pro2))
    for nm, ot, r, r32 in zip(("z", "xn2", "a2", "b2"), outs, refs, refs32):
        check(f"mid rstd=dve N={n} {nm}", ot, r, r32)
