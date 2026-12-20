"""SP-TRANSITION(nki): the pair transition kernel in the NKI CPU simulator against the stock graph function (#80).

Needs the Neuron SDK's `nki` package (skipped in CI). Runs on any x86 host with the SDK, no device:
    NEURON_PLATFORM_TARGET_OVERRIDE=trn2 NEURON_LOGICAL_NC_CONFIG=2 python -m pytest -q -s tests/test_transition_nki_sim.py
under nki_strict.SimStrict (R1-R6, G1 on the simulator's numerics). Inputs and weights are bf16 (as the port's trunk);
the stock function patches._noseq_transition runs on CPU in bf16, and in fp32 from the same bf16 inputs as the
accuracy reference. Weights: Boltz's init scale (LayerNorm 1 / 0 perturbed by 0.1, fc1 / fc2 LeCun normal
1 / sqrt(128)); fc3 is zero-initialised in Boltz, so it gets 1 / sqrt(512) here. The 512-pair chunks at N = 64 / 416 /
960 run in scripts/trimul_nki_bench.py --phase acc.
"""
import os

import pytest
import torch

nki = pytest.importorskip("nki")

import boltz_neuron.patches as P  # noqa: E402
from boltz_neuron import transition_nki_kernel as K  # noqa: E402
from boltz_neuron.nki_strict import SimStrict  # noqa: E402

C = 128
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")


def weights(g, dtype=torch.bfloat16):
    lw = 1 + 0.1 * torch.randn(C, generator=g)
    lb = 0.1 * torch.randn(C, generator=g)
    w1 = torch.randn(4 * C, C, generator=g) / C ** 0.5
    w2 = torch.randn(4 * C, C, generator=g) / C ** 0.5
    w3 = torch.randn(C, 4 * C, generator=g) / (4 * C) ** 0.5
    return tuple(t.to(dtype) for t in (lw, lb, w1, w2, w3))


def inputs(n, seed=0):
    g = torch.Generator().manual_seed(seed + n)
    z = (2 * torch.randn(1, n, n, C, generator=g)).bfloat16()
    return g, z


def _t(x):
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(x.astype("float32"))


def run_sim(z, w, strict=True, **kw):
    n = z.shape[1]
    st = SimStrict(K.__file__) if strict else None
    if st is not None:
        with st:
            o = nki.simulate(K.pair_transition)(z.reshape(n * n, C), *w, **kw)
    else:
        o = nki.simulate(K.pair_transition)(z.reshape(n * n, C), *w, **kw)
    return _t(o).float().reshape(z.shape), st


def errors(out, z, w):
    """Errors of a [1, N, N, C] output (kernel or stock) vs the CPU fp32 function of the same bf16 inputs: rel-L2 of
    the output, and of the update out - z (the transition's own error, not hidden by the residual's rounding)."""
    ref32 = P._noseq_transition(z.float(), *(t.float() for t in w))
    out, zf = out.float(), z.float()
    return (float((out - ref32).norm() / ref32.norm()),
            float(((out - zf) - (ref32 - zf)).norm() / (ref32 - zf).norm()))


@pytest.mark.parametrize("n", (32, 48, 64))   # 48: a 256-pair tail chunk, 5 chunks over 2 programs
@pytest.mark.parametrize("hidden", ("fused", "stock"))
def test_kernel_vs_stock(n, hidden):
    g, z = inputs(n)
    w = weights(g)
    out, st = run_sim(z, w, hidden=hidden)
    assert st.errors() == {}, st.errors()
    ref = P._noseq_transition(z, *w).float()
    d = out - ref
    ulp = 2.0 ** (torch.floor(torch.log2(ref.abs().max())) - 7)
    rel, frac = float(d.norm() / ref.norm()), float((d != 0).float().mean())
    k32, s32 = errors(out, z, w), errors(ref, z, w)
    print(f"N={n} hidden={hidden}: vs stock bf16 max-abs {float(d.abs().max()):.2e} rel-L2 {rel:.2e} mismatched "
          f"{frac:.2e} | vs fp32 out {k32[0]:.3e} (stock {s32[0]:.3e}), update {k32[1]:.3e} (stock {s32[1]:.3e})")
    # Not bit-comparable: the kernel's fp16 xhat (and with hidden="fused" the unrounded h1 / h2) and the fp32
    # summation order flip single bf16 roundings, which the 512-deep fc3 sum re-rounds downstream (measured: ~22 %
    # of the elements differ by one ulp with hidden="stock", ~32 % fused; rel-L2 1.8e-3 / 2.3e-3, the size of the
    # stock's own bf16 error). The error against fp32 is what must not grow.
    assert float(d.abs().max()) <= 2 * float(ulp)
    assert rel <= 1.25 * s32[0]
    tol = 1.02 if hidden == "stock" else 1.0
    assert k32[0] <= tol * s32[0] and k32[1] <= tol * s32[1]


@pytest.mark.parametrize("kw", [dict(rsqrt_engine="act"), dict(xhat_engine="dve", ob_engine="act"),
                                dict(lookahead=False), dict(dge="auto")], ids=str)
def test_knobs_same_result(kw):
    g, z = inputs(32, seed=5)
    w = weights(g)
    base, _ = run_sim(z, w, strict=False)
    out, st = run_sim(z, w, **kw)
    assert st.errors() == {}, st.errors()
    # rsqrt on ACT vs Pool, xhat on DVE vs ACT: fp32 ulps in rstd / xhat, at most a bf16 ulp in a few elements
    d = (out - base).abs()
    assert float((d != 0).float().mean()) <= 0.02 and float(d.max()) <= 2 ** -4, (float(d.max()),)


def _stock_t(z, w):
    """The stock function without its residual (patches._noseq_transition's body)."""
    import torch.nn.functional as F
    n_w, n_b, f1, f2, f3 = w
    x = F.layer_norm(z, (z.shape[-1],), n_w, n_b, 1e-5)
    return F.linear(F.silu(F.linear(x, f1)) * F.linear(x, f2), f3)


def test_no_residual():
    g, z = inputs(32, seed=9)
    w = weights(g)
    out, st = run_sim(z, w, residual=False)
    assert st.errors() == {}
    ref, ref32 = _stock_t(z, w).float(), _stock_t(z.float(), tuple(t.float() for t in w))
    k, s = float((out - ref32).norm() / ref32.norm()), float((ref - ref32).norm() / ref32.norm())
    print(f"T(z) alone N=32: rel vs fp32 {k:.3e} (stock bf16 {s:.3e})")
    assert k <= 1.1 * s
