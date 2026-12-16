"""SP-K24V3(kernel): k24v3_kernel in the NKI CPU simulator under nki_strict.SimStrict (tutorial #79, step 3).

Needs the Neuron SDK's `nki` (0.8) package; skipped elsewhere (the Mac suite). No device:
    NEURON_PLATFORM_TARGET_OVERRIDE=trn2 NEURON_LOGICAL_NC_CONFIG=2 python -m pytest -q tests/test_k24v3_sim.py
First the wrapper itself: toy kernels that break one rule each must be flagged (the simulator alone passes them).
Then the kernel against its emulator k24v3_ref.v3(shift="row", g_pre=True), gate rel_l2 <= 1e-3, and against the
fp64 exact() no worse than the emulator, with zero strict errors and warnings. scripts/k24v3_sim.py runs the
production sizes (J = 416 / 960) and the real Boltz-2 activations."""
import os
import sys

import pytest
import torch

nki = pytest.importorskip("nki")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import nki.isa as nisa  # noqa: E402
import nki.language as nl  # noqa: E402

from boltz_neuron.nki_strict import SimStrict  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scripts"))
sys.path.insert(0, os.path.join(HERE, "tests"))


@nki.jit
def _toy(x, mode):
    """x [64, 64] bf16 -> out [32, 32] fp32. mode selects one rule violation (or "good")."""
    out = nl.ndarray((32, 32), dtype=nl.float32, buffer=nl.shared_hbm)
    a = nl.ndarray((64, 64), dtype=nl.bfloat16, buffer=nl.sbuf)
    o = nl.ndarray((32, 32), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=a, src=x)
    p = nl.ndarray((64, 512), dtype=nl.float32, buffer=nl.psum, address=(0, 0))
    if mode == "good":
        nisa.nc_matmul(dst=p[0:32, 0:32], stationary=a[0:32, 0:32], moving=a[0:32, 0:32], accumulate=False)
        nisa.tensor_copy(dst=o, src=p[0:32, 0:32])
    elif mode == "stale":          # R6: p and p2 share bank 0; p is read after p2 wrote it
        nisa.nc_matmul(dst=p[0:32, 0:32], stationary=a[0:32, 0:32], moving=a[0:32, 0:32], accumulate=False)
        p2 = nl.ndarray((64, 512), dtype=nl.float32, buffer=nl.psum, address=(0, 0))
        nisa.nc_matmul(dst=p2[0:32, 0:32], stationary=a[0:32, 32:64], moving=a[0:32, 0:32], accumulate=False)
        nisa.tensor_copy(dst=o, src=p[0:32, 0:32])
    elif mode == "offset":         # R4: destination at byte 128 of the bank
        nisa.nc_matmul(dst=p[0:32, 32:64], stationary=a[0:32, 0:32], moving=a[0:32, 0:32], accumulate=False)
        nisa.tensor_copy(dst=o, src=p[0:32, 32:64])
    elif mode == "noacc":          # R2
        nisa.nc_matmul(dst=p[0:32, 0:32], stationary=a[0:32, 0:32], moving=a[0:32, 0:32])
        nisa.tensor_copy(dst=o, src=p[0:32, 0:32])
    elif mode == "t33":            # R3b: a 33-partition transpose input
        t = nl.ndarray((64, 1024), dtype=nl.bfloat16, buffer=nl.psum, address=(0, 0))
        nisa.nc_transpose(dst=t[0:32, 0:33], data=a[0:33, 0:32])
        nisa.tensor_copy(dst=o, src=t[0:32, 0:32])
    elif mode == "unwritten":      # R1: reads columns the matmul did not write
        nisa.nc_matmul(dst=p[0:32, 0:16], stationary=a[0:32, 0:32], moving=a[0:32, 0:16], accumulate=False)
        nisa.tensor_copy(dst=o, src=p[0:32, 0:32])
    elif mode == "tile":           # R5: stationary partitions outside the 32-row tile at row 32
        nisa.nc_matmul(dst=p[0:32, 0:32], stationary=a[0:32, 0:32], moving=a[0:32, 0:32], accumulate=False,
                       tile_position=(32, 0), tile_size=(32, 32))
        nisa.tensor_copy(dst=o, src=p[0:32, 0:32])
    elif mode == "accfresh":       # simulator UB warning (accumulate=True onto a fresh tile) -> error
        nisa.nc_matmul(dst=p[0:32, 0:32], stationary=a[0:32, 0:32], moving=a[0:32, 0:32], accumulate=True)
        nisa.tensor_copy(dst=o, src=p[0:32, 0:32])
    nisa.dma_copy(dst=out, src=o)
    return out


@pytest.mark.parametrize("mode,rule", [("good", None), ("stale", "R6"), ("offset", "R4"), ("noacc", "R2"),
                                       ("t33", "R3b"), ("unwritten", "R1"), ("tile", "R5"), ("accfresh", "raise")])
def test_simstrict_flags(mode, rule, monkeypatch):
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    x = torch.randn(64, 64).to(torch.bfloat16)
    st = SimStrict(__file__)
    if rule == "raise":
        with pytest.raises(Exception):
            with st:
                nki.simulate(_toy)(x, mode)
        return
    with st:
        nki.simulate(_toy)(x, mode)
    rules = {k[0] for k in st.errors()}
    assert rules == (set() if rule is None else {rule}) or (rule in rules), (mode, st.findings)
    if rule is None:
        assert not st.findings and st.ops["nc_matmul"] == 1


@pytest.mark.parametrize("J,n_real", [(32, 28), (64, 60), (128, 120)])
@pytest.mark.parametrize("node", ["start", "end"])
def test_kernel_matches_emulator(J, n_real, node):
    import k24v3_sim as KS
    from test_k24v3_ref import pair, weights
    x, mask = pair(J, n_real)
    W = weights(x.shape[-1], 0)
    rows = None if J <= 64 else torch.tensor([0, 7, n_real - 1, n_real, J - 1])
    r = KS.run(x, mask, W, node == "start", rows)
    assert r["finite"] and r["rel_emu"] <= KS.GATE_EMU, r
    assert r["rel_exact"] <= KS.GATE_EXACT * r["emu_rel_exact"] + 1e-7, r
    assert r["strict_errors"] == [] and r["strict_warn"] == [], r


@pytest.mark.parametrize("kw", [{"unit": "chunk"}, {"pv_bufs": 1, "tp_bufs": 2, "tp_evict": "alt"},
                                {"unit": "chunk", "s_bufs": 2, "pv_bufs": 1, "t_bufs": 1, "tp_evict": "act"}, {"offset": 3.0}],
                         ids=str)
def test_kernel_knobs(kw):
    """Performance knobs do not change the numerics (J = 672: two score banks and a 32-row tail tile)."""
    import k24v3_sim as KS
    from test_k24v3_ref import pair, weights
    x, mask = pair(672, 640)
    W = weights(x.shape[-1], 0)
    r = KS.run(x, mask, W, True, torch.tensor([3, 639, 640]), **kw)
    assert r["ok"] and r["strict_warn"] == [], r
