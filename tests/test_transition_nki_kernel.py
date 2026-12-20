"""SP-TRANSITION(nki): boltz_neuron/transition_nki_kernel.py on CPU without nki (tutorial #80). The chunk plan, the
PSUM bank map and SBUF budget, and the strict rules: nki_strict.trace() at the production shapes (N = 416 / 960, LNC=2
grid) and at small / tail-chunk shapes, every kernel knob, and lint(). The numerics run in nki.simulate on a host with
the SDK (tests/test_transition_nki_sim.py, scripts/trimul_nki_bench.py --phase acc)."""
import math
import os

import pytest

from boltz_neuron import nki_strict as S

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KF = os.path.join(HERE, "boltz_neuron", "transition_nki_kernel.py")
K = S.load_kernel_module(KF)
C, HID = 128, 512


@pytest.mark.parametrize("n", [32, 48, 64, 96, 416, 960, 1024])
def test_plan_covers_pairs(n):
    nn = n * n
    progs = K.plan(nn, 2)
    flat = [c for p in progs for c in p]
    assert sum(f for _, f in flat) == nn and [p0 for p0, _ in flat] == list(range(0, nn, K.F))
    assert all(f % 128 == 0 and f <= K.F for _, f in flat)
    assert abs(len(progs[0]) - len(progs[1])) <= 1


def test_budgets():
    banks = K.psum_banks()
    assert len(set(banks)) == len(banks) == K.NBANKS            # the 8 banks, each used by one role
    for hidden in ("fused", "stock"):
        _, _, tot = K.sbuf_bytes(lookahead=True, hidden=hidden)
        assert tot <= 64 * 1024, tot                              # well inside 192 KiB per partition


def _trace(n, **kw):
    args = [S.hbm((n * n, C)), S.hbm((C,)), S.hbm((C,)), S.hbm((HID, C)), S.hbm((HID, C)), S.hbm((C, HID))]
    return S.trace(KF, "pair_transition", args, kw, grid=2, strict=True)


@pytest.mark.parametrize("n", [32, 48, 64, 416, 960])
def test_strict_trace_clean(n):
    tr = _trace(n)
    assert tr.report() == [], S.format_trace(tr)
    chunks = math.ceil(n * n / K.F)
    # per chunk: 8 hidden matmuls (fc1 / fc2) + 4 fc3; one transpose per 128-pair slot each way; 12 weight transposes
    # per program
    assert tr.ops["nc_matmul"] == 12 * chunks
    assert tr.ops["nc_transpose"] == 2 * (n * n // 128) + 2 * 12
    assert tr.ops["dma_copy"] == 2 * chunks + 2 * (2 + 3 * 4)


@pytest.mark.parametrize("kw", [dict(hidden="stock"), dict(rsqrt_engine="act"), dict(xhat_engine="dve"),
                                dict(ob_engine="act"), dict(lookahead=False), dict(residual=False), dict(dge="auto"),
                                dict(dge="hw"), dict(dge="hwsplit"), dict(dge="hwact"), dict(lookahead=(1, 3)),
                                dict(hidden="stock", xhat_engine="dve", ob_engine="act", lookahead=False)], ids=str)
@pytest.mark.parametrize("n", [48, 416])
def test_strict_trace_knobs(n, kw):
    tr = _trace(n, **kw)
    assert tr.report() == [], S.format_trace(tr)


def test_rejects():
    with pytest.raises(AssertionError):
        _trace(30)                                                # N*N % 128 != 0
    with pytest.raises(AssertionError):
        _trace(32, hidden="bf16")


def test_lint_clean():
    bad = [x for x in S.lint(KF) if x.severity != "info"]
    assert bad == [], bad
