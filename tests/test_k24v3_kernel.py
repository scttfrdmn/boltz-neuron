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


@pytest.mark.parametrize("J", [32, 64, 96, 416, 512, 704, 960, 1024])
@pytest.mark.parametrize("unit", ["row", "chunk"])
def test_plan_fits(J, unit):
    p = K.plan(4, J, unit=unit)
    assert p["psum_banks"] <= 8 and p["pairs_per_prog"] == 1
    assert sum(t[1] for t in p["ktiles"]) == J and sum(n for _, n in p["units"]) == J
    assert p["vk"] == (J % 128 != 0) and [t[2] - t[1] for t in p["ktiles"]][-1] == int(p["vk"])
    banks = [b for sb in p["banks"]["S"] for b in sb]
    assert len(set(banks)) == len(banks) and p["banks"]["PV"] not in banks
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
                                  (960, dict(gate_engine="gps")), (416, dict(gate_engine="act")), (960, dict(gate_engine="exp_act")),
                                  (416, dict(gate_engine="exp_act", unit="chunk")),
                                  (960, dict(pv_bufs=1, tp_evict="alt", sq_engine="dve")),
                                  (960, dict(unit="chunk", s_bufs=2, t_bufs=3, tp_evict="act")),
                                  (960, dict(unit="chunk", pv_bufs=4, sq_engine="dve")),
                                  (960, dict(unit="chunk", tp_bufs=2, t_bufs=4)),
                                  (704, dict(unit="chunk", s_bufs=2, pv_bufs=2))], ids=str)
def test_strict_trace_knobs(J, kw):
    tr = _trace(J, 2, False, **kw)
    assert tr.report() == [], S.format_trace(tr)


def test_lint_clean():
    bad = [x for x in S.lint(KF, {"D": 32}) if x.severity != "info"]
    assert bad == [], bad
