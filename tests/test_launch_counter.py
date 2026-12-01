"""SP-TUNE(launch-counter): diagnostic launch counts per diffusion step are exact for a stand-in sampler (#130).

CPU only: `_DEVICE_TYPES = ("cpu",)` so every eager op on a CPU tensor counts, and the stand-in score model is a
torch.compile(backend="eager") graph so the compiled-graph count is known exactly (one per step and chunk).
"""
import re

import pytest
import torch

diffusionv2 = pytest.importorskip("boltz.model.modules.diffusionv2")

from boltz_neuron import sp_launch_counter as LC  # noqa: E402
from boltz_neuron import sp_tuning  # noqa: E402

STEPS = 12
LINE = re.compile(r"^\[boltz-neuron\] launches per diffusion step: (\d+\.\d) \(eager (\d+\.\d), "
                  r"compiled (\d+\.\d); (\d+) steps\)$")


@pytest.fixture
def counter(monkeypatch):
    sample = diffusionv2.AtomDiffusion.sample
    monkeypatch.setattr(LC, "_DEVICE_TYPES", ("cpu",))
    for env in list(sp_tuning.FEATURES) or []:
        monkeypatch.delenv(env, raising=False)
    yield
    diffusionv2.AtomDiffusion.sample = sample
    LC.uninstall_backend_hook()
    LC._COUNT_EAGER[0] = True
    LC.STATE.active = False
    LC.STATE.reset()


def _net(x, sigma):
    return 0.6 * x + 3.0 * torch.tanh(x / (1.0 + sigma))


def _diffusion(net):
    """Stock AtomDiffusion sampler (as tests/test_null_guidance.py) with a stand-in score model `net`."""
    AD = diffusionv2.AtomDiffusion
    m = AD.__new__(AD)
    torch.nn.Module.__init__(m)
    m.score_model = torch.nn.Linear(1, 1)  # only supplies .device
    for k, v in dict(sigma_min=0.0001, sigma_max=160.0, sigma_data=16.0, rho=7, P_mean=-1.2, P_std=1.5,
                     num_sampling_steps=STEPS, gamma_0=0.8, gamma_min=1.0, noise_scale=1.003, step_scale=1.5,
                     step_scale_random=None, coordinate_augmentation=True, coordinate_augmentation_inference=True,
                     alignment_reverse_diff=True, synchronize_sigmas=True, token_s=8).items():
        setattr(m, k, v)
    m.preconditioned_network_forward = (
        lambda x, sigma, network_condition_kwargs: net(x, torch.as_tensor(sigma, dtype=x.dtype)))
    return m.eval()


def _steering():
    return {"fk_steering": False, "num_particles": 3, "fk_lambda": 4.0, "fk_resampling_interval": 3,
            "physical_guidance_update": False, "contact_guidance_update": False, "num_gd_steps": 20}


def _run(sample_fn, m, seed=7, **kw):
    torch.manual_seed(seed)
    with torch.inference_mode():
        out = sample_fn(m, atom_mask=torch.ones(1, 24), num_sampling_steps=STEPS, multiplicity=2,
                        steering_args=_steering(), feats={}, **kw)
    return out["sample_atom_coords"]


def _install(monkeypatch, value="1"):
    monkeypatch.setenv("BOLTZ_NEURON_COUNT_LAUNCHES", value)
    installed = {"patches": []}
    assert sp_tuning.apply(installed, "sampler-outer") == ["BOLTZ_NEURON_COUNT_LAUNCHES"]
    assert "DIAGNOSTIC" in installed["patches"][0]
    return diffusionv2.AtomDiffusion.sample


def test_off_by_default(counter):
    before = diffusionv2.AtomDiffusion.sample
    installed = {"patches": []}
    for stage in sp_tuning.STAGES:
        assert "BOLTZ_NEURON_COUNT_LAUNCHES" not in sp_tuning.apply(installed, stage)
    assert diffusionv2.AtomDiffusion.sample is before and not LC._HOOK


def test_counts_exact_deterministic_and_printed(counter, monkeypatch, capsys):
    stock = diffusionv2.AtomDiffusion.sample
    wrapped = _install(monkeypatch)
    assert wrapped.__wrapped__ is stock and LC._HOOK
    compiled_net = torch.compile(_net, backend="eager", fullgraph=True, dynamic=False)  # after the hook
    m = _diffusion(compiled_net)
    plain = _run(stock, _diffusion(_net))
    outs = [_run(wrapped, m) for _ in range(3)]  # the first call also compiles the graph
    r1, r2, r3 = wrapped.reports
    assert r1 == r2 == r3, "counts must not depend on compilation or repetition"
    assert all(torch.equal(o, plain) for o in outs), "the counter must not change results"
    assert r1["steps"] == STEPS and r1["compiled"] == STEPS  # one score-model graph per step (one chunk)
    assert len(r1["graphs"]) == 1
    assert r1["eager"] == r1["compute"] + r1["copies"] + r1["syncs"] and r1["total"] == r1["eager"] + r1["compiled"]
    assert r1["compute"] > 20 * STEPS and r1["views"] > 0  # sampler math, augmentation, rigid alignment
    assert sum(r1["ops"].values()) == r1["eager"]
    assert not any(k in LC._NO_LAUNCH for k in r1["ops"])
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("[boltz-neuron] launches")]
    assert len(lines) == 3
    tot, eager, comp, steps = LINE.match(lines[0]).groups()
    assert int(steps) == STEPS and float(comp) == 1.0
    assert float(tot) == pytest.approx(r1["total"] / STEPS, abs=0.05)
    assert float(eager) == pytest.approx(r1["eager"] / STEPS, abs=0.05)


def test_ops_inside_compiled_graphs_are_not_eager(counter, monkeypatch):
    wrapped = _install(monkeypatch)
    compiled_net = torch.compile(_net, backend="eager", fullgraph=True, dynamic=False)
    _run(wrapped, _diffusion(compiled_net))
    _run(wrapped, _diffusion(_net))
    rc, re_ = wrapped.reports
    x, sigma = torch.ones(2, 24, 3), torch.as_tensor(1.0)
    LC.STATE.reset()
    LC.STATE.active = True
    with LC.LaunchCountMode():  # the stand-in score model's own ops, once
        _net(x, sigma)
    LC.STATE.active = False
    per_call = LC.STATE.compute
    LC.STATE.reset()
    assert per_call >= 4 and re_["compiled"] == 0
    assert re_["eager"] - rc["eager"] == STEPS * per_call  # eager net: its ops count as eager, once per step


def test_other_device_types_are_ignored(counter, monkeypatch):
    wrapped = _install(monkeypatch)
    monkeypatch.setattr(LC, "_DEVICE_TYPES", ("neuron",))
    compiled_net = torch.compile(_net, backend="eager", fullgraph=True, dynamic=False)
    _run(wrapped, _diffusion(compiled_net))
    r = wrapped.reports[-1]
    assert r["eager"] == 0 and r["views"] == 0 and r["compiled"] == STEPS


def test_compiled_only_mode(counter, monkeypatch):
    wrapped = _install(monkeypatch, "compiled")
    compiled_net = torch.compile(_net, backend="aot_eager", fullgraph=True, dynamic=False)
    _run(wrapped, _diffusion(compiled_net))
    r = wrapped.reports[-1]
    assert not r["eager_counted"] and r["eager"] == 0 and r["compiled"] == STEPS
    assert "eager not counted" in LC.format_report(r)


def test_outermost_wrapper_with_null_guidance(counter, monkeypatch):
    stock = diffusionv2.AtomDiffusion.sample
    monkeypatch.setenv("BOLTZ_NEURON_SKIP_NULL_GUIDANCE", "1")
    monkeypatch.setenv("BOLTZ_NEURON_COUNT_LAUNCHES", "1")
    installed = {"patches": []}
    assert sp_tuning.apply(installed, "sampler-outer") == ["BOLTZ_NEURON_SKIP_NULL_GUIDANCE",
                                                           "BOLTZ_NEURON_COUNT_LAUNCHES"]
    outer = diffusionv2.AtomDiffusion.sample
    assert outer.__wrapped__.__wrapped__ is stock and hasattr(outer, "reports")


def test_backend_hook_preserves_compiled_results(counter):
    LC.install_backend_hook()
    LC.install_backend_hook()  # idempotent
    f = torch.compile(lambda x: (x.sin() * 2).cumsum(0), backend="aot_eager", fullgraph=True, dynamic=False)
    x = torch.randn(16)
    assert torch.equal(f(x), (x.sin() * 2).cumsum(0))
    LC.uninstall_backend_hook()
    from torch._dynamo.backends import registry
    assert not hasattr(registry.lookup_backend, "__wrapped__")
