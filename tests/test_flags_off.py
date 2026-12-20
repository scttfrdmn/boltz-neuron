"""With every SP-TUNE flag off the fork installs nothing beyond upstream (tutorial #130)."""
import importlib

import pytest

diffusionv2 = pytest.importorskip("boltz.model.modules.diffusionv2")

from boltz_neuron import sp_tuning  # noqa: E402


@pytest.fixture
def all_off(monkeypatch):
    sp_tuning.enabled()  # load the feature registry
    for env in sp_tuning.FEATURES:
        monkeypatch.delenv(env, raising=False)
    sample = diffusionv2.AtomDiffusion.sample
    yield
    diffusionv2.AtomDiffusion.sample = sample  # undo anything a failing test installed


def test_registry_lists_every_fork_feature():
    sp_tuning.enabled()
    assert {"BOLTZ_NEURON_CAST_ONCE", "BOLTZ_NEURON_SKIP_NULL_GUIDANCE", "BOLTZ_NEURON_FUSED_STEP",
            "BOLTZ_NEURON_TRIMUL_LAYOUT", "BOLTZ_NEURON_TRIMUL_NKI", "BOLTZ_NEURON_TRANSITION_NKI",
            "BOLTZ_NEURON_COUNT_LAUNCHES", "BOLTZ_NEURON_K24_IMPL"} <= set(sp_tuning.FEATURES)
    for f in sp_tuning.FEATURES.values():
        assert f.env.startswith("BOLTZ_NEURON_")  # recorded by the harness manifest prefix
        assert f.stage in sp_tuning.STAGES


def test_no_flag_no_change(all_off):
    before = diffusionv2.AtomDiffusion.sample
    installed = {"patches": []}
    for stage in sp_tuning.STAGES:
        assert sp_tuning.apply(installed, stage) == []
    assert installed["patches"] == []
    assert diffusionv2.AtomDiffusion.sample is before
    assert sp_tuning.enabled() == []
    import boltz_neuron.patches as P

    assert P._tm_prologue.__name__ == "_tm_prologue"  # trimul-layout not installed
    for slot in ("_tm_epilogue", "_tm_epilogue_res", "_tm_mid"):  # trimul-nki not installed
        assert getattr(P, slot).__name__ == slot and getattr(P, slot).__module__ == P.__name__
    for slot in ("_layer_tail", "_noseq_transition", "_tail_plus_pro"):  # transition-nki not installed
        assert getattr(P, slot).__module__ == P.__name__
    assert importlib.reload(P)._CAST_ONCE is False
    import boltz_neuron.k24_tri_attn as K

    K = importlib.reload(K)                            # K-24 v2 off: the current kernel's graphs, as before
    assert K.IMPL == "cte" and K._use_v2(416, 4, 32)[0] is False and K._use_v3(960, 4, 32)[0] is False
    assert K._graph_fn(True, 416, 4, 32) is K._forward_fn and K._graph_fn(False, 416, 4, 32) is K._forward_fn_v2
    assert K._graph_fn(True, 1024, 4, 32) is K._forward_fn_v2 and K.CALLS["v2_unsupported"] == 0
    assert K._graph_fn(False, 960, 4, 32) is K._forward_fn_v2 and K.CALLS["v3_unsupported"] == 0


@pytest.mark.parametrize("off", ["0", "", "false", "no", "off"])
def test_off_spellings(all_off, monkeypatch, off):
    monkeypatch.setenv("BOLTZ_NEURON_SKIP_NULL_GUIDANCE", off)
    assert sp_tuning.enabled() == []


def test_a_flag_installs_only_its_feature(all_off, monkeypatch):
    before = diffusionv2.AtomDiffusion.sample
    monkeypatch.setenv("BOLTZ_NEURON_SKIP_NULL_GUIDANCE", "1")
    installed = {"patches": []}
    assert sp_tuning.apply(installed, "sampler-inner") == []
    assert sp_tuning.apply(installed, "sampler-outer") == ["BOLTZ_NEURON_SKIP_NULL_GUIDANCE"]
    assert diffusionv2.AtomDiffusion.sample.__wrapped__ is before
    assert installed["patches"] == [
        "AtomDiffusion.sample -> contact guidance off without contacts/forced templates (exact) "
        "(BOLTZ_NEURON_SKIP_NULL_GUIDANCE=1)"
    ]


@pytest.mark.parametrize("value,mode", [("1", "parity"), ("fp32", "fp32")])
def test_fused_step_flag_installs_inner_only(all_off, monkeypatch, value, mode):
    before = diffusionv2.AtomDiffusion.sample
    monkeypatch.setenv("BOLTZ_NEURON_FUSED_STEP", value)
    installed = {"patches": []}
    assert sp_tuning.apply(installed, "sampler-outer") == []
    assert diffusionv2.AtomDiffusion.sample is before
    assert sp_tuning.apply(installed, "sampler-inner") == ["BOLTZ_NEURON_FUSED_STEP"]
    assert diffusionv2.AtomDiffusion.sample.__wrapped__ is before
    assert diffusionv2.AtomDiffusion.sample.mode == mode
    assert installed["patches"] == [
        f"AtomDiffusion.sample -> fused diffusion step ({mode}; 3 randn + 1 glue graph + score model per step) "
        f"(BOLTZ_NEURON_FUSED_STEP={value})"
    ]
