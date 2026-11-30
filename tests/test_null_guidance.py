"""SP-TUNE(null-guidance): skipping contact guidance without contacts/forced templates is exact."""
import importlib
import os

import pytest
import torch

diffusionv2 = pytest.importorskip("boltz.model.modules.diffusionv2")


def _patches(on):
    os.environ["BOLTZ_NEURON_SKIP_NULL_GUIDANCE"] = "1" if on else "0"
    import boltz_neuron.patches as P
    return importlib.reload(P)


def _steering(contact=True, fk=False, physical=False):
    return {"fk_steering": fk, "num_particles": 3, "fk_lambda": 4.0, "fk_resampling_interval": 3,
            "physical_guidance_update": physical, "contact_guidance_update": contact, "num_gd_steps": 20}


def _null_feats(n_atoms=24):
    return {"contact_pair_index": torch.empty((1, 2, 0), dtype=torch.long),
            "contact_union_index": torch.empty((1, 0), dtype=torch.long),
            "contact_negation_mask": torch.empty((1, 0), dtype=torch.bool),
            "contact_thresholds": torch.empty((1, 0)),
            "atom_pad_mask": torch.ones(1, n_atoms)}


def _diffusion():
    """Stock AtomDiffusion sampler (Boltz-2 predict defaults) with a fixed nonlinear stand-in score model."""
    AD = diffusionv2.AtomDiffusion
    m = AD.__new__(AD)
    torch.nn.Module.__init__(m)
    m.score_model = torch.nn.Linear(1, 1)  # only supplies .device
    for k, v in dict(sigma_min=0.0001, sigma_max=160.0, sigma_data=16.0, rho=7, P_mean=-1.2, P_std=1.5,
                     num_sampling_steps=20, gamma_0=0.8, gamma_min=1.0, noise_scale=1.003, step_scale=1.5,
                     step_scale_random=None, coordinate_augmentation=True, coordinate_augmentation_inference=True,
                     alignment_reverse_diff=True, synchronize_sigmas=True, token_s=8).items():
        setattr(m, k, v)
    m.preconditioned_network_forward = (
        lambda x, sigma, network_condition_kwargs: 0.6 * x + 3.0 * torch.tanh(x / (1.0 + sigma)))
    return m.eval()


def _run(sample_fn, m, steering, feats, seed=7):
    torch.manual_seed(seed)
    out = sample_fn(m, atom_mask=torch.ones(1, feats["atom_pad_mask"].shape[1]), num_sampling_steps=20,
                    multiplicity=2, steering_args=steering, feats=feats)
    return out["sample_atom_coords"]


def test_predicate():
    P = _patches(True)
    f = _null_feats()
    assert P._contact_guidance_is_null(f)
    assert not P._contact_guidance_is_null({**f, "contact_pair_index": torch.zeros((1, 2, 1), dtype=torch.long)})
    tmpl = {"template_mask_cb": torch.ones(1, 2, 24, dtype=torch.bool)}
    assert P._contact_guidance_is_null({**f, **tmpl, "template_force": torch.zeros(1, 2, dtype=torch.bool)})
    assert not P._contact_guidance_is_null({**f, **tmpl, "template_force": torch.tensor([[False, True]])})
    assert not P._contact_guidance_is_null({**f, **tmpl, "template_force": torch.zeros(1, 2, dtype=torch.long)})
    assert not P._contact_guidance_is_null({"atom_pad_mask": torch.ones(1, 4)})  # no contact feats: leave alone
    assert not P._contact_guidance_is_null(None)


def test_stock_sampler_guidance_on_off_bitwise_equal():
    """The premise: with null feats, stock Boltz's guidance loop adds exactly 0 and draws no random numbers."""
    m, f = _diffusion(), _null_feats()
    stock = diffusionv2.AtomDiffusion.sample
    on, off = _run(stock, m, _steering(True), f), _run(stock, m, _steering(False), f)
    assert torch.isfinite(on).all() and on.abs().max() > 0
    assert torch.equal(on, off)


def test_wrapper_skips_only_null_unsteered_inputs():
    P = _patches(True)
    seen = []

    def fake(self, *a, **kw):
        seen.append(kw["steering_args"])
        return None

    w = P._make_null_guidance_skip(fake)
    sa = _steering(True)
    w(None, steering_args=sa, feats=_null_feats())
    assert seen[-1]["contact_guidance_update"] is False and sa["contact_guidance_update"] is True  # copy, not mutated
    assert w.skipped == 1
    for kw in ({"steering_args": _steering(True, fk=True), "feats": _null_feats()},
               {"steering_args": _steering(True, physical=True), "feats": _null_feats()},
               {"steering_args": _steering(True), "feats": {**_null_feats(),
                "contact_pair_index": torch.zeros((1, 2, 3), dtype=torch.long)}},
               {"steering_args": _steering(False), "feats": _null_feats()}):
        w(None, **kw)
        assert seen[-1] is kw["steering_args"]
    assert w.skipped == 1


def test_wrapped_stock_sampler_matches_unwrapped():
    P = _patches(True)
    m, f = _diffusion(), _null_feats()
    stock = diffusionv2.AtomDiffusion.sample
    w = P._make_null_guidance_skip(stock)
    assert torch.equal(_run(w, m, _steering(True), f), _run(stock, m, _steering(True), f))
    assert w.skipped == 1
