"""SP-TUNE(null-guidance), opt-in BOLTZ_NEURON_SKIP_NULL_GUIDANCE=1.

Boltz-2's predict defaults turn contact guidance on (main.py BoltzSteeringParams.contact_guidance_update=True,
num_gd_steps=20), and the preamble's steering-off clears only fk_steering and physical_guidance_update. Without
contact/pocket constraints and forced templates, ContactPotentital and TemplateReferencePotential have no terms
(Potential.compute_gradient: index.shape[1] == 0 -> zeros), so the 20-step loop of every diffusion step adds
exactly 0 to the denoised coordinates: ~80-100 small eager device launches per step for nothing. With the flag,
AtomDiffusion.sample runs with contact_guidance_update=False for such inputs only, and only while fk_steering
and physical_guidance_update are both off. Exact: the skipped update is identically zero and draws no random
numbers. Window 9: 20/20 CIFs byte-identical, ds=1 x4 3.01 -> 2.73 s/structure (tutorial #115).
"""

import torch

from boltz_neuron.sp_tuning import register


def contact_guidance_is_null(feats):
    """True when the contact-guidance potentials have no terms for `feats` (stock compute_args returns empty)."""
    if not isinstance(feats, dict):
        return False
    cpi = feats.get("contact_pair_index")  # ContactPotentital: index = feats["contact_pair_index"][0], [2, P]
    if cpi is None or cpi.dim() != 3 or cpi.shape[-1] != 0:
        return False
    if "template_mask_cb" in feats and "template_force" in feats:  # TemplateReferencePotential
        tf = feats["template_force"]
        if tf.dtype != torch.bool or bool(tf.any()):
            return False
    return True


def make_null_guidance_skip(orig_sample):
    """Wrap AtomDiffusion.sample: contact guidance off when it would add exactly zero."""

    def _sample(self, *a, **kw):
        sa = kw.get("steering_args")
        if (isinstance(sa, dict) and sa.get("contact_guidance_update") and not sa.get("fk_steering")
                and not sa.get("physical_guidance_update") and contact_guidance_is_null(kw.get("feats"))):
            kw["steering_args"] = {**sa, "contact_guidance_update": False}
            if not _sample.skipped:
                print("[boltz-neuron] contact guidance skipped: no contacts or forced templates "
                      "(BOLTZ_NEURON_SKIP_NULL_GUIDANCE=1)", flush=True)
            _sample.skipped += 1
        return orig_sample(self, *a, **kw)

    _sample.skipped = 0
    _sample.__wrapped__ = orig_sample
    return _sample


@register("BOLTZ_NEURON_SKIP_NULL_GUIDANCE", "sampler-outer",
          "contact guidance off without contacts or forced templates (exact)")
def _install(_value: str) -> str:
    from boltz.model.modules.diffusionv2 import AtomDiffusion

    AtomDiffusion.sample = make_null_guidance_skip(AtomDiffusion.sample)
    return "AtomDiffusion.sample -> contact guidance off without contacts/forced templates (exact)"
