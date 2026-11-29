"""SP-TUNE(cast-once): cached casts are identical to fresh ones and are reused only while valid."""
import importlib
import os

import torch


def _patches(on):
    os.environ["BOLTZ_NEURON_CAST_ONCE"] = "1" if on else "0"
    import boltz_neuron.patches as P
    return importlib.reload(P)


def test_cache_hits_identity_and_invalidation():
    P = _patches(True)
    c = P._CastCache()
    feats = {"a": torch.randn(4, 3)}
    c.reset_if_new(feats)
    x = feats["a"]
    y1 = c.cast(x, torch.bfloat16)
    y2 = c.cast(x, torch.bfloat16)
    assert y1 is y2 and c.hits == 1 and torch.equal(y1, x.to(torch.bfloat16))
    x.add_(1.0)  # in-place change bumps the version counter: recompute
    y3 = c.cast(x, torch.bfloat16)
    assert y3 is not y1 and torch.equal(y3, x.to(torch.bfloat16))
    c.reset_if_new({"a": x})  # a new feats dict (new sample/target): cache dropped
    assert c.entries == {}


def test_kwargs_cast_matches_uncached_bitwise():
    P = _patches(True)
    feats = {"ref_pos": torch.randn(1, 64, 3), "atom_pad_mask": torch.ones(1, 64, dtype=torch.bool),
             "token_index": torch.arange(16)}
    kw = {"s_inputs": torch.randn(1, 16, 8), "s_trunk": torch.randn(1, 16, 8), "feats": feats, "multiplicity": 1}
    on = [P._make_preconditioned_forward_dtype_safe(torch.bfloat16)]  # builds without error
    assert on[0] is not None
    # exercise the cast through a fake module carrying the real closure
    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.seen = []
        def score_model(self, r_noisy, times, **kw):
            self.seen.append(kw); return torch.zeros_like(r_noisy)
        def c_in(self, s): return 1.0 / (s ** 2 + 1)
        def c_noise(self, s): return s.log()
        def c_skip(self, s): return 1.0 / (s ** 2 + 1)
        def c_out(self, s): return s
    f = Fake()
    pnw = on[0]
    for _ in range(3):  # three denoising calls with the same kwargs objects (as Boltz does)
        pnw(f, torch.randn(1, 64, 3), 1.5, dict(kw))
    a, b, c3 = f.seen
    assert a["s_trunk"] is b["s_trunk"] is c3["s_trunk"]  # computed once
    assert a["feats"]["ref_pos"] is c3["feats"]["ref_pos"]
    P2 = _patches(False)
    g = Fake(); P2._make_preconditioned_forward_dtype_safe(torch.bfloat16)(g, torch.randn(1, 64, 3), 1.5, dict(kw))
    for k in ("s_inputs", "s_trunk"):
        assert torch.equal(g.seen[0][k], a[k]) and g.seen[0][k].dtype == torch.bfloat16
    assert torch.equal(g.seen[0]["feats"]["ref_pos"], a["feats"]["ref_pos"])
    assert a["feats"]["atom_pad_mask"] is feats["atom_pad_mask"]  # non-float passes through


def test_inference_mode_tensors_are_cached_without_a_version_counter():
    # Boltz runs prediction under torch.inference_mode(): its tensors have no _version (window-9 failure).
    P = _patches(True)
    c = P._CastCache()
    with torch.inference_mode():
        feats = {"a": torch.randn(4, 3)}
        c.reset_if_new(feats)
        x = feats["a"]
        y1 = c.cast(x, torch.bfloat16)
        y2 = c.cast(x, torch.bfloat16)
        assert y1 is y2 and c.hits == 1 and torch.equal(y1, x.to(torch.bfloat16))
        z = torch.randn(4, 3)  # a different tensor is never served from the cache
        assert torch.equal(c.cast(z, torch.bfloat16), z.to(torch.bfloat16))
