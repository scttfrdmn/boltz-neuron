"""SP-TRANSITION(nki), opt-in BOLTZ_NEURON_TRANSITION_NKI (tutorial #80).

The pair transition (Boltz-2 Transition on z, hidden 4 x 128 = 512, no biases, + the caller's residual) runs
unchunked inside two compiled graphs of patches.py: the layer tail `_layer_tail` (traced inside the XLAYER graph
`_tail_plus_pro` and, for the last layer of a pass or LAYER_FUSE=tail, as its own graph) and the MSA module's
`_noseq_transition`. On trn2 (T1061-like 949 tokens padded to 960, LNC=2) `_noseq_transition` measured 11.5 ms per
call, about half of `_tail_plus_pro`'s 23.6 ms: the compiled graph materialises the two [960^2, 512] bf16 hidden
tensors (944 MB each) in HBM. With this flag the transition (+ residual) is one NKI kernel,
boltz_neuron/transition_nki_kernel.pair_transition: z read once, z + T(z) written once, the hidden activations stay
in SBUF / PSUM. It runs 272 times per prediction (64 trunk layers x 4 passes + 4 MSA layers x 4).

Values:  1 | on | fused   kernel with hidden="fused" (h1 / h2 not rounded to bf16 before silu / the product)
         stock            kernel with hidden="stock" (the stock graph's bf16 roundings of h1 and h2)
Anything else is rejected at install (ValueError). Read once, at install.

Replaced (in every loaded copy of patches; the compiled-graph caches _TAIL_COMPILED, _XLAYER_COMPILED and
_MSA_COMPILED are cleared):
  `_layer_tail`         the same layer tail with z + transition_z(z) computed by the kernel. `_tail_plus_pro` (stock,
                        or BOLTZ_NEURON_TRIMUL_NKI's version) looks `_layer_tail` up at trace time, so it gets the
                        kernel without being replaced itself; so does the stand-alone tail graph of the last layer.
  `_noseq_transition`   the kernel.
Dispatch: the kernel runs for neuron tensors with B = 1, bf16 z and weights, c = 128, hidden 512 and N*N a multiple
of 128 (static facts, resolved while Dynamo traces); anything else runs the previous function unchanged (CPU, fp32,
other shapes), so CPU behaviour is unchanged. A neuron call that falls back prints why, once per reason, at trace
time (the check is a Dynamo constant function: no graph break, nothing in the graph). With the flag off nothing is
installed, so every traced graph is the stock one.

Accuracy and the engine model: see the kernel module's docstring and the PR (simulator rel-L2 against CPU fp32 equal
to the stock bf16 graph's with hidden="stock", lower with "fused").
"""

import os
import sys

import torch

from boltz_neuron.sp_tuning import register

FLAG = "BOLTZ_NEURON_TRANSITION_NKI"
_CACHES = ("_TAIL_COMPILED", "_XLAYER_COMPILED", "_MSA_COMPILED")
_SLOTS = ("_layer_tail", "_noseq_transition")
_ORIG = "_sp_transition_nki_orig"
C_SUPPORTED, HIDDEN_SUPPORTED = 128, 512
VALUES = {"1": "fused", "on": "fused", "true": "fused", "yes": "fused", "fused": "fused", "stock": "stock"}
KERNEL = "pair_transition"

# name -> callable taking the kernel's flat tensors (z [NN, C], ln_w, ln_b, w1, w2, w3; hidden=...), set by install():
# an LNC-wide wrap_nki caller on device; tests inject nki.simulate or a torch emulation.
KERNELS = {}
_STATE = {"hidden": "fused"}
_DEVICE_TYPES = ("neuron",)   # tests set ("cpu",) together with an emulated KERNELS
_PRINTED = set()


def _nki_kernels(lnc):
    """wrap_nki caller of the kernel for an LNC-wide launch (ImportError without the Neuron SDK)."""
    from torch_neuronx import wrap_nki
    from boltz_neuron import transition_nki_kernel as K

    return {KERNEL: wrap_nki(K.pair_transition)[lnc]}


def unsupported(zshape, zdtype, dev, wshapes, wdtypes):
    """Why the kernel cannot take this call (static facts), or None. Pure function of shapes / dtypes / device."""
    if dev not in _DEVICE_TYPES:
        return f"device {dev}"
    if len(zshape) != 4 or zshape[0] != 1 or zshape[1] != zshape[2]:
        return f"z shape {tuple(zshape)} (want [1, N, N, {C_SUPPORTED}])"
    if zshape[-1] != C_SUPPORTED:
        return f"c_z = {zshape[-1]} (kernel: {C_SUPPORTED})"
    if (zshape[1] * zshape[2]) % 128:
        return f"N*N = {zshape[1] * zshape[2]} not a multiple of 128"
    want = ((C_SUPPORTED,), (C_SUPPORTED,), (HIDDEN_SUPPORTED, C_SUPPORTED), (HIDDEN_SUPPORTED, C_SUPPORTED),
            (C_SUPPORTED, HIDDEN_SUPPORTED))
    if tuple(tuple(s) for s in wshapes) != want:
        return f"weight shapes {[tuple(s) for s in wshapes]} (kernel: {list(want)})"
    if zdtype != torch.bfloat16 or any(d != torch.bfloat16 for d in wdtypes):
        return f"dtypes z {zdtype}, weights {sorted(set(map(str, wdtypes)))} (kernel: bf16)"
    return None


@torch._dynamo.assume_constant_result
def _check(zshape, zdtype, dev, wshapes, wdtypes):
    """True if the kernel takes the call. Dynamo calls this at trace time (a constant in the graph), so the fallback
    reason is printed in Python, once per reason, without a graph break."""
    if not KERNELS:
        return False
    why = unsupported(zshape, zdtype, dev, wshapes, wdtypes)
    if why is not None and dev in _DEVICE_TYPES and why not in _PRINTED:
        _PRINTED.add(why)
        print(f"[boltz_neuron] {FLAG}: stock pair transition for this call: {why}", flush=True)
    return why is None


def _ok(z, *w):
    return _check(tuple(z.shape), z.dtype, z.device.type, tuple(tuple(t.shape) for t in w), tuple(t.dtype for t in w))


def _transition(z, *w):
    """z + Transition(z) through the kernel (caller checked _ok)."""
    n = z.shape[1] * z.shape[2]
    out = KERNELS[KERNEL](z.reshape(n, z.shape[3]), *w, hidden=_STATE["hidden"])
    return out.view(z.shape)


def _tz(lay):
    t = lay.transition_z
    return t.norm.weight, t.norm.bias, t.fc1.weight, t.fc2.weight, t.fc3.weight


def make_slots(orig):
    """Kernel versions of `_layer_tail` and `_noseq_transition`; `orig` maps slot -> the function they replace."""
    prev_tail, prev_noseq = orig["_layer_tail"], orig["_noseq_transition"]

    def _layer_tail(self, s, z, mask):
        w = _tz(self)
        if not _ok(z, *w):
            return prev_tail(self, s, z, mask)
        z = _transition(z, *w)                          # z = z + self.transition_z(z, None)
        s_normed = self.pre_norm_s(s)                   # the rest as patches._layer_tail
        s = s + self.attention(s=s_normed, z=z, mask=mask, k_in=s_normed)
        s = s + self.transition_s(s)
        s = self.s_post_norm(s)
        return s, z

    def _noseq_transition(z, n_w, n_b, f1, f2, f3):
        if not _ok(z, n_w, n_b, f1, f2, f3):
            return prev_noseq(z, n_w, n_b, f1, f2, f3)
        return _transition(z, n_w, n_b, f1, f2, f3)

    return {"_layer_tail": _layer_tail, "_noseq_transition": _noseq_transition}


def _patch_modules():
    mods = []
    for name in ("patches", "boltz_neuron.patches"):
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "_layer_tail") and mod not in mods:
            mods.append(mod)
    if not mods:
        import boltz_neuron.patches as mod
        mods.append(mod)
    return mods


def parse(value):
    """Flag value -> hidden mode; ValueError for anything else."""
    v = (value or "").strip().lower()
    if v not in VALUES:
        raise ValueError(f"{FLAG}={value!r}: one of {sorted(VALUES)} (or unset / 0 for off)")
    return VALUES[v]


def install(kernels=None, hidden="fused"):
    """Replace `_layer_tail` and `_noseq_transition` in every loaded patches copy; return how many were patched.
    `kernels`: name -> callable (default: the NKI kernel at this process's LNC; ImportError without the SDK)."""
    if hidden not in ("fused", "stock"):
        raise ValueError(f"hidden={hidden!r}: fused | stock")
    if kernels is None:
        kernels = _nki_kernels(int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2") or "2"))
    KERNELS.clear()
    KERNELS.update(kernels)
    _STATE["hidden"] = hidden
    n = 0
    for mod in _patch_modules():
        if getattr(mod, _ORIG, None) is None:
            orig = {s: getattr(mod, s) for s in _SLOTS}
            setattr(mod, _ORIG, orig)
            for s, fn in make_slots(orig).items():
                setattr(mod, s, fn)
            for c in _CACHES:
                getattr(mod, c, {}).clear()
        n += 1
    return n


def uninstall():
    """Restore the functions that were installed before (tests)."""
    for name in ("patches", "boltz_neuron.patches"):
        mod = sys.modules.get(name)
        orig = getattr(mod, _ORIG, None) if mod is not None else None
        if orig is not None:
            for s, fn in orig.items():
                setattr(mod, s, fn)
            delattr(mod, _ORIG)
            for c in _CACHES:
                getattr(mod, c, {}).clear()
    KERNELS.clear()
    _STATE["hidden"] = "fused"
    _PRINTED.clear()


# Same hook as the trimul features ("sampler-inner", trunk patches in place); order 2, after BOLTZ_NEURON_TRIMUL_NKI
# (independent slots: its `_tail_plus_pro` calls the module's `_layer_tail`, so either order composes).
@register(FLAG, "sampler-inner", "pair transition (+ residual) of the layer tail and the MSA pair stack as one NKI "
          "kernel: z read once, hidden activations on chip", order=2)
def _install(value: str) -> str:
    hidden = parse(value)
    n = install(hidden=hidden)
    return (f"_layer_tail / _noseq_transition pair transition -> NKI kernel (hidden {hidden}; "
            f"LNC={os.environ.get('NEURON_LOGICAL_NC_CONFIG', '2')}; neuron bf16 c=128 only, else the previous path; "
            f"{n} patches module(s))")
