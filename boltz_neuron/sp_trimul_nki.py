"""SP-TUNE(trimul-nki), opt-in BOLTZ_NEURON_TRIMUL_NKI=1 (tutorial #80 Phase B task 2; trnsci/trnsci#142).

The split triangle multiplication (K-28) runs per module as prologue + channel-major bmm + epilogue, and with
LAYER_FUSE=pair / XLAYER / MSA_FUSE the glue around the bmm sits in the compiled graphs `_tm_prologue`, `_tm_mid`
(epilogue + residual + next prologue), `_tm_epilogue_res`, `_tail_plus_pro` and `_msa_mtr_opm_pro` (patches.py).
On trn2 (SDK 2.34, LNC=2, T1061 at N = 960) the two largest glue graphs take 23.6 and 19.2 ms per call, ~10x above
their HBM floor: the compiler round-trips the L^2 x c intermediates (LayerNorm output, projections, gate,
channel-major copies) through HBM. With this flag the glue runs in NKI kernels (boltz_neuron/trimul_nki_kernels.py):

* prologue  (`_tm_prologue`, and inside `_tail_plus_pro` / `_msa_mtr_opm_pro`): x read once; LayerNorm in SBUF
  (pair-major, fp32), PE transposes to channel-major, the four 128x128 projections on the PE, gate/mask on
  Scalar/Vector, a and b written once in the bmm layout [D, N*N], xn written once (channel-last; the epilogue's
  gate needs it).
* epilogue  (`_tm_epilogue`, `_tm_epilogue_res`): o read once (channel-major), PE transposes to pair-major,
  LayerNorm over channels, transposes back, output projection and gate projection on the PE with pair-major
  outputs, x sigmoid, + residual, z written once channel-last.
* mid       (`_tm_mid`): the epilogue + residual and the next prologue in one kernel; the z tile stays in SBUF
  between them (z is written once and not read back).

Same math as the port's graphs, including the precision points: LayerNorm in fp32 with one bf16 rounding
(torch-neuronx decomposes a bf16 native_layer_norm into an fp32 one plus a cast), bf16 x bf16 matmuls with fp32
accumulation rounded to bf16, sigmoid of the bf16 projection rounded to bf16, bf16 products/residual. The 0/1 pair
mask is applied when the p projection is rounded (bf16(p * m) == bf16(p) * m), so a/b equal the stock
(p * s) * m elementwise. Differences against the CPU bf16 graph functions come only from fp32 summation order
(LayerNorm statistics, 128-deep dot products), i.e. single bf16 ulps in a small fraction of elements.

Simulator (nki.simulate, LNC=2, real trn2 target, random weights, 3 padded tokens; tests/test_trimul_nki_sim.py):
    N    output   max-abs vs bf16 stock   rel-L2 vs bf16 stock   mismatched elements   rel-L2 vs fp32 (stock's)
    32   xn/a/b   1.6e-2 / 7.8e-3 / 1.6e-2  4.2e-5 / 1.0e-4 / 1.6e-4   5 / 54 / 64 of 131k   1.7e-3 / 3.4e-3 / 3.4e-3 (same)
    64   xn/a/b   3.9e-3 / 7.8e-3 / 7.8e-3  6.8e-6 / 4.0e-5 / 3.6e-5   11 / 70 / 71 of 524k  1.7e-3 / 3.4e-3 / 3.4e-3 (same)
    128  xn/a/b   7.8e-3 / 7.8e-3 / 1.6e-2  1.0e-5 / 4.4e-5 / 4.3e-5   41 / 328 / 355 of 2.1M  1.7e-3 / 3.4e-3 / 3.4e-3 (same)
    epilogue_res z: N = 32 0 mismatches; 64 22 of 524k (rel 2.8e-5); 128 80 of 2.1M (rel 2.8e-5); rel vs fp32 = stock's
    mid z/xn2/a2/b2: N = 128 rel 2.8e-5 / 4.0e-5 / 1.1e-4 / 9.7e-5 vs bf16 stock; vs fp32 equal to stock's
(max-abs values are one bf16 ulp of the largest |values|; the kernels' error against fp32 equals the stock bf16
graph's to 3 digits.)

Compile (neuronx-cc 2.29 via nki 0.8, trn2, LNC=2, no device; scripts/trimul_nki_check.py):
    prologue N = 416: 11 s, NEFF 0.67 MB;  N = 960: 48 s, NEFF 2.97 MB  (+ epilogue / mid: see the module notes on
    tutorial #80)

HBM traffic per call at N = 960 (NN = 921,600 pairs, bf16, c = 128; 236 MB per [NN, 128] tensor):
    prologue: x in, xn + a + b out                           = 0.94 GB
    epilogue_res: o + xn + res in, z out                     = 0.94 GB
    mid: o + xn + res in, z + xn2 + a2 + b2 out              = 1.65 GB   (vs 1.89 GB for epilogue_res + prologue)
    _tail_plus_pro: its torch part plus the prologue's 0.94 GB
At ~0.7 TB/s per logical core these are ~1.4 ms (prologue / epilogue) and ~2.4 ms (mid), against 19.2 ms
(#4, likely `_tm_mid`) and 23.6 ms (#3, likely `_tail_plus_pro`) measured per call.

Not yet validated on a device. Remaining for a trn2 window: time per call at N = 416 / 960 against the graphs above
(device profile), module error against fp32 on real weights (as K-28), and the calibrated/3 accuracy gate on the
20 targets.

Dispatch: the replaced graph functions run the kernels only for neuron tensors with B = 1, bf16 inputs and
weights, c = D = 128 and N*N a multiple of 128; anything else (CPU tensors, fp32, other shapes) runs the function
that was installed before (stock, or BOLTZ_NEURON_TRIMUL_LAYOUT's prologue), so CPU behaviour is unchanged. The
checks use static shape/dtype/device facts only (resolved while Dynamo traces; no environment reads in traced
code). Install mechanics as sp_trimul_layout: the slots are replaced in every loaded copy of patches and the
compiled trimul graphs are dropped.
"""

import os
import sys

import torch

from boltz_neuron.sp_tuning import register

_CACHES = ("_TM_COMPILED", "_XLAYER_COMPILED", "_MSA_COMPILED")
_SLOTS = ("_tm_prologue", "_tm_epilogue", "_tm_epilogue_res", "_tm_mid")
_ORIG = "_sp_trimul_nki_orig"
C_SUPPORTED = 128

# Kernel provider: name -> callable taking the kernels' flat tensors, set by install(): LNC-indexed wrap_nki callers
# on device; tests inject nki.simulate or a torch emulation. No call counters here: these functions run while Dynamo
# traces, so a Python side effect would only count traces.
KERNELS = {}


def _nki_kernels(lnc):
    """wrap_nki callers of the three kernels for an LNC-wide launch (ImportError without the Neuron SDK)."""
    from torch_neuronx import wrap_nki
    from boltz_neuron import trimul_nki_kernels as K

    return {name: wrap_nki(getattr(K, name))[lnc] for name in ("trimul_prologue", "trimul_epilogue", "trimul_mid")}


def supported(x, *tensors, device_types=("neuron",)):
    """Static facts only: device, batch 1, bf16, c = 128, N*N % 128 == 0 (x is [1, N, N, c])."""
    if x.device.type not in device_types or x.dim() != 4 or x.shape[0] != 1 or x.shape[-1] != C_SUPPORTED:
        return False
    if (x.shape[1] * x.shape[2]) % 128 or x.dtype != torch.bfloat16:
        return False
    return all(t.dtype == torch.bfloat16 for t in tensors)


_DEVICE_TYPES = ("neuron",)   # tests set ("cpu",) together with an emulated KERNELS


def _ok(x, *tensors):
    return bool(KERNELS) and supported(x, *tensors, device_types=_DEVICE_TYPES)


def _pairs(x):
    return x.reshape(x.shape[1] * x.shape[2], x.shape[3])


def _cm(t, x):
    """[D, NN] kernel output -> the [B*D, N, N] bmm layout (a view)."""
    return t.view(t.shape[0], x.shape[1], x.shape[2])


def make_slots(orig):
    """NKI versions of the four graph functions; `orig` maps slot name -> the function they replace (fallback)."""

    def tm_prologue(x, mask, ln_w, ln_b, w_p, w_g):
        if not (_ok(x, mask, ln_w, ln_b, w_p, w_g) and w_p.shape[0] == 2 * C_SUPPORTED and mask.numel() == x.shape[1] * x.shape[2]):
            return orig["_tm_prologue"](x, mask, ln_w, ln_b, w_p, w_g)
        xn, a, b = KERNELS["trimul_prologue"](_pairs(x), mask.reshape(-1).contiguous(), ln_w, ln_b, w_p, w_g)
        return xn.view(x.shape), _cm(a, x), _cm(b, x)

    def _epi_ok(o_cm, xn, ln_w, ln_b, w_po, w_go, *rest):
        return (_ok(xn, o_cm, ln_w, ln_b, w_po, w_go, *rest) and o_cm.dim() == 3 and o_cm.shape[0] == C_SUPPORTED
                and w_po.shape[0] == C_SUPPORTED)

    def tm_epilogue(o_cm, xn, ln_w, ln_b, w_po, w_go):
        if not _epi_ok(o_cm, xn, ln_w, ln_b, w_po, w_go):
            return orig["_tm_epilogue"](o_cm, xn, ln_w, ln_b, w_po, w_go)
        z = KERNELS["trimul_epilogue"](o_cm.reshape(o_cm.shape[0], -1).contiguous(), _pairs(xn), ln_w, ln_b, w_po, w_go)
        return z.view(xn.shape)

    def tm_epilogue_res(o_cm, xn, ln_w, ln_b, w_po, w_go, res):
        if not (_epi_ok(o_cm, xn, ln_w, ln_b, w_po, w_go, res) and res.shape == xn.shape):
            return orig["_tm_epilogue_res"](o_cm, xn, ln_w, ln_b, w_po, w_go, res)
        z = KERNELS["trimul_epilogue"](o_cm.reshape(o_cm.shape[0], -1).contiguous(), _pairs(xn), ln_w, ln_b, w_po,
                                       w_go, res=_pairs(res))
        return z.view(xn.shape)

    def tm_mid(o_cm, xn, ln_w, ln_b, w_po, w_go, res, mask, ln_w2, ln_b2, w_p2, w_g2):
        if not (_epi_ok(o_cm, xn, ln_w, ln_b, w_po, w_go, res, mask, ln_w2, ln_b2, w_p2, w_g2)
                and res.shape == xn.shape and w_p2.shape[0] == 2 * C_SUPPORTED and mask.numel() == xn.shape[1] * xn.shape[2]):
            return orig["_tm_mid"](o_cm, xn, ln_w, ln_b, w_po, w_go, res, mask, ln_w2, ln_b2, w_p2, w_g2)
        z, xn2, a2, b2 = KERNELS["trimul_mid"](o_cm.reshape(o_cm.shape[0], -1).contiguous(), _pairs(xn), ln_w, ln_b,
                                               w_po, w_go, _pairs(res), mask.reshape(-1).contiguous(), ln_w2, ln_b2,
                                               w_p2, w_g2)
        return z.view(xn.shape), xn2.view(xn.shape), _cm(a2, xn), _cm(b2, xn)

    return {"_tm_prologue": tm_prologue, "_tm_epilogue": tm_epilogue, "_tm_epilogue_res": tm_epilogue_res,
            "_tm_mid": tm_mid}


def _patch_modules():
    mods = []
    for name in ("patches", "boltz_neuron.patches"):
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "_tm_prologue") and mod not in mods:
            mods.append(mod)
    if not mods:
        import boltz_neuron.patches as mod
        mods.append(mod)
    return mods


def install(kernels=None):
    """Replace the four trimul graph functions in every loaded patches copy; return how many copies were patched.
    `kernels`: name -> callable (default: the NKI kernels at this process's LNC; ImportError without the SDK)."""
    if kernels is None:
        kernels = _nki_kernels(int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2") or "2"))
    KERNELS.clear()
    KERNELS.update(kernels)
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


# Same hook as BOLTZ_NEURON_TRIMUL_LAYOUT ("sampler-inner", first in apply_patches, trimul patches in place); order 1
# so that with both flags this wraps the bmm-layout prologue (its fallback for unsupported calls).
@register("BOLTZ_NEURON_TRIMUL_NKI", "sampler-inner",
          "split trimul glue (prologue, epilogue, _tm_mid) as NKI kernels: one HBM read/write per tensor", order=1)
def _install(_value: str) -> str:
    n = install()
    return (f"split trimul prologue/epilogue/_tm_mid -> NKI kernels (LNC={os.environ.get('NEURON_LOGICAL_NC_CONFIG', '2')}; "
            f"neuron bf16 c=128 only, else the previous path; {n} patches module(s))")
