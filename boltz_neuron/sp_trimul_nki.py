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
* `_tm_mid` (epilogue + residual + next prologue): by default the two kernels above in the one graph (z goes
  through HBM between them); BOLTZ_NEURON_TRIMUL_NKI=fused runs it as one kernel, trimul_mid, with the z tile kept
  in SBUF (z written once and not read back; 13% less HBM traffic, but it pipelines worse, see below).

Same math as the port's graphs, including the precision points: LayerNorm in fp32 with one bf16 rounding
(torch-neuronx decomposes a bf16 native_layer_norm into an fp32 one plus a cast), bf16 x bf16 matmuls with fp32
accumulation rounded to bf16, sigmoid of the bf16 projection rounded to bf16, bf16 products/residual. The 0/1 pair
mask is applied when the p projection is rounded (bf16(p * m) == bf16(p) * m), so a/b equal the stock
(p * s) * m elementwise. Differences against the CPU bf16 graph functions come only from fp32 summation order
(LayerNorm statistics, 128-deep dot products), i.e. single bf16 ulps in a small fraction of elements.

Simulator (nki.simulate, LNC=2, trn2 target, random weights, 3 padded tokens; tests/test_trimul_nki_sim.py), against
the CPU bf16 stock function (mismatched = fraction of elements that differ):
    N    output   max-abs                   rel-L2                     mismatched
    32   xn/a/b   1.6e-2 / 7.8e-3 / 1.6e-2  4.2e-5 / 1.0e-4 / 1.6e-4  3.8e-5 / 4.1e-4 / 4.9e-4
    48   xn/a/b   9.8e-4 / 3.9e-3 / 7.8e-3  1.8e-6 / 2.5e-5 / 3.8e-5  1.0e-5 / 8.5e-5 / 7.8e-5
    64   xn/a/b   3.9e-3 / 7.8e-3 / 7.8e-3  6.8e-6 / 4.0e-5 / 3.6e-5  2.1e-5 / 1.3e-4 / 1.4e-4
    128  xn/a/b   7.8e-3 / 7.8e-3 / 1.6e-2  1.0e-5 / 4.4e-5 / 4.3e-5  2.0e-5 / 1.6e-4 / 1.7e-4
    rel-L2 against the same function in fp32: xn 1.66e-3, a/b 3.39e-3 - 3.41e-3, equal to the stock bf16's to 3-4
    digits at every N (N = 32 a: 3.403e-3 vs stock 3.402e-3)
    epilogue_res z, N = 32 / 48 / 64 / 128: rel-L2 0 / 2.6e-5 / 2.9e-5 / 2.8e-5, mismatched 0 / 1.4e-5 / 4.2e-5 / 3.8e-5
    epilogue (no residual), N = 32 / 48 / 64 / 128: rel-L2 2.1e-6 / 1.0e-5 / 4.3e-5 / 3.8e-5; vs fp32 = stock's
    trimul_mid z / xn2 / a2 / b2, N = 128: rel-L2 2.8e-5 / 4.0e-5 / 1.1e-4 / 9.7e-5; vs fp32 = stock's (3 digits)
    pair chain (prologue, bmm, _tm_mid, bmm, epilogue_res through the installed functions, split and fused mid):
    N = 32 / 64 rel-L2 1.8e-3 / 1.8e-3 vs the bf16 stock chain (bf16 noise re-rounded through two bmm + LayerNorm);
    vs fp32 4.734e-3 / 4.869e-3, stock 4.735e-3 / 4.871e-3.
(max-abs is one or two bf16 ulps of the largest |values|.)

Compile for trn2, LNC=2, no device (neuronx-cc 2.29 via nki 0.8, SDK 2.34; scripts/trimul_nki_bench.py):
    standalone kernels (NKI trace + neuronx-cc, NEFF):
        trimul_prologue        N = 416: 3.4 + 6.3 s, 0.66 MB     N = 960: 22.3 + 34.9 s, 2.95 MB
        trimul_epilogue(res)   N = 416: 4.4 + 4.7 s, 0.71 MB     N = 960: 24.5 + 21.9 s, 3.22 MB
        trimul_mid             N = 416: 7.6 + 10.3 s, 1.24 MB    N = 960: 40.2 + 36.2 s, 6.03 MB
    the five graphs (_tm_prologue, _tm_mid, _tm_epilogue_res, _tm_epilogue, _tail_plus_pro) through
    torch.compile(backend="neuron") in compile-only mode, one process (all 5 NEFFs built):
        stock        N = 416: 28 s, NEFFs 0.49-1.90 MB     N = 960: 134 s, NEFFs 1.81-8.10 MB
        nki (split)  N = 416: 44 s, NEFFs 0.67-2.32 MB     N = 960: 142 s, NEFFs 3.00-7.99 MB
        nki fused    N = 416: 43 s, NEFFs 0.67-2.32 MB     N = 960: 162 s, NEFFs 3.00-7.99 MB

HBM traffic per call at N = 960 (NN = 921,600 pairs, bf16, c = 128; 236 MB per [NN, 128] tensor):
    prologue: x in, xn + a + b out                           = 0.94 GB
    epilogue_res: o + xn + res in, z out                     = 0.94 GB
    _tm_mid: split 1.89 GB; fused (o + xn + res in, z + xn2 + a2 + b2 out) 1.65 GB
    _tail_plus_pro: its torch part plus the prologue's 0.94 GB
At ~0.7 TB/s per logical core that is ~1.3 ms per kernel (split `_tm_mid` 2.7 ms, fused 2.4 ms) against 19.2 ms (#4,
likely `_tm_mid`) and 23.6 ms (#3, likely `_tail_plus_pro`) measured per call. The kernels will not reach that floor: in
walrus' perf_sim model (k24_offline_engines from sp-k24-static, per its notes 1.5-2.1x optimistic), N = 416, one core
of the LNC=2 pair, prologue 808 us, epilogue_res 658 us, fused trimul_mid 2274 us; Vector and Scalar are both
~90% busy (per 512-pair chunk ~13 full-tile elementwise passes: LayerNorm statistics and affine, PSUM evacuations,
mask, sigmoid, gate product), DMA queues ~40%. The fused mid kernel is slower than the two kernels in sequence
(PSUM/SBUF pressure, PE and DMA wait on buffer reuse), hence split by default. Assigning the SBUF-only products to
GpSimd (idle) made it worse in the model (Pool ~5-10x slower per bf16 tile op: prologue 2119 us). Extrapolated by
pair count (x5.3) to N = 960: prologue ~4.3 ms, split `_tm_mid` ~7.8 ms in the model (~3x the HBM floor), before
its optimism.

On a device (trn2.3xlarge, SDK 2.34, LNC=2, one core; window 10.5 extra time 2026-12-10, tutorial #80; ms per call,
scripts/trimul_nki_bench.py --phase bench, real layer-0 weights):
    N    mode       pro    mid    epires  tailpro   pair-chain update rel-L2 vs fp32
    416  stock      2.55   4.30   1.90    5.08      6.94e-3
    416  nki        1.81   3.21   1.27    5.32      7.44e-3
    416  nki_fused  1.81   3.33   1.26    5.31      7.44e-3
    960  stock     10.91  19.43   7.20   23.98      6.55e-3
    960  nki        8.69  15.88   5.85   28.39      6.99e-3
    960  nki_fused  8.67  16.51   5.84   28.37      6.99e-3
The kernels are ~2x the model above, and `_tail_plus_pro` gets SLOWER with the NKI prologue inside it (+4.4 ms at
N = 960: the stock graph fuses the layer tail with the prologue's LayerNorm; with a custom call in the middle the tail's
z goes to HBM and the graph pipelines worse). The XLAYER trunk runs one `_tail_plus_pro`, one `_tm_mid` and one
`_tm_epilogue_res` per layer, so with the NKI prologue inside `_tail_plus_pro` the glue per layer was 50.6 -> 50.7 ms
at N = 960 (20-target rows: 1.000x the tuned row; T1061 +0.8 %). Hence BOLTZ_NEURON_TRIMUL_NKI_TAIL:
    stock (default)  `_tail_plus_pro` keeps the previous prologue (stock, or TRIMUL_LAYOUT's) inside its graph; the
                     kernels run in `_tm_prologue` (first layer), `_tm_mid` and `_tm_epilogue_res`. Expected from the
                     table: 50.6 -> 46.3 ms per layer at N = 960 (fused mid; 45.7 split), 11.3 -> 9.7 ms at N = 416.
    nki              the NKI prologue inside `_tail_plus_pro` as well (the 2026-12-10 behaviour).
Read once, at install.

The MSA layer's fused graph `_msa_mtr_opm_pro` (MSA transition + outer product mean + the trimul_out prologue, K-52;
16 calls per prediction) has the same problem: it calls the module-global `_tm_prologue`, so with the kernels installed
it ran the NKI prologue inside its graph. Window 11's T1061 trace has that graph at 135.6 ms per call, against 117.5 ms
before the kernels (+0.29 s per prediction; tutorial #79). Hence BOLTZ_NEURON_TRIMUL_NKI_MSA:
    stock (default)  `_msa_mtr_opm_pro` keeps the previous prologue: the same code object with the replaced
                     `_tm_prologue` bound in its globals, so the traced graph and its source locations should be the
                     stock graph's (expected: the pre-kernel NEFF cache entry; to be confirmed by the next off-box warm).
    nki              the NKI prologue inside `_msa_mtr_opm_pro` (window 11's behaviour).
Read once, at install.

Dispatch: the replaced graph functions run the kernels only for neuron tensors with B = 1, bf16 inputs and
weights, c = D = 128 and N*N a multiple of 128; anything else (CPU tensors, fp32, other shapes) runs the function
that was installed before (stock, or BOLTZ_NEURON_TRIMUL_LAYOUT's prologue), so CPU behaviour is unchanged. The
checks use static shape/dtype/device facts only (resolved while Dynamo traces; no environment reads in traced
code). Install mechanics as sp_trimul_layout: the slots are replaced in every loaded copy of patches and the
compiled trimul graphs are dropped.
"""

import functools
import os
import sys

import torch

from boltz_neuron.sp_tuning import register

_CACHES = ("_TM_COMPILED", "_XLAYER_COMPILED", "_MSA_COMPILED")
_SLOTS = ("_tm_prologue", "_tm_epilogue", "_tm_epilogue_res", "_tm_mid")
_ORIG = "_sp_trimul_nki_orig"
_TAIL = "_tail_plus_pro"        # the XLAYER graph: layer tail + the next trimul_out prologue (patches.py K-52)
TAIL_MODES = ("stock", "nki")
_MSA = "_msa_mtr_opm_pro"     # the MSA layer graph: MSA transition + OPM + trimul_out prologue (K-52)
MSA_MODES = ("stock", "nki")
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
MID_MODES = ("split", "fused")
RSTD_MODES = ("act", "dve")     # = trimul_nki_kernels.RSTD_MODES (that module needs the Neuron SDK)


def _ok(x, *tensors):
    return bool(KERNELS) and supported(x, *tensors, device_types=_DEVICE_TYPES)


def _pairs(x):
    return x.reshape(x.shape[1] * x.shape[2], x.shape[3])


def _cm(t, x):
    """[D, NN] kernel output -> the [B*D, N, N] bmm layout (a view)."""
    return t.view(t.shape[0], x.shape[1], x.shape[2])


def make_slots(orig, mid="split"):
    """NKI versions of the four graph functions; `orig` maps slot name -> the function they replace (fallback).
    mid: "split" (`_tm_mid` = epilogue(res) kernel + prologue kernel) or "fused" (the one-kernel trimul_mid)."""
    if mid not in MID_MODES:
        raise ValueError(f"mid={mid!r}: one of {MID_MODES}")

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
        o2, m2 = o_cm.reshape(o_cm.shape[0], -1).contiguous(), mask.reshape(-1).contiguous()
        if mid == "fused":
            z, xn2, a2, b2 = KERNELS["trimul_mid"](o2, _pairs(xn), ln_w, ln_b, w_po, w_go, _pairs(res), m2, ln_w2,
                                                   ln_b2, w_p2, w_g2)
        else:   # two kernels in the one graph: z goes through HBM once more (236 MB at N = 960), pipelines better
            z = KERNELS["trimul_epilogue"](o2, _pairs(xn), ln_w, ln_b, w_po, w_go, res=_pairs(res))
            xn2, a2, b2 = KERNELS["trimul_prologue"](z, m2, ln_w2, ln_b2, w_p2, w_g2)
        return z.view(xn.shape), xn2.view(xn.shape), _cm(a2, xn), _cm(b2, xn)

    return {"_tm_prologue": tm_prologue, "_tm_epilogue": tm_epilogue, "_tm_epilogue_res": tm_epilogue_res,
            "_tm_mid": tm_mid}


def make_tail_plus_pro(mod, prologue):
    """`_tail_plus_pro` of patches module `mod` with `prologue` in place of the module's (global) `_tm_prologue`:
    the same graph as stock's (patches.py K-52) when `prologue` is the function NKI replaced."""

    def tail_plus_pro(s, z, mask, pm, w_tail, w_pro):
        s2, z2 = mod._layer_tail(w_tail, s, z, mask)
        xn, a, b = prologue(z2, pm, *w_pro)
        return s2, z2, xn, a, b

    return tail_plus_pro


def with_prologue(fn, prologue):
    """`fn` (a patches graph function that calls the module-global `_tm_prologue`) with `prologue` bound in its place.
    Same code object, so Dynamo traces stock's graph with stock's source locations. Globals are a snapshot taken at
    install; the compiled-graph caches are shared dict objects."""
    import types
    g = dict(fn.__globals__)
    g["_tm_prologue"] = prologue
    new = types.FunctionType(fn.__code__, g, fn.__name__, fn.__defaults__, fn.__closure__)
    new.__kwdefaults__, new.__qualname__, new.__doc__ = fn.__kwdefaults__, fn.__qualname__, fn.__doc__
    new.__module__ = fn.__module__
    new.__wrapped__ = fn
    return new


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


def install(kernels=None, mid="split", tail="stock", msa="stock", rstd="act"):
    """Replace the four trimul graph functions in every loaded patches copy; return how many copies were patched.
    `kernels`: name -> callable (default: the NKI kernels at this process's LNC; ImportError without the SDK).
    `mid`: how `_tm_mid` runs (make_slots). `tail`: "stock" = `_tail_plus_pro` keeps the previous prologue inside
    its graph (faster on the device, see the module docstring); "nki" = the NKI prologue there too. `msa`: the same
    choice for the MSA layer graph `_msa_mtr_opm_pro`. `rstd`: the kernels' LayerNorm 1 / sqrt, "act" (ACT rsqrt) or
    "dve" ((var + eps) ^ -0.5 on DVE, no ACT table switch to the gate sigmoid; trimul_nki_kernels.RSTD_MODES); "act"
    calls the kernels exactly as before."""
    if rstd not in RSTD_MODES:
        raise ValueError(f"rstd={rstd!r}: one of {RSTD_MODES}")
    if mid not in MID_MODES:
        raise ValueError(f"mid={mid!r}: one of {MID_MODES}")
    if tail not in TAIL_MODES:
        raise ValueError(f"tail={tail!r}: one of {TAIL_MODES}")
    if msa not in MSA_MODES:
        raise ValueError(f"msa={msa!r}: one of {MSA_MODES}")
    if kernels is None:
        kernels = _nki_kernels(int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2") or "2"))
    if rstd != "act":
        kernels = {k: functools.partial(f, rstd=rstd) for k, f in kernels.items()}
    KERNELS.clear()
    KERNELS.update(kernels)
    n = 0
    for mod in _patch_modules():
        if getattr(mod, _ORIG, None) is None:
            orig = {s: getattr(mod, s) for s in _SLOTS}
            if tail == "stock" and hasattr(mod, _TAIL):
                orig[_TAIL] = getattr(mod, _TAIL)
            if msa == "stock" and hasattr(mod, _MSA):
                orig[_MSA] = getattr(mod, _MSA)
            setattr(mod, _ORIG, orig)
            for s, fn in make_slots(orig, mid).items():
                setattr(mod, s, fn)
            if _TAIL in orig:
                setattr(mod, _TAIL, make_tail_plus_pro(mod, orig["_tm_prologue"]))
            if _MSA in orig:
                setattr(mod, _MSA, with_prologue(orig[_MSA], orig["_tm_prologue"]))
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
# Value: "fused" runs `_tm_mid` as the one-kernel trimul_mid; any other "on" value (1, split, ...) as two kernels.
@register("BOLTZ_NEURON_TRIMUL_NKI", "sampler-inner",
          "split trimul glue (prologue, epilogue, _tm_mid) as NKI kernels: one HBM read/write per tensor", order=1)
def _install(value: str) -> str:
    mid = "fused" if value.strip().lower() == "fused" else "split"
    tail = os.environ.get("BOLTZ_NEURON_TRIMUL_NKI_TAIL", "stock").strip().lower() or "stock"
    msa = os.environ.get("BOLTZ_NEURON_TRIMUL_NKI_MSA", "stock").strip().lower() or "stock"
    rstd = os.environ.get("BOLTZ_NEURON_TRIMUL_NKI_RSTD", "act").strip().lower() or "act"
    n = install(mid=mid, tail=tail, msa=msa, rstd=rstd)
    return (f"split trimul prologue/epilogue/_tm_mid -> NKI kernels (_tm_mid {mid}; _tail_plus_pro prologue {tail}; "
            f"_msa_mtr_opm_pro prologue {msa}; LayerNorm rstd {rstd}; "
            f"LNC={os.environ.get('NEURON_LOGICAL_NC_CONFIG', '2')}; neuron bf16 c=128 only, else the previous path; "
            f"{n} patches module(s))")
