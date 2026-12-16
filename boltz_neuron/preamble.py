"""
boltz_neuron.preamble -- apply the validated Inferentia2 configuration, then run Boltz-2.

Import this module (or run `python -m boltz_neuron`) BEFORE boltz builds its model. It:

  1. Patches torch.load for the Boltz checkpoint (weights_only=False + omegaconf allowlist).
  2. Applies the bf16 patch set (patches.apply_patches / apply_load_patches) so Boltz runs in
     bf16 with dtype propagation that is safe under torch.compile.
  3. Installs the Inferentia2 RNG workaround (random tensors drawn on CPU; see WORKAROUND(gen2-rng)).
  4. Patches the inference featurizer's max_tokens so the token axis is rounded up to the next
     multiple of BOLTZ_NEURON_PAD (default 32; see the PAD comment below), and moves the two
     token counts that do not compile (768, 896) to the next shape that does. Pad tokens are
     masked.
  5. Drops the unused `disto_target` feature (a [N,N,1,64] fp32 training target that no
     inference module reads).
  6. Feeds `ref_space_uid % 256` so the atom encoder's same-residue mask stays exact in bf16.
  7. Enables the bundled AOTAutograd cache, and optionally (BOLTZ_NEURON_PRECOMPILE=1) dynamo
     precompile, so new processes skip re-lowering / re-tracing the diffusion model.
  8. Hooks Boltz2.load_from_checkpoint so that AFTER the model is built it is:
       - forced to fk_steering OFF (unless BOLTZ_NEURON_STEERING=on),
       - wrapped with torch.compile(score_model, backend="neuron") under inference_mode,
       - cast to bf16 and moved to the neuron device.

Config via env (defaults = the validated configuration); see README "Configuration":
  NEURON_PLATFORM_TARGET_OVERRIDE  (SDK 2.33: leave unset; Beta 5: set to inf2 before import)
  BOLTZ_NEURON_PAD (32), BOLTZ_NEURON_PAD_MAX_ADD (-1 = no limit), BOLTZ_NEURON_DTYPE (bf16),
  BOLTZ_NEURON_BAD_SHAPES (768=832,896=928), BOLTZ_NEURON_WRITER_CPU (1),
  BOLTZ_NEURON_COMPILE_STRUCTURE (1), BOLTZ_NEURON_AOT_CACHE (1), BOLTZ_NEURON_PRECOMPILE (0),
  BOLTZ_NEURON_NUM_THREADS (2, precompile only), BOLTZ_NEURON_DROP_DISTO (1),
  BOLTZ_NEURON_UID_WRAP (1), BOLTZ_NEURON_STEERING (off)

Validated: Neuron SDK 2.33 torch-neuronx DLAMI (torch 2.14.0 / torch-neuronx 2.14.3 / neuronx-cc
2.28.7631 / nki 0.7.0) on inf2.xlarge (runtime) and inf2.8xlarge / inf2.24xlarge (compiling).
Earlier: PyTorch Native Beta 5 (torch 2.12.1 / torch-neuronx 2.12.3 / neuronx-cc 2.27.2878).
"""
import os
import sys

# patches.py ships alongside this module.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# Dynamo precompile (opt-in): skip dynamo tracing entirely on repeat shapes. Must be decided BEFORE
# torch is imported -- torch reads TORCH_CACHING_PRECOMPILE at import, and torch_neuronx applies its
# precompile patches at import as well.
PRECOMPILE = os.environ.get("BOLTZ_NEURON_PRECOMPILE", "0") in ("1", "true", "on")
if PRECOMPILE:
    os.environ["TORCH_CACHING_PRECOMPILE"] = "1"


def _torch_neuronx_version():
    try:
        from importlib.metadata import version
        return tuple(int(x) for x in version("torch-neuronx").split(".")[:2])
    except Exception:
        return (0, 0)


# Neuron SDK 2.33 (torch-neuronx 2.14) on Inferentia2. Both settings are read once, when torch_neuronx
# loads, so they are made here, before torch is imported:
#  - int64 tensors: the default "native" mode passes int64 to the compiler as 64-bit integers, and on
#    Inferentia2 some eager int64 ops then return wrong values (e.g. torch.where on a [1,64,64] int64
#    tensor; Boltz-2's relative-position one_hot fails with "Class values must be non-negative").
#    "packed" mode computes on the low 32 bits, which holds every int64 value Boltz-2 uses.
#  - NEURON_PLATFORM_TARGET_OVERRIDE=inf2 is not needed (the runtime reports inf2 as "trn1"), and with
#    it set torch-neuronx 2.14 selects the NeuronCore-v3 RNG kernel, which asserts on Inferentia2.
os.environ.setdefault("NEURON_SCRATCHPAD_PAGE_SIZE", "2048")
_TNX = _torch_neuronx_version()
if _TNX >= (2, 14):
    os.environ.setdefault("TORCH_NEURONX_INT64_MODE", "packed")
    if os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE", "").lower() in ("inf2", "trn1", "gen2"):
        os.environ.pop("NEURON_PLATFORM_TARGET_OVERRIDE")


def _instance_type():
    try:
        return open("/sys/devices/virtual/dmi/id/product_name").read().strip()
    except Exception:
        return ""


# Trainium2. trn2 defaults to LNC=2 (4 logical cores, 24 GB HBM each). With SDK 2.33 one compiled graph in
# the diffusion model is wrong at LNC=2 for some atom counts unless it is split (WORKAROUND(lnc2-atom-fusion)
# in patches.py; found while chasing 1.6-2.2 A vs 0.6-0.9 A CA-RMSD on real proteins). The package keeps
# the trn2 default LNC=2 and turns that split on. Set NEURON_LOGICAL_NC_CONFIG=1 for 8 x 12 GB cores
# (more throughput below ~700 tokens). LNC is read when the runtime starts, so this runs before torch.
INSTANCE = _instance_type()
if INSTANCE.startswith("trn2"):
    if os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2") == "2":
        os.environ.setdefault("BOLTZ_NEURON_ATOM_GRAPH_BREAK", "1")
        # K-24 NKI triangle attention: validated on trn2 at LNC=2 (accuracy vs crystal unchanged, 1.4-2.1x more
        # structures/s at ds=1 for 384-682 tokens). Not tested on inf2 or at LNC=1. BOLTZ_NEURON_TRI_ATTN=stock disables.
        os.environ.setdefault("BOLTZ_NEURON_TRI_ATTN", "k24")
        # K-28 triangle multiplication: compiled prologue + channel-major bmm + compiled epilogue (1.4-1.6x per
        # module at 384-704 tokens vs op-by-op eager, closer to fp32). BOLTZ_NEURON_TRIMUL=eager disables.
        os.environ.setdefault("BOLTZ_NEURON_TRIMUL", "split")
        # K-31: fewer, larger graphs per Pairformer layer (layer tail + trimul pair fused). +5-18% structures/h.
        os.environ.setdefault("BOLTZ_NEURON_LAYER_FUSE", "pair")
        # K-35: the diffusion sampler's per-step rigid alignment as one device graph (Horn quaternion, no 3x3 SVD,
        # no host sync) + the sigma schedule on the host. +1.5-8% structures/h, accuracy unchanged.
        # BOLTZ_NEURON_DEVICE_ALIGN=0 restores stock.
        os.environ.setdefault("BOLTZ_NEURON_DEVICE_ALIGN", "1")
        # K-52: graph partition search. Each trunk layer's tail graph also runs the next layer's triangle-multiplication
        # prologue; the MSA layer's transition + outer product mean + pair prologue are one graph. Together +4.3-4.7%
        # structures/h at ds=1 (192-704 tokens), +1.8% at ds=25, accuracy unchanged. =0 restores K-31/K-38 layout.
        os.environ.setdefault("BOLTZ_NEURON_XLAYER", "1")
        os.environ.setdefault("BOLTZ_NEURON_MSA_FUSE", "1")
        # K-51: do not keep the confidence module's pae/pde logits (unused at inference; 3.4 GB at 1,024 tokens x 25
        # samples). Restores the 25-sample size limit (1,120 tokens on one core). Outputs byte-identical.
        os.environ.setdefault("BOLTZ_NEURON_DROP_CONF_LOGITS", "1")
        # K-62: packed triangle-attention core (4 rows row-tiled on the PE) for inputs up to BOLTZ_NEURON_K62_MAX_N (512)
        # tokens; the attention_cte fork above that. +9% structures/h at 192 tokens, +6% at 384 (ds=1), +5% at 384 x 25
        # samples; no change from 544 tokens; crystal accuracy unchanged. BOLTZ_NEURON_K62=0 disables.
        os.environ.setdefault("BOLTZ_NEURON_K62", "1")
        # K-54: above 1,152 tokens the trunk uses the stock op-by-op layers (fewer large tensors live): one core fits
        # 1,408 tokens at 1 sample and 1,312 at 8 again (1,152 / 1,152 on the fast layers). Same results at or below
        # 1,152 (byte-identical). BOLTZ_NEURON_STOCK_ABOVE_N=0 disables.
        os.environ.setdefault("BOLTZ_NEURON_STOCK_ABOVE_N", "1152")
        # K-56/K-57: with an MSA the fast path fits less: stock layers above 1,024 tokens (MSA of 256-4,095 sequences) or
        # 512 tokens (>= 4,096 sequences), and the outer
        # product mean in 4-channel chunks above 512 tokens. One core then fits depth 2,048 x 1,216, 4,096 x 1,152,
        # 8,192 (Boltz default) x 1,024 tokens (was 1,024 / 832 / 576). No change without an MSA or at <= 512 tokens.
        os.environ.setdefault("BOLTZ_NEURON_STOCK_ABOVE_N_MSA", "1024")        # K-57: MSA of 256-4,095 sequences
        os.environ.setdefault("BOLTZ_NEURON_STOCK_ABOVE_N_MSA_DEEP", "512")    # K-57: MSA of >= 4,096 sequences
        os.environ.setdefault("BOLTZ_NEURON_OPM_CHUNK", "4")
        # Samples per diffusion call (2026-11-11, folding-neuron K-27, DP=4 throughput): with all samples in
        # one call the score model spills the [samples*heads, N, N] attention scores to HBM once N >= ~320.
        # Default: max_parallel_samples is a real cap, and at ds >= 16 calls run 5 samples for N >= 288 tokens
        # (+23-28% at 352-544 tokens, +8% at 704, and 448-704 tokens x 25 samples compile and fit) and all
        # samples below (192 tokens: full batch is 10% faster). ds <= 8 keeps --max_parallel_samples.
        # BOLTZ_FIX_MAX_PARALLEL_SAMPLES=0 / BOLTZ_NEURON_AUTO_MPS=0 restore stock Boltz chunking.
        os.environ.setdefault("BOLTZ_FIX_MAX_PARALLEL_SAMPLES", "1")
        if os.environ["BOLTZ_FIX_MAX_PARALLEL_SAMPLES"] == "1":
            os.environ.setdefault("BOLTZ_NEURON_AUTO_MPS", "1")
    elif os.environ.get("BOLTZ_NEURON_LNC1_KERNELS", "0") == "1":
        # K-29 experiment: the same kernels / defaults at LNC=1 (not validated as a default)
        os.environ.setdefault("BOLTZ_NEURON_TRI_ATTN", "k24")
        os.environ.setdefault("BOLTZ_NEURON_TRIMUL", "split")
        os.environ.setdefault("BOLTZ_NEURON_LAYER_FUSE", "pair")
        # K-37: device-side rigid alignment at LNC=1 too: +1.0-6.8% structures/h (8 workers), accuracy unchanged
        os.environ.setdefault("BOLTZ_NEURON_DEVICE_ALIGN", "1")
        os.environ.setdefault("BOLTZ_FIX_MAX_PARALLEL_SAMPLES", "1")
        if os.environ["BOLTZ_FIX_MAX_PARALLEL_SAMPLES"] == "1":
            os.environ.setdefault("BOLTZ_NEURON_AUTO_MPS", "1")

import torch
import torch.nn.functional as F

# Token-axis padding. On Inferentia2 one compiled graph in the diffusion model emits ~N*384 extra
# DMA descriptors unless N is a multiple of 32 (measured on every N tested, 54 of 54 from 186 to
# 1,088). Padding up to the next multiple of 32 (at most 31 masked tokens) removes them. Timed on
# an inf2.xlarge: 186->192 1.59x, 200->224 1.16x, 330->352 1.56x, 600->608 1.26x faster; 208->224
# and 464->480 within 2% (slightly slower). Net positive, so it is the default.
PAD = int(os.environ.get("BOLTZ_NEURON_PAD", "32"))
DTYPE = os.environ.get("BOLTZ_NEURON_DTYPE", "bf16")
COMPILE_STRUCTURE = os.environ.get("BOLTZ_NEURON_COMPILE_STRUCTURE", "1") not in ("0", "false", "no")
_STEERING_MODE = os.environ.get("BOLTZ_NEURON_STEERING", "off").lower()
# on / 1 / true: pass boltz's steering_args through unchanged (`--use_potentials` sets fk_steering and
#   physical_guidance_update together).
# nim: the NVIDIA Boltz-2 NIM's configuration -- fk_steering on, physical_guidance_update off,
#   contact_guidance_update on -- so GPU-vs-Neuron comparisons run the same steering work. Boltz's CLI cannot
#   express this combination.
STEERING = _STEERING_MODE in ("on", "1", "true", "nim")
STEERING_NIM = _STEERING_MODE == "nim"
PAD_MAX_ADD = int(os.environ.get("BOLTZ_NEURON_PAD_MAX_ADD", "-1"))

# WORKAROUND(trimul-shape): token counts at which the trunk's triangle-multiplication matmul
# ([128,N,N] x [128,N,N] bf16, with its slice+transpose prologue) exceeds neuronx-cc's 5M
# instruction limit (NCC_EBVF030) on inf2. Measured with the op alone, N = 640..1088 step 32:
# only 768 (18.9M instructions) and 896 (25.7M) fail; every other N compiles on a smooth curve.
# These are shape-specific code-generation blow-ups, not a size limit. Inputs that land on one are
# padded to the next shape that compiles. Validated on real proteins against the BOLTZ_TRIMUL_KCHUNK
# fallback: 768 -> 832 (two ~765-residue proteins, 0.15-0.21 A apart, 1.53x faster) and 896 -> 928
# (two ~890-residue proteins, 0.13-0.20 A apart; seed-to-seed spread is larger in both cases).
# Remove when the compiler handles these shapes. Override with BOLTZ_NEURON_BAD_SHAPES="" (off) or
# a comma list of bad=good pairs.
_BAD_SHAPES_DEFAULT = "768=832,896=928"
BAD_SHAPES = {
    int(a): int(b)
    for a, b in (p.split("=") for p in os.environ.get("BOLTZ_NEURON_BAD_SHAPES", _BAD_SHAPES_DEFAULT).split(",") if "=" in p)
}
DROP_DISTO = os.environ.get("BOLTZ_NEURON_DROP_DISTO", "1") in ("1", "true", "on")
TARGET = os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE", "")
_ACTIVE_DTYPE = {"bf16": torch.bfloat16, "fp32": torch.float32}.get(DTYPE, torch.bfloat16)


def _log(msg):
    print(f"[boltz-neuron] {msg}", flush=True)


def _install_gen2_rng_shim():
    """Random numbers on Inferentia2 (NeuronCore-v2).

    torch-neuronx's on-device RNG is an NKI kernel that needs NeuronCore-v3+. On inf2 the SDK 2.33
    release disables it (`_has_nki_rng = False`), and its fallback for an eager
    `torch.randn(..., device="neuron")` calls `torch.rand` on the device again, which recurses until
    Python's limit (the first symptom is an "Out of bounds access" NEFF error or a garbage tensor).
    Boltz-2 draws its diffusion noise in the eager sampler loop, so draw it on the CPU and copy it
    to the device: the same numbers for a given --seed, and no device RNG needed.
    WORKAROUND(gen2-rng). Remove when torch-neuronx has a working gen2 RNG fallback.
    """
    try:
        from torch_neuronx.python_ops.nki_kernels import rng_state as _rs
    except Exception as e:
        _log(f"gen2 RNG shim skipped: {e!r}")
        return
    if getattr(_rs, "_has_nki_rng", True):
        if any(g in TARGET.lower() for g in ("inf2", "trn1", "gen2")):
            # Older builds (PyTorch Native Beta 5) with the target override: the kernel exists but
            # rand_set_state asserts on gen2. Seeding is not needed for inference.
            _rs.set_rng_state = lambda *a, **k: None
            _log(f"gen2 RNG shim installed (set_rng_state disabled, target={TARGET})")
        return

    def _is_neuron(d):
        return d is not None and torch.device(d).type == "neuron"

    def _factory(orig):
        def f(*a, device=None, **k):
            if _is_neuron(device) and not torch.compiler.is_compiling():
                return orig(*a, device="cpu", **k).to(device)
            return orig(*a, device=device, **k)
        return f

    def _like(orig):
        def f(x, *a, device=None, **k):
            dev = device if device is not None else x.device
            if _is_neuron(dev) and not torch.compiler.is_compiling():
                return orig(x, *a, device="cpu", **k).to(dev)
            return orig(x, *a, device=device, **k)
        return f

    for name in ("randn", "rand", "randint"):
        setattr(torch, name, _factory(getattr(torch, name)))
    for name in ("randn_like", "rand_like"):
        setattr(torch, name, _like(getattr(torch, name)))
    _log("gen2 RNG shim installed (random tensors drawn on CPU, then moved to the device)")


def _install_pad_hook():
    """Round the token axis up to the next multiple of PAD at feature generation, then move any
    shape listed in BAD_SHAPES (see WORKAROUND(trimul-shape)) to its replacement."""
    if PAD <= 1 and not BAD_SHAPES:
        return
    try:
        import boltz.data.module.inferencev2 as _inf2
    except Exception as e:
        _log(f"pad hook skipped (no inferencev2): {e!r}")
        return
    _orig = _inf2.Boltz2Featurizer.process

    def _padded(self, tokenized, **kw):
        import math
        n = len(tokenized.tokens)
        mt = n
        if PAD > 1:
            up = int(math.ceil(n / PAD) * PAD)
            if up != n and (PAD_MAX_ADD < 0 or up - n <= PAD_MAX_ADD):
                mt = up
            elif up != n:
                _log(f"pad N {n}: next multiple of {PAD} is +{up - n} tokens (> {PAD_MAX_ADD}); running native")
        why = f"multiple of {PAD}"
        if mt in BAD_SHAPES:
            # WORKAROUND(trimul-shape): this token count does not compile; use the next good shape.
            why = f"N={mt} hits a compiler shape limit"
            mt = BAD_SHAPES[mt]
        if mt == n:
            return _orig(self, tokenized, **kw)
        kw["max_tokens"] = mt
        _log(f"pad N {n} -> {mt} (+{mt - n}, {why}; pad tokens masked)")
        return _orig(self, tokenized, **kw)

    _inf2.Boltz2Featurizer.process = _padded


def _install_drop_disto_hook():
    """Drop `disto_target` (a [N,N,1,64] fp32 distogram TRAINING target) from the features.

    The featurizer emits it but no inference module reads it, so it is dead HBM + host->device
    transfer that scales as N^2. Mirrors the Boltz-2 Neuron benchmark harness default
    (BOLTZ_DROP_DISTO_TARGET=1). Applied at the featurizer output so it never reaches collate or
    the device. Disable with BOLTZ_NEURON_DROP_DISTO=0.
    """
    if not DROP_DISTO:
        return
    try:
        import boltz.data.module.inferencev2 as _inf2
    except Exception as e:
        _log(f"disto drop skipped (no inferencev2): {e!r}")
        return
    _orig = _inf2.Boltz2Featurizer.process   # may already be the pad wrapper -- chain onto it

    def _no_disto(self, tokenized, **kw):
        feats = _orig(self, tokenized, **kw)
        if isinstance(feats, dict) and "disto_target" in feats:
            feats.pop("disto_target")
        return feats

    _inf2.Boltz2Featurizer.process = _no_disto
    _log("disto_target drop installed (dead inference feature)")


def _install_uid_wrap_hook():
    """Keep the atom encoder's same-residue mask exact in bf16 (inputs > 256 residues).

    AtomEncoder compares each query atom's `ref_space_uid` with its key-window atoms' uid after
    `to_keys(uid.float())`. Under bf16 `.float()` is bf16, which holds integers exactly only up
    to 256, so for > 256 residues neighbouring residue ids collide/round and the mask is wrong
    (CPU check: 7,544 of 26,670 pairs wrong at 384 residues). The uid is used ONLY for that
    equality, and a 128-atom key window spans far fewer than 256 residues, so `uid % 256` gives
    the identical mask while staying exact in bf16. Disable with BOLTZ_NEURON_UID_WRAP=0.
    """
    if os.environ.get("BOLTZ_NEURON_UID_WRAP", "1") in ("0", "false", "no") or DTYPE == "fp32":
        return
    try:
        import boltz.data.module.inferencev2 as _inf2
    except Exception as e:
        _log(f"uid wrap skipped (no inferencev2): {e!r}")
        return
    _orig = _inf2.Boltz2Featurizer.process

    def _wrap_uid(self, tokenized, **kw):
        feats = _orig(self, tokenized, **kw)
        if isinstance(feats, dict) and "ref_space_uid" in feats:
            feats["ref_space_uid"] = feats["ref_space_uid"] % 256
        return feats

    _inf2.Boltz2Featurizer.process = _wrap_uid
    _log("ref_space_uid %256 wrap installed (exact same-residue mask in bf16)")


# K-41 / K-63: write each prediction on a background thread (byte-identical files). Default on: +9-11% structures/h at
# 25 samples with 4 workers per trn2 device, ~0 at 1 sample (folding-neuron K-61). BOLTZ_NEURON_ASYNC_WRITE=0 disables.
_ASYNC_WRITE = os.environ.get("BOLTZ_NEURON_ASYNC_WRITE", "1") == "1"
_WRITE_POOL = None
_PENDING = []


def _install_writer_cpu_unpad():
    """WORKAROUND(nonzero-index): move each prediction to CPU before Boltz's writer unpads it.

    BoltzWriter does `coords[pad_mask.bool()]`. On inf2, torch.nonzero / boolean indexing on device
    returns the right number of rows but garbage index values at some lengths (all-true masks of
    5792, 5920, 5952, 5984, 6304, 6336 elements; 5,600-6,560 swept in steps of 32). The compiled
    scatter_add inside torch_neuronx's nonzero lowering corrupts the result; eager is correct.
    A 766-residue protein (5,948 atoms, padded to 5,952) crashed in the writer with
    "index 15856896 is out of bounds". The writer only formats output, so doing it on CPU costs
    nothing measurable. Remove when the Neuron nonzero lowering is fixed.
    Disable with BOLTZ_NEURON_WRITER_CPU=0.
    """
    if os.environ.get("BOLTZ_NEURON_WRITER_CPU", "1") in ("0", "false", "no"):
        return
    try:
        from boltz.data.write.writer import BoltzWriter
    except Exception as e:
        _log(f"writer CPU unpad skipped: {e!r}")
        return
    _orig = BoltzWriter.write_on_batch_end

    def _to_cpu(x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu()
        if isinstance(x, dict):
            return {k: _to_cpu(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(_to_cpu(v) for v in x)
        return x

    def _write(self, trainer, pl_module, prediction, batch_indices, batch, batch_idx, dataloader_idx):
        pred, bat = _to_cpu(prediction), batch
        if not _ASYNC_WRITE:
            return _orig(self, trainer, pl_module, pred, batch_indices, bat, batch_idx, dataloader_idx)
        # K-41: format + write on one background thread while the next item predicts (the device->host copy above
        # stays synchronous). One worker keeps the output order and the writer's counters single-threaded.
        global _WRITE_POOL
        if _WRITE_POOL is None:
            import atexit
            from concurrent.futures import ThreadPoolExecutor
            _WRITE_POOL = ThreadPoolExecutor(max_workers=1)
            atexit.register(_WRITE_POOL.shutdown, wait=True)
        _PENDING.append(_WRITE_POOL.submit(_orig, self, trainer, pl_module, pred, batch_indices, bat, batch_idx,
                                           dataloader_idx))
        while len(_PENDING) > 2:          # bound host memory: at most 2 predictions queued
            _PENDING.pop(0).result()

    _orig_epoch_end = BoltzWriter.on_predict_epoch_end

    def _epoch_end(self, trainer, pl_module):
        while _PENDING:                   # drain before the failed-count summary is printed
            _PENDING.pop(0).result()
        return _orig_epoch_end(self, trainer, pl_module)

    BoltzWriter.write_on_batch_end = _write
    BoltzWriter.on_predict_epoch_end = _epoch_end


def _install_trainer_hook():
    """Register a custom Lightning 'neuron' Accelerator and force the Trainer to use it.

    Boltz's CLI builds a Lightning Trainer with accelerator='gpu'; Lightning has no built-in
    neuron accelerator. Rather than fight it with accelerator='cpu' (which leaves tensors on
    CPU while the model is on neuron -> "input tensor is on cpu device, expected neuron"), we
    register a proper custom Accelerator reporting torch.device('neuron') and pass an explicit
    SingleDeviceStrategy(device=neuron). Lightning's device-transfer (move_data_to_device) is
    device-agnostic, so it then moves batches/model to the neuron device correctly.

    Two Lightning gotchas handled here:
      - strategy='auto' falls back to CPU for any non-CUDA/MPS accelerator -> pass the strategy
        explicitly with the neuron device.
      - precision='bf16-mixed' (boltz default) can assume cuda -> force '32-true' (we cast the
        model to bf16 ourselves, so no Lightning mixed-precision plugin is needed).
    """
    import torch
    import pytorch_lightning as pl
    from pytorch_lightning.accelerators import Accelerator, AcceleratorRegistry
    from pytorch_lightning.strategies import SingleDeviceStrategy

    _NEURON_DEV = torch.device("neuron", 0)

    class NeuronAccelerator(Accelerator):
        def setup_device(self, device): pass
        def teardown(self): pass
        @staticmethod
        def parse_devices(devices): return 1
        @staticmethod
        def get_parallel_devices(devices): return [torch.device("neuron", 0)]
        @staticmethod
        def auto_device_count(): return 1
        @staticmethod
        def is_available(): return True
        @staticmethod
        def name(): return "neuron"

    try:
        if "neuron" not in AcceleratorRegistry.available_accelerators():
            AcceleratorRegistry.register("neuron", NeuronAccelerator, description="AWS Neuron (PrivateUse1)")
    except Exception as e:
        _log(f"accelerator registry note: {e!r}")

    _orig_init = pl.Trainer.__init__

    def _init(self, *args, **kwargs):
        kwargs["accelerator"] = NeuronAccelerator()
        kwargs["devices"] = 1
        kwargs["strategy"] = SingleDeviceStrategy(device=_NEURON_DEV)
        kwargs["precision"] = "32-true"   # model is already bf16; no mixed-precision plugin
        return _orig_init(self, *args, **kwargs)

    pl.Trainer.__init__ = _init
    _log("Trainer -> custom NeuronAccelerator + SingleDeviceStrategy(neuron) + precision=32-true")


_FAST_INIT_STATE = None


def _install_fast_init():
    """Skip Boltz-2's random weight initialisation while a checkpoint is being loaded.

    Building the model calls boltz.model.layers.initialize.trunc_normal_init_ for ~470 weight matrices,
    each sampling scipy truncnorm on the CPU: ~16 s of a ~22 s checkpoint load, all overwritten by the
    checkpoint immediately after (load_from_checkpoint uses strict=True, so every weight is replaced).
    Inside load_from_checkpoint the init is a no-op; outside it (e.g. training) it is unchanged.
    Disable with BOLTZ_NEURON_FAST_INIT=0.
    """
    if os.environ.get("BOLTZ_NEURON_FAST_INIT", "1") != "1":
        return
    try:
        import boltz.model.layers.initialize as _init
    except Exception as e:
        _log(f"fast init skipped: {e!r}")
        return
    _orig = _init.trunc_normal_init_
    _state = {"loading": 0}

    def _trunc(weights, scale=1.0, fan="fan_in"):
        if _state["loading"]:
            return  # overwritten by the checkpoint
        return _orig(weights, scale=scale, fan=fan)

    _init.trunc_normal_init_ = _trunc
    # the module-level helpers call trunc_normal_init_ through the module global, so they follow
    return _state


def _install_load_hook():
    """Wrap Boltz2.load_from_checkpoint: steering off, compile score_model, cast+move."""
    from boltz.main import Boltz2
    _orig_load = Boltz2.load_from_checkpoint.__func__  # it's a classmethod

    def _hooked(cls, *args, **kwargs):
        # Force steering off unless explicitly enabled.
        sa = kwargs.get("steering_args")
        if sa is not None and not STEERING:
            # steering_args is a dict here (asdict). Flip the fk flag off.
            if isinstance(sa, dict):
                sa["fk_steering"] = False
                sa["physical_guidance_update"] = False
        elif sa is not None and STEERING_NIM and isinstance(sa, dict) and kwargs.get("affinity_mw_correction") is None:
            # Structure model only (the affinity model is loaded with steering off by boltz; leave it).
            sa["fk_steering"] = True
            sa["physical_guidance_update"] = False
            sa["contact_guidance_update"] = True
            _log("steering: NIM preset (fk_steering=True, physical_guidance_update=False, contact_guidance_update=True)")
        pa = kwargs.get("predict_args") or {}
        if isinstance(pa, dict) and pa:
            _log(f"predict_args: diffusion_samples={pa.get('diffusion_samples')} "
                 f"max_parallel_samples={pa.get('max_parallel_samples')}")
        if _FAST_INIT_STATE is not None and kwargs.get("strict", True):
            _FAST_INIT_STATE["loading"] += 1
        try:
            model = _orig_load(cls, *args, **kwargs)
        finally:
            if _FAST_INIT_STATE is not None and kwargs.get("strict", True):
                _FAST_INIT_STATE["loading"] -= 1
        model.eval()
        # compile_structure: wrap the diffusion score model with the neuron backend.
        if COMPILE_STRUCTURE and hasattr(model, "structure_module") and hasattr(model.structure_module, "score_model"):
            # Create the wrapper under inference_mode: Lightning's predict loop runs there, and with
            # precompile the saved guards must expect inference-tensor dispatch keys or every guard
            # fails on load and dynamo re-traces (then crashes, see _enable_precompile). Harmless
            # without precompile.
            with torch.inference_mode():
                # dynamic=False: a second model in the same process (e.g. the affinity pass, which runs
                # on a cropped complex) calls the score model with new shapes; with automatic dynamic
                # shapes Dynamo then traces symbolic sizes, which the neuron backend rejects
                # ("SymIntArrayRef expected to contain only concrete integers"). Each shape compiles once.
                model.structure_module.score_model = torch.compile(
                    model.structure_module.score_model, backend="neuron", dynamic=False
                )
            _log("compile_structure: score_model wrapped with torch.compile(backend='neuron')")
        # cast to bf16; Lightning's SingleDeviceStrategy(neuron) moves it to the device.
        model = model.to(_ACTIVE_DTYPE)
        _log(f"model cast to {DTYPE} (device move handled by Lightning NeuronAccelerator)")
        return model

    Boltz2.load_from_checkpoint = classmethod(_hooked)


def _enable_aot_cache():
    """Let warm processes reuse the traced score-model graph instead of re-lowering it.

    The neuron backend returns a serializable `NeuronOutputCode`, but PyTorch only writes an
    AOTAutograd cache entry for it when the *bundled* AOTAutograd cache is on (the non-bundled path
    needs an inductor FX-graph key the neuron backend never sets). With the default off, every
    process misses and redoes AOT dispatch + StableHLO lowering (~10 s of the first diffusion step).
    Turning it on: first score_model call 16.3 -> 6.5 s, 8eil predict 29 -> 19-20 s, output
    bit-identical. Entries go to TORCHINDUCTOR_CACHE_DIR (default /tmp/torchinductor_<user>).
    Disable with BOLTZ_NEURON_AOT_CACHE=0.
    """
    if os.environ.get("BOLTZ_NEURON_AOT_CACHE", "1") in ("0", "false", "no"):
        return
    torch._functorch.config.bundled_autograd_cache = True
    _log("bundled AOTAutograd cache enabled")


def _enable_precompile_guard():
    """Defensive fix for a torch precompile crash (`assert name not in scope`).

    A loaded precompile package leaves `__builtins_dict___<N>` in the module globals; if anything in
    that module is then traced fresh, dynamo's per-process unique-id counter (which restarts at 0)
    hands out the same name and asserts. Start the counter at a random large offset so fresh names
    never collide with names saved by an earlier process. Only matters with precompile on.
    """
    import itertools
    import random
    import torch._dynamo.bytecode_transformation as _bt
    _bt._unique_id_counter = itertools.count(random.randint(10**6, 10**9))


def apply():
    """Apply all optimizations. Call once, before boltz runs."""
    if PRECOMPILE:
        _enable_precompile_guard()
        # Dynamo's saved guards include torch.get_num_threads() (= physical cores: 16 on an
        # inf2.8xlarge, 2 on an inf2.xlarge). A package built on one size never matches on the
        # other, so pin it. Override with BOLTZ_NEURON_NUM_THREADS.
        torch.set_num_threads(int(os.environ.get("BOLTZ_NEURON_NUM_THREADS", "2")))
        _log(f"dynamo precompile enabled (BOLTZ_NEURON_PRECOMPILE=1), torch threads={torch.get_num_threads()}")
    _enable_aot_cache()
    import patches  # the shipped bf16 patch module
    patches.apply_load_patches()                       # torch.load weights_only=False + omegaconf
    _inst = patches.apply_patches(dtype=_ACTIVE_DTYPE, compile_safe=COMPILE_STRUCTURE)  # bf16 + dtype-safe
    _log(f"bf16 patches applied (dtype={DTYPE}, compile_safe={COMPILE_STRUCTURE})")
    for _p in (_inst or {}).get("patches", []):
        if "diffusion sampler" in _p:
            _log(_p)
    _install_gen2_rng_shim()
    _install_pad_hook()
    _install_drop_disto_hook()
    _install_uid_wrap_hook()
    _install_writer_cpu_unpad()
    _install_trainer_hook()
    global _FAST_INIT_STATE
    _FAST_INIT_STATE = _install_fast_init()
    _install_load_hook()
    _log(f"ready: pad={PAD}(max_add={PAD_MAX_ADD}) compile_structure={COMPILE_STRUCTURE} steering={'nim' if STEERING_NIM else ('on' if STEERING else 'off')} drop_disto={DROP_DISTO} bad_shapes={BAD_SHAPES or 'off'} target={TARGET or '(unset)'} instance={INSTANCE or '?'} lnc={os.environ.get('NEURON_LOGICAL_NC_CONFIG', 'default')} atom_graph_break={os.environ.get('BOLTZ_NEURON_ATOM_GRAPH_BREAK', '0')} tri_attn={os.environ.get('BOLTZ_NEURON_TRI_ATTN', 'stock')} trimul={os.environ.get('BOLTZ_NEURON_TRIMUL', 'eager')} layer_fuse={os.environ.get('BOLTZ_NEURON_LAYER_FUSE', '0')}")
