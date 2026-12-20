#!/usr/bin/env python3
"""K-24 NKI triangle-attention benchmark and knob sweep on one NeuronCore (tutorial #133).

K-24 start + end nodes are ~64% of trunk device time (11.7 + 10.7 ms per layer at 416 padded tokens, trn2
LNC=2). This driver times the compiled K-24 module exactly as the trunk calls it (boltz_neuron.k24_tri_attn.forward,
one torch.compile(backend="neuron") graph per node and padded token count N) and checks each output against stock
Boltz-2 triangle attention run in fp32 on the CPU. It sweeps the K-24 knobs one at a time from the defaults, then
runs the winners combined.

Every K-24 knob is read once per process: at `k24_tri_attn` import, at the kernel module's import (first K-24
call), or at graph trace time with the compiled graph then cached per process. So each configuration runs in a
fresh subprocess, with its own TORCHINDUCTOR_CACHE_DIR and TORCH_NEURONX_NEFF_CACHE_DIR (the kernel-module knobs
ROWMAX / QK_ROWTILE / BIAS_MODE are not part of the AOTAutograd cache key, so a shared warm cache could serve a
graph built with another value). The fp32 references are computed once, in a CPU-only subprocess, and cached.

Off device (no torch_neuronx):
  python scripts/k24_bench.py --list                  # knob table + configuration matrix, validated (no torch)
  python scripts/k24_bench.py --dry-run               # the same + every subprocess command, env and cache dir
  python scripts/k24_bench.py --cpu-reference-check   # fp32 reference + K-24 layout math with an emulated kernel
On trn2 (one NeuronCore, LNC=2):
  python scripts/k24_bench.py --out k24.jsonl --md k24.md          # sweep, combo, summary
  python scripts/k24_bench.py --phase summary --out k24.jsonl      # summary of an existing results file
  python scripts/k24_bench.py --phase profile --n 416 960 --reps 2 --warmup 1 --out k24.jsonl
                                                      # device-level traces + neuron-explorer summaries (W2b)
  python scripts/k24_bench.py --phase gate --gate K24_IMPL=v3 --n 960 --out k24.jsonl
                                                      # exit 0 only if that config beat default (no device)
Output: one JSON line per (config, N, node) in --out (ms median / p10 / p90 / min / pipelined, errors vs fp32,
the knob values the code actually used), and a markdown summary.
"""
import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)   # this checkout's boltz_neuron (the subprocesses get it via PYTHONPATH)
PREFIX = "K24BENCH "
NS_DEFAULT = (256, 416, 512, 960)
NODES = ("start", "end")
C_Z, C_HIDDEN, HEADS, INF = 128, 32, 4, 1e9   # Boltz-2 trunk: token_z, pairwise_head_width, pairwise_num_heads
MAX_BS = 512                                   # attention_cte _MAX_BS (kernel_assert): heads x rows per call
P = "BOLTZ_NEURON_K24_"

READ = {
    "import": "k24_tri_attn import",
    "trace": "graph trace (_kernel_opts; kernel kwargs, in the compile cache key)",
    "kernel-import": "attention_cte import at the first K-24 call (kernel global, not in the AOT cache key)",
    "runtime": "Neuron runtime start + k24_tri_attn import",
    "patches": "patches import (trunk graph partition)",
}


@dataclass(frozen=True)
class Knob:
    env: str
    default: str
    values: tuple = ()          # valid values of a choice knob
    sweep: tuple = ()           # values tried one at a time from the defaults
    read: str = "import"
    kind: str = "choice"        # "choice" | "int"
    lo: int = 0
    hi: int = 0
    scope: str = "module"       # "module" (swept) | "runtime" (passed through, not swept) | "trunk" (not a module knob)
    requires: tuple = ()        # ((env, value), ...) the knob needs to have any effect
    note: str = ""


KNOBS = (
    Knob(P + "IMPL", "cte", ("cte", "v2", "v3"), ("v2", "v3"),
         note="softmax core: cte = vendored attention_cte; v2 = keys-on-partitions kernel "
              "(boltz_neuron/k24v2_kernel.py, no P^T transpose) for N % 32 == 0, N <= 2,048, D = 32, H = 4, else cte; "
              "v3 = boltz_neuron/k24v3_kernel.py (shifted softmax, gate in the kernel, fused projection) for "
              "K62_MAX_N < N <= 1,024, N % 32 == 0, D = 32, H = 4, LNC = 2, else K-62 / cte (tutorial #79)"),
    Knob(P + "V3_BIAS_ADD", "head", ("head", "pair"), ("pair",), requires=((P + "IMPL", "v3"),),
         note="v3: head = one score tile and DVE bias add per head; pair = both heads per add (half the DVE "
              "bias-add instructions, PE and DVE alternate; perf model +26% per call at 960); only with IMPL=v3"),
    Knob(P + "V3_GATE", "exp", ("exp", "exp_act", "act", "gps"), ("gps", "exp_act", "act"),
         requires=((P + "IMPL", "v3"),),
         note="v3: engine of the per-row gate sigmoid: exp = ACT exp, DVE 1 / (1 + e); exp_act = DVE clamp, ACT exp, "
              "ACT 1 / (e + 1) (no DVE reciprocal); act = ACT sigmoid (table switch per row); gps = GpSimd (window 12: "
              "GpSimd alone 19 of 80 ms per call at 960); only with IMPL=v3"),
    Knob(P + "V3_UNIT", "auto", ("auto", "row", "chunk"), ("chunk",), requires=((P + "IMPL", "v3"),),
         note="v3 score unit: row = all J queries per instruction (auto up to 960), chunk = 512 queries (frees 1-3 "
              "PSUM banks and 13-24 KiB SBUF at 960 for the buffer knobs); only with IMPL=v3"),
    Knob(P + "V3_S_BUFS", "1", kind="int", lo=1, hi=4, requires=((P + "IMPL", "v3"),),
         note="v3: PSUM score tiles per head (2 = double-buffered; fits at 960 only with V3_UNIT=chunk); not swept "
              "alone, give it in a config. A shape it does not fit falls back (effective impl)"),
    Knob(P + "V3_PV_BUFS", "2", sweep=("1",), kind="int", lo=1, hi=8, requires=((P + "IMPL", "v3"),),
         note="v3: PSUM PV groups per batch (one bank each); only with IMPL=v3"),
    Knob(P + "V3_TP_BUFS", "1", kind="int", lo=1, hi=4, requires=((P + "IMPL", "v3"),),
         note="v3: PSUM Q / K transpose pairs (2 banks each; 2 fits at 960 only with V3_UNIT=chunk); not swept alone"),
    Knob(P + "V3_T_BUFS", "2", kind="int", lo=2, hi=4, requires=((P + "IMPL", "v3"),),
         note="v3: fp32 score buffers in SBUF (3+ fits at 960 only with V3_UNIT=chunk); not swept alone"),
    Knob(P + "V3_TP_EVICT", "dve", ("dve", "act", "alt"), ("act", "alt"), requires=((P + "IMPL", "v3"),),
         note="v3: engine of the Q / K transpose evictions (alt = DVE / ACT alternately); only with IMPL=v3"),
    Knob(P + "V3_SQ_ENGINE", "act", ("act", "dve", "gps"), ("dve",), requires=((P + "IMPL", "v3"),),
         note="v3: engine of the per-row |q|^2 / |k|^2 squares; only with IMPL=v3"),
    Knob(P + "V3_I_CHUNK", "0", sweep=("192",), kind="int", lo=0, hi=1024, requires=((P + "IMPL", "v3"),),
         note="v3 pair rows per call: 0 = K24_I_CHUNK's rule; else min(N, this) when it divides N (1024 = one call "
              "per graph; at 960 that fits SBUF only with V3_UNIT=chunk, 192 = 5 calls fits the row unit)"),
    Knob(P + "V3_PV", "pt", ("pt", "vstat"), ("vstat",), requires=((P + "IMPL", "v3"),),
         note="v3: PV matmul layout: pt = P^T stationary, [V | 1] moving (33 columns; window 12: weight-load bound); "
              "vstat = [V | 1] stationary, P^T moving (512 queries), O'^T in bf16, PE-transposed back (O and l "
              "rounded to bf16 before 1 / l); only with IMPL=v3"),
    Knob(P + "V3_GATE_MUL", "gps", ("gps", "dve"), ("dve",), requires=((P + "IMPL", "v3"),),
         note="v3: epilogue gate multiply: gps = GpSimd (window 12: ~5 ms per call per core at 960); dve = one DVE "
              "scalar_tensor_tensor per head, (O * 1/l) * g from PSUM; only with IMPL=v3"),
    Knob(P + "V3_DMA", "row", ("row", "coalesced", "coalesced_hw"), ("coalesced", "coalesced_hw"),
         requires=((P + "IMPL", "v3"),),
         note="v3: per-row loads / stores: row = one DMA per 128-row tile (16 per row at 960); coalesced = the full "
              "tiles in one access pattern (4 per row); coalesced_hw = stores on the ACT queue's HWDGE; only IMPL=v3"),
    Knob(P + "V2_BIAS_DVE", "0.75", ("0", "0.25", "0.3", "0.4", "0.5", "0.6", "0.7", "0.75", "0.8", "1"),
         ("0", "0.5", "1"), requires=((P + "IMPL", "v2"),),
         note="v2: fraction of score tiles whose bias the DVE adds (rest: identity matmul on the PE); only with "
              "IMPL=v2"),
    Knob(P + "V2_NORM", "pe", ("pe", "dve"), ("dve",), requires=((P + "IMPL", "v2"),),
         note="v2: pe = fp32 PE transposes to q-major O, per-partition 1/l; dve = O^T, one-partition DVE reciprocal "
              "(slower at small N); only with IMPL=v2"),
    Knob(P + "V2_BIAS", "scaled", ("scaled", "exact"), ("exact",), requires=((P + "IMPL", "v2"),),
         note="v2: scaled = bf16(bias / scale) as cte; exact = the bf16 bias times bf16(1/scale) in fp32 in the "
              "kernel (core error 3.5-7x lower in the simulator); only with IMPL=v2"),
    Knob(P + "V2_ROWTILE", "0", ("0", "1"), ("1",), requires=((P + "IMPL", "v2"),),
         note="v2: 1 = batches in pairs, their QK matmuls in the PE's two 64-row tiles (may run in parallel; perf "
              "model -3%); only with IMPL=v2"),
    Knob(P + "LAYOUT", "auto", ("auto", "v1", "v2"), ("v1", "v2"),
         note="auto = v2 for the end node, v1 for the start node below 1,024 tokens (K-28)"),
    Knob(P + "I_CHUNK", "64", sweep=("32", "128"), kind="int", lo=1, hi=MAX_BS // HEADS,
         note="pair rows per kernel call (batch = 4 x rows <= 512). v1: chunks of this size + remainder; "
              "v2: this size only if it divides N, else 32 (or N)"),
    Knob(P + "TPOUT", "0", ("0", "1"), ("1",), note="kernel writes O^T; v1 nodes only (v2 ignores it)"),
    Knob(P + "DGE", "none", ("none", "sw", "hw", "auto"), ("sw", "hw", "auto"), read="trace",
         note="DMA descriptors for K/V loads + O store (K-25); auto = no dge_mode argument"),
    Knob(P + "PT", "", ("", "dma", "pe"), ("pe",), read="trace",
         note="P^T engine; unset = pe up to PT_PE_MAX_N tokens, else dma"),
    Knob(P + "PT_PE_MAX_N", "0", kind="int", lo=0, hi=1 << 20,
         note="not swept: the summary suggests a value when PT=pe wins only at small N"),
    Knob(P + "QK_ROWTILE", "0", ("0", "1"), ("1",), read="kernel-import",
         note="QK matmul tile_size = 32 rows (D = 32) (K-25 O5)"),
    Knob(P + "ROWMAX", "vector", ("vector", "scalar"), ("scalar",), read="kernel-import",
         note="row-max PSUM evict engine (K-25 O4)"),
    Knob(P + "BIAS_MODE", "pe", ("pe", "evict"), ("evict",), read="kernel-import",
         note="pe = identity-matmul PSUM init; evict = DVE add. 'preload' (UB on NC-v3) is unreachable with "
              "bias_heads (same code path as evict), so it is rejected"),
    Knob(P + "BIAS", "bf16", ("bf16", "hilo"), ("hilo",),
         note="hilo = bias as hi + lo bf16 parts (needs BIAS_MODE=pe); v1 nodes only (v2 ignores it)"),
    Knob(P + "SPLIT", "veltkamp", ("veltkamp", "bitmask"), ("bitmask",), requires=((P + "BIAS", "hilo"),),
         note="hi/lo split method; only with BIAS=hilo"),
    # K-62 (upstream d31de12): packed triangle-attention core for J <= K62_MAX_N; the preamble turns it on (trn2, LNC=2)
    Knob("BOLTZ_NEURON_K62", "1", ("0", "1"), ("0",),
         note="K-62 packed core (4 rows row-tiled on the PE) for J <= K62_MAX_N, cte above; preamble default 1. "
              "K62=0 = the cte path at every N"),
    Knob("BOLTZ_NEURON_K62_BIAS", "pe", ("pe", "evict"), ("evict",), requires=(("BOLTZ_NEURON_K62", "1"),),
         note="K-62 bias: pe = identity-matmul PSUM init (bf16 bias); evict = fp32 DVE add"),
    Knob("BOLTZ_NEURON_K62_PT", "dman", ("dman", "pe", "dma"), ("pe", "dma"), requires=(("BOLTZ_NEURON_K62", "1"),),
         note="K-62 P^T engine: dman = DMA with static descriptors; pe; dma"),
    Knob("BOLTZ_NEURON_K62_MAX_N", "512", sweep=("1024",), kind="int", lo=0, hi=1 << 20,
         requires=(("BOLTZ_NEURON_K62", "1"),),
         note="largest J served by K-62 v1 (upstream: 1.9x on-core at 384, 0.86x at 1,024); 1024 = K-62 at 960"),
    Knob("BOLTZ_NEURON_K62_V3_MIN_N", "0", sweep=("544",), kind="int", lo=0, hi=1 << 20,
         requires=(("BOLTZ_NEURON_K62", "1"),),
         note="K-62 v3 (shifted softmax, no row max, fp32 DVE bias) from this J up; 0 = off. Upstream: experimental, "
              "slower in the module graph, 704 end node does not compile (NCC_IXRO002)"),
    Knob("NEURON_LOGICAL_NC_CONFIG", "2", ("1", "2"), read="runtime", scope="runtime",
         note="not swept (changes the core layout; K-24 validated at LNC=2); taken from the calling shell"),
    Knob("BOLTZ_NEURON_XLAYER", "1", ("0", "1"), read="patches", scope="trunk",
         note="not a module knob: K-24's graph and call (residual=True) are the same with XLAYER 0/1; it only "
              "changes the trunk graphs around K-24 (layer tail + next trimul prologue). Measure end to end or "
              "with BOLTZ_NEURON_COUNT_LAUNCHES"),
)
BY_ENV = {k.env: k for k in KNOBS}
MODULE_ENVS = tuple(k.env for k in KNOBS if k.scope == "module")


def short(env):
    return env[len("BOLTZ_NEURON_"):] if env.startswith("BOLTZ_NEURON_") else env


def expand(name):
    """Short knob name -> env name (inverse of short() for the module knobs: K24_*, K62, K62_*)."""
    name = name.strip()
    return "BOLTZ_NEURON_" + name if name.startswith("K24_") or name == "K62" or name.startswith("K62_") else name


def config_id(env):
    return hashlib.sha1(json.dumps(sorted(env.items())).encode()).hexdigest()[:10]


def config_name(env):
    return "+".join(f"{short(k)}={v}" for k, v in env.items()) or "default"


def effective_env(env):
    """Value of every module knob the code will see (code default when unset)."""
    return {k.env: env.get(k.env, k.default) for k in KNOBS}


def validate(env):
    """(errors, warnings) for a knob assignment."""
    errs, warns = [], []
    for name, val in env.items():
        k = BY_ENV.get(name)
        if k is None:
            if name.startswith((P, "BOLTZ_NEURON_K62")):
                errs.append(f"{name}: unknown K-24 knob")
            continue
        if k.scope == "trunk":
            errs.append(f"{name}: {k.note}")
            continue
        if k.kind == "int":
            try:
                iv = int(val)
            except ValueError:
                errs.append(f"{name}={val!r}: not an integer")
                continue
            if not k.lo <= iv <= k.hi:
                errs.append(f"{name}={iv}: valid {k.lo}..{k.hi}")
        elif val not in k.values:
            errs.append(f"{name}={val!r}: valid {', '.join(repr(v) for v in k.values)}")
    if errs:
        return errs, warns
    e = effective_env(env)
    if e[P + "BIAS"] == "hilo" and e[P + "BIAS_MODE"] != "pe":
        errs.append("K24_BIAS=hilo needs K24_BIAS_MODE=pe (kernel_assert on position_bias_lo)")
    if e[P + "SPLIT"] != "veltkamp" and e[P + "BIAS"] != "hilo":
        warns.append("K24_SPLIT has no effect without K24_BIAS=hilo")
    if e[P + "LAYOUT"] == "v2":
        for knob, off in ((P + "TPOUT", "0"), (P + "BIAS", "bf16")):
            if e[knob] != off:
                warns.append(f"{short(knob)}={e[knob]} has no effect with K24_LAYOUT=v2 (v2 ignores it)")
    if env.get(P + "PT") and P + "PT_PE_MAX_N" in env:
        warns.append("K24_PT is set, so K24_PT_PE_MAX_N is ignored")
    v2_only = (P + "V2_BIAS_DVE", P + "V2_NORM", P + "V2_ROWTILE", P + "V2_BIAS")
    v3_only = tuple(k.env for k in KNOBS if k.env.startswith(P + "V3_"))
    for impl, only in (("v2", v2_only), ("v3", v3_only)):
        if e[P + "IMPL"] != impl:
            for knob in only:
                if knob in env:
                    warns.append(f"{short(knob)} has no effect without K24_IMPL={impl}")
        else:
            cte_only = [short(k) for k in env if k.startswith(P) and k not in only + (P + "IMPL", P + "I_CHUNK",
                                                                                      P + "DGE")]
            if cte_only:
                warns.append(f"{', '.join(cte_only)}: K24_IMPL={impl} uses them only for shapes {impl} does not "
                             "support" + (" and N <= K62_MAX_N" if impl == "v3" else ""))
    if e[P + "IMPL"] == "v3" and any(k in env for k in v3_only):
        try:
            miss = [J for J in V3_CHECK_NS
                    if J > int(e["BOLTZ_NEURON_K62_MAX_N"]) and _expected(env, J, True)["impl"] != "v3"]
        except ImportError:     # --list without torch: the kernel's budget (k24_tri_attn.v3_fit) needs boltz_neuron
            miss = []
        if miss:
            warns.append(f"the v3 knobs do not fit the kernel's PSUM / SBUF budget at N = {', '.join(map(str, miss))}"
                         " (those graphs fall back to the current kernel)")
    if e[P + "IMPL"] == "v3" and int(e["BOLTZ_NEURON_K62_V3_MIN_N"]) > 0:
        warns.append("K24_IMPL=v3 serves N > K62_MAX_N before K-62 v3 (K62_V3_MIN_N then applies to no shape v3 "
                     "supports)")
    if int(e[P + "I_CHUNK"]) % 32:
        warns.append("v2 nodes use K24_I_CHUNK only when it divides N (N is a multiple of 32), else 32-row chunks")
    return errs, warns


def build_matrix(extra=(), only=None):
    """default, then each module knob's sweep values one at a time (with what the knob requires), then `extra`."""
    cfgs = [{"name": "default", "knob": None, "env": {}}]
    for k in KNOBS:
        if k.scope != "module":
            continue
        for v in k.sweep:
            env = dict(k.requires)
            env[k.env] = v
            cfgs.append({"name": config_name(env), "knob": k.env, "env": env})
    cfgs.extend(extra)
    if only:
        keep = set(only) | {"default"}
        cfgs = [c for c in cfgs if c["name"] in keep]
    names = [c["name"] for c in cfgs]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate configuration names: {names}")
    for c in cfgs:
        c["id"] = config_id(c["env"])
    return cfgs


def parse_config(spec):
    """'[name:]K24_X=v,K24_Y=w' -> config dict (knob 'custom')."""
    name = None
    if ":" in spec.split("=", 1)[0]:
        name, spec = spec.split(":", 1)
    env = {}
    for part in filter(None, (p.strip() for p in spec.split(","))):
        k, _, v = part.partition("=")
        env[expand(k)] = v.strip()
    if env.get(P + "PT") == "":
        env.pop(P + "PT")
    return {"name": name or config_name(env), "knob": "custom", "env": env}


# --------------------------------------------------------------------------------------------- analysis (pure)

def gate(rows, name, ns=None, min_gain=0.01, acc_tol=0.10):
    """(passed, reason): does config `name` beat default on the rows of N in `ns` (None = all)? The winner rule of
    analyse(): no errors (a knob the code did not apply is an error), every default cell measured, max rel_l2 vs
    fp32 <= default's x (1 + acc_tol), and the geometric-mean time ratio < 1 - min_gain. A campaign shell stage runs
    it after the sweep cells, so a when: {stage, ok} pair can pick the next stages' env unattended (tutorial #79)."""
    if ns:
        rows = [r for r in rows if r.get("N") in set(ns)]
    an = analyse(rows, min_gain, acc_tol)
    s, base = an["stats"].get(name), an["stats"].get("default")
    if base is None or not base["ms"]:
        return False, "no default rows"
    if s is None:
        return False, f"no rows for {name}"
    cells = ", ".join(f"{n} {nd} {s['ms'].get((n, nd), float('nan')):.3f}/{base['ms'][(n, nd)]:.3f} ms"
                      for n, nd in sorted(base["ms"], key=_cell_key))
    why = []
    if s["errors"]:
        why.append(f"{len(s['errors'])} error(s): {s['errors'][0][:160]}")
    if not s["complete"]:
        miss = sorted(set(base["ms"]) - set(s["ratios"]), key=_cell_key)
        why.append("cells not measured: " + ", ".join(f"{n} {nd}" for n, nd in miss))
    if s["rel_max"] is not None and not s["acc_ok"]:
        why.append(f"rel_l2 {s['rel_max']:.3g} > default's x {1 + acc_tol:g}")
    if s["gmean"] is not None and s["gmean"] >= 1 - min_gain:
        why.append(f"time ratio {s['gmean']:.3f} >= {1 - min_gain:g}")
    if s["gmean"] is None and not why:
        why.append("no timed cells")
    head = f"time ratio {s['gmean']:.3f}" if s["gmean"] is not None else "no time ratio"
    return not why, "; ".join(why) if why else f"{head}, rel_l2 {s['rel_max']:.3g} ({cells})"


def _cell_key(c):
    return (c[0], NODES.index(c[1]) if c[1] in NODES else 9)


def analyse(rows, min_gain=0.01, acc_tol=0.10):
    """Per-config timing ratios vs default, winners per knob, and the combination of the winners."""
    good = [r for r in rows if not r.get("error") and r.get("ms_median")]
    names = list(dict.fromkeys(r["config"] for r in rows))
    meta = {}
    for r in rows:
        meta.setdefault(r["config"], {"knob": r.get("knob"), "env": r.get("env") or {}})

    def per_cell(name):
        d = {}
        for r in good:
            if r["config"] == name:
                d.setdefault((r["N"], r["node"]), []).append(r)
        return d

    base = per_cell("default")
    base_ms = {c: statistics.median(x["ms_median"] for x in v) for c, v in base.items()}
    base_rel = {c: max(x.get("rel_l2", 0.0) for x in v) for c, v in base.items()}
    drift = {c: (max(x["ms_median"] for x in v) - min(x["ms_median"] for x in v)) / base_ms[c]
             for c, v in base.items() if len(v) > 1}
    cells = sorted({(r["N"], r["node"]) for r in good}, key=_cell_key)
    stats = {}
    for name in names:
        pc = per_cell(name)
        ms = {c: statistics.median(x["ms_median"] for x in v) for c, v in pc.items()}
        rel = {c: max(x.get("rel_l2", 0.0) for x in v) for c, v in pc.items()}
        ab = {c: max(x.get("max_abs_err", 0.0) for x in v) for c, v in pc.items()}
        ratios = {c: ms[c] / base_ms[c] for c in ms if c in base_ms and base_ms[c] > 0}
        gmean = math.exp(sum(math.log(x) for x in ratios.values()) / len(ratios)) if ratios else None
        rel_max = max(rel.values()) if rel else None
        b = [base_rel[c] for c in rel if c in base_rel]
        acc_ok = rel_max is not None and bool(b) and rel_max <= max(b) * (1 + acc_tol) + 1e-9
        stats[name] = {**meta[name], "ms": ms, "ratios": ratios, "gmean": gmean, "rel_max": rel_max,
                       "abs_max": max(ab.values()) if ab else None, "acc_ok": acc_ok,
                       "complete": bool(base_ms) and set(ratios) == set(base_ms),
                       "errors": [r["error"] for r in rows if r["config"] == name and r.get("error")]}
    winners = {}
    for name, s in stats.items():
        if name == "default" or s["knob"] in (None, "combo", "custom") or s["errors"] or not s["complete"]:
            continue
        if not s["acc_ok"] or s["gmean"] >= 1 - min_gain:
            continue
        if s["knob"] not in winners or s["gmean"] < stats[winners[s["knob"]]]["gmean"]:
            winners[s["knob"]] = name
    suggest = {}
    for name, s in stats.items():   # P^T on the PE may win only at small N: suggest the size threshold instead
        if s["knob"] == P + "PT" and s["env"].get(P + "PT") == "pe" and P + "PT" not in winners and s["ratios"]:
            ns = sorted({c[0] for c in s["ratios"]})
            win = [n for n in ns if all(v < 1 - min_gain for c, v in s["ratios"].items() if c[0] == n)]
            if win and len(win) < len(ns) and win == ns[:len(win)] and s["acc_ok"]:
                suggest[P + "PT_PE_MAX_N"] = str(win[-1])
    order = sorted(winners.values(), key=lambda n: stats[n]["gmean"])
    while True:
        env = {}
        for n in order:
            env.update(stats[n]["env"])
        env.update(suggest)
        if not validate(env)[0] or not order:
            break
        order = order[:-1]   # drop the weakest winner until the combination is valid
    measured = [s["env"] for s in stats.values()]
    combo = {"name": "combo", "knob": "combo", "env": env} if env and env not in measured else None
    return {"cells": cells, "names": names, "stats": stats, "winners": winners, "suggest": suggest,
            "combo_env": env, "combo": combo, "drift": drift, "min_gain": min_gain, "acc_tol": acc_tol}


def markdown(rows, an, title="K-24 knob sweep"):
    L = [f"# {title}", ""]
    r0 = next((r for r in rows if r.get("ms_median")), rows[0] if rows else {})
    if r0:
        L += [f"Host {r0.get('host', '?')}, {r0.get('time', '')}; weights {r0.get('weights', '?')}; "
              f"reps {r0.get('reps')} (+{r0.get('warmup')} warm-up); residual graph {r0.get('residual')}; "
              f"pad {r0.get('pad')}; ms = median per call (host-synchronised); (x) = ratio vs default; "
              f"rel_l2 = ||out - fp32 stock|| / ||fp32 stock||.", ""]
    cells = an["cells"]
    L.append("| config | " + " | ".join(f"{node} {n}" for n, node in cells)
             + " | gmean vs default | max rel_l2 | max abs err | notes |")
    L.append("|" + "---|" * (len(cells) + 5))
    for name in an["names"]:
        s = an["stats"][name]
        cols = []
        for c in cells:
            if c not in s["ms"]:
                cols.append("-")
            elif name == "default" or c not in s["ratios"]:
                cols.append(f"{s['ms'][c]:.2f}")
            else:
                cols.append(f"{s['ms'][c]:.2f} ({s['ratios'][c]:.3f})")
        notes = []
        if s["errors"]:
            notes.append(f"{len(s['errors'])} error(s): {s['errors'][0][:80]}")
        if name != "default" and not s["acc_ok"] and s["rel_max"] is not None:
            notes.append(f"accuracy worse than default by > {an['acc_tol']:.0%}")
        if s["knob"] in an["winners"] and an["winners"][s["knob"]] == name:
            notes.append("winner")
        g = f"{s['gmean']:.3f}" if s["gmean"] else "-"
        rel = f"{s['rel_max']:.4f}" if s["rel_max"] is not None else "-"
        ab = f"{s['abs_max']:.3g}" if s["abs_max"] is not None else "-"
        L.append(f"| {name} | " + " | ".join(cols) + f" | {g} | {rel} | {ab} | {'; '.join(notes)} |")
    L.append("")
    if an["winners"]:
        L.append(f"Winners (gmean < {1 - an['min_gain']:.3f}, all cells, accuracy within {an['acc_tol']:.0%} of "
                 "default): " + ", ".join(f"`{n}` ({an['stats'][n]['gmean']:.3f})"
                                          for n in sorted(an["winners"].values())))
    else:
        L.append(f"No knob beats the defaults by more than {an['min_gain']:.0%} (geometric mean over all cells).")
    if an["suggest"]:
        L.append("Size threshold suggested: " + ", ".join(f"`{short(k)}={v}`" for k, v in an["suggest"].items()))
    if an["combo_env"]:
        L.append("Combination: `" + " ".join(f"{k}={v}" for k, v in an["combo_env"].items()) + "`"
                 + ("" if "combo" in an["stats"] else " (not measured yet)"))
    graphs = {}
    for r in rows:
        e = r.get("effective")
        if r["config"] == "default" and e and (r["N"], r["node"]) not in graphs:
            graphs[r["N"], r["node"]] = f"{r['node']} {r['N']}: {e['layout']} {e['kernel_calls']} x " \
                                        f"{'/'.join(map(str, e['rows_per_call']))} rows"
    if graphs:
        L.append("Default graphs (layout, kernel calls x rows per call): "
                 + "; ".join(graphs[c] for c in sorted(graphs, key=_cell_key)))
    if an["drift"]:
        worst = max(an["drift"].items(), key=lambda kv: kv[1])
        L.append(f"Default re-run drift: max {worst[1]:.1%} ({worst[0][1]} {worst[0][0]}); ratios below that "
                 "are noise.")
    L.append("")
    return "\n".join(L)


# ------------------------------------------------------------------------------------- shared torch helpers

def make_input(n, seed, pad):
    """Deterministic pair input z [1, n, n, 128] (fp32, CPU) and token pair mask (last `pad` tokens padded)."""
    import torch
    g = torch.Generator().manual_seed(1000003 * seed + n)
    z = torch.randn(1, n, n, C_Z, generator=g)
    mask = torch.ones(1, n, n)
    if pad:
        mask[:, n - pad:] = 0
        mask[:, :, n - pad:] = 0
    return z, mask


def errors(out, ref, real=None):
    """Max abs / max rel (vs max |ref|) / relative L2 error in fp64 (explicit .to: the bf16 patches redirect
    Tensor.float), plus the same over real tokens when the input is padded."""
    import torch
    o = out.detach().to("cpu").to(torch.float64)
    r = ref.detach().to("cpu").to(torch.float64)
    d = o - r
    mx = d.abs().max().item()
    res = {"max_abs_err": mx, "max_rel_err": mx / max(r.abs().max().item(), 1e-30),
           "rel_l2": (d.norm() / r.norm().clamp_min(1e-30)).item()}
    if real is not None and real < o.shape[1]:
        dr, rr = d[:, :real, :real], r[:, :real, :real]
        res.update(max_abs_err_real=dr.abs().max().item(), rel_l2_real=(dr.norm() / rr.norm().clamp_min(1e-30)).item())
    return res


def node_class(node):
    from boltz.model.layers.triangular_attention.attention import (TriangleAttentionEndingNode,
                                                                   TriangleAttentionStartingNode)
    return TriangleAttentionStartingNode if node == "start" else TriangleAttentionEndingNode


def randomize(mod, seed):
    """Random weights for every parameter (stock init zeroes linear_o, which would make every output 0)."""
    import torch
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if p.dim() == 1:
                p.copy_((1.0 if name.endswith("weight") else 0.0) + 0.1 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(p.shape[-1]))
    return mod


def ref_dir(a):
    tag = os.path.basename(os.path.expanduser(a.ckpt)) if a.ckpt else "random"
    return os.path.join(os.path.expanduser(a.ref_root), f"L{a.layer}-s{a.seed}-pad{a.pad}-{tag}")


def ref_path(a, node, n):
    return os.path.join(ref_dir(a), f"ref_{node}_N{n}.pt")


# ------------------------------------------------------------------------------------------------ subprocesses

def ref_main(a):
    """CPU only: weights (checkpoint layer or random) and stock fp32 outputs for every (node, N), cached."""
    import torch
    torch.set_grad_enabled(False)
    d = ref_dir(a)
    os.makedirs(d, exist_ok=True)
    wpath, mpath = os.path.join(d, "weights.pt"), os.path.join(d, "meta.json")
    if os.path.exists(wpath) and os.path.exists(mpath):
        W, meta = torch.load(wpath), json.load(open(mpath))
    else:
        ck = os.path.expanduser(a.ckpt) if a.ckpt else ""
        W = {}
        if ck and os.path.exists(ck):
            sd = torch.load(ck, map_location="cpu", weights_only=False)["state_dict"]
            for node in NODES:
                pre = f"pairformer_module.layers.{a.layer}.tri_att_{node}."
                W[node] = {k[len(pre):]: v.clone() for k, v in sd.items() if k.startswith(pre)}
            meta = {"weights": f"{os.path.basename(ck)} pairformer layer {a.layer}"}
        else:
            if a.ckpt and a.require_ckpt:
                raise SystemExit(f"checkpoint {ck} not found")
            for i, node in enumerate(NODES):
                W[node] = randomize(node_class(node)(C_Z, C_HIDDEN, HEADS, inf=INF), a.seed * 10 + i).state_dict()
            meta = {"weights": f"random (seed {a.seed}; checkpoint {ck or '-'} not found)"}
        torch.save(W, wpath)
        json.dump(meta, open(mpath, "w"))
    for n in a.n:
        z, mask = make_input(n, a.seed, a.pad)
        for node in a.nodes:
            p = ref_path(a, node, n)
            if os.path.exists(p):
                continue
            m = node_class(node)(C_Z, C_HIDDEN, HEADS, inf=INF).eval()
            m.load_state_dict(W[node], strict=True)
            t = time.time()
            o = m(z, mask=mask, chunk_size=a.ref_chunk)   # stock path, rows in chunks (as Boltz above 384 tokens)
            torch.save(o.contiguous(), p + ".tmp")
            os.replace(p + ".tmp", p)
            print(f"[k24-bench] fp32 reference {node} N={n}: {time.time() - t:.1f} s", flush=True)
    print(PREFIX + json.dumps({"ref": d, **meta}), flush=True)


V3_BUF_KNOBS = ("S_BUFS", "PV_BUFS", "TP_BUFS", "T_BUFS")      # k24_tri_attn.v3_fit's order
V3_CHECK_NS = (544, 704, 960, 1024)                             # validate(): where a v3 knob combination must fit
V3_KERNEL_KNOBS = V3_BUF_KNOBS + ("TP_EVICT", "SQ_ENGINE", "I_CHUNK")   # v3_unit: the resolved unit


def _device_sync(torch):
    f = getattr(getattr(torch, "neuron", None), "synchronize", None)
    if f is None and hasattr(torch, "accelerator"):
        f = torch.accelerator.synchronize
    return f


def _effective(K, starting, J):
    """The knob values the code uses for one (node, N) graph, read back from the imported modules."""
    lay = K._layout_for(starting, J)
    v2 = K._use_v2(J, HEADS, C_HIDDEN)[0]
    v3 = K._use_v3(J, HEADS, C_HIDDEN)[0]
    if v3:
        ic = K._v3_chunk(J)
        chunks = [ic] * (J // ic)
    elif lay == "v2" or v2:
        ic = K.I_CHUNK if J % K.I_CHUNK == 0 else (32 if J % 32 == 0 else J)
        chunks = [ic] * (J // ic)
    else:
        chunks = [min(J, i0 + K.I_CHUNK) - i0 for i0 in range(0, J, K.I_CHUNK)]
    eff = {"layout": lay, "i_chunk": K.I_CHUNK, "kernel_calls": len(chunks), "rows_per_call": sorted(set(chunks)),
           "tpout": bool(K.TP_OUT) and lay == "v1", "bias": K.BIAS_PREC if lay == "v1" else "bf16",
           "split": K.SPLIT, "pt_pe_max_n": K._PT_PE_MAX_N, "lnc": K.LNC, **K._kernel_opts(J),
           "impl": "v3" if v3 else ("v2" if v2 else "cte"), "v2_bias_dve": K.V2_BIAS_DVE, "v2_norm": K.V2_NORM,
           "v2_rowtile": K.V2_ROWTILE, "v2_bias": K.V2_BIAS, "v3_bias_add": K.V3_BIAS_ADD,
           "v3_gate": K.V3_GATE, "v3_pv": K.V3_PV, "v3_gate_mul": K.V3_GATE_MUL, "v3_dma": K.V3_DMA,
           "v3_unit": K._v3_unit(J) if v3 else None,
           "v3_rows_per_call": K._v3_chunk(J) if v3 else None,
           **{"v3_" + n.lower(): getattr(K, "V3_" + n) for n in V3_KERNEL_KNOBS}}
    cte = sys.modules.get("boltz_neuron.k24nkilib.core.attention.attention_cte")
    if cte is not None:
        eff.update(qk_rowtile=cte._K24_QK_ROWTILE, rowmax=cte._K24_ROWMAX, bias_mode=cte._K24_BIAS_MODE)
    return eff


def _expected(env, J, starting):
    """The knob values the code should use for `env` (code rules), to catch an env that did not reach it."""
    e = effective_env(env)
    lay = e[P + "LAYOUT"] if e[P + "LAYOUT"] in ("v1", "v2") else ("v2" if (not starting or J >= 1024) else "v1")
    pt = e[P + "PT"] or ("pe" if J <= int(e[P + "PT_PE_MAX_N"]) else "dma")
    impl = e[P + "IMPL"]
    if impl == "v2":
        from boltz_neuron import k24v2
        ic = int(e[P + "I_CHUNK"])
        impl = "v2" if k24v2.supported(J, C_HIDDEN, HEADS, ic if J % ic == 0 else (32 if J % 32 == 0 else J))[0] \
            else "cte"
    v3_unit = e[P + "V3_UNIT"] if e[P + "V3_UNIT"] != "auto" else ("row" if J <= 960 else "chunk")
    ic = int(e[P + "I_CHUNK"])
    v3_ic = min(J, int(e[P + "V3_I_CHUNK"])) if int(e[P + "V3_I_CHUNK"]) else 0
    if not v3_ic or J % v3_ic:
        v3_ic = ic if J % ic == 0 else (32 if J % 32 == 0 else J)
    if impl == "v3":         # the rule of k24_tri_attn._use_v3, restated from the env; the budget is the kernel's own
        from boltz_neuron.k24_tri_attn import v3_fit
        impl = "v3" if (int(e["BOLTZ_NEURON_K62_MAX_N"]) < J <= 1024 and J % 32 == 0 and C_HIDDEN == 32
                        and HEADS == 4 and e["NEURON_LOGICAL_NC_CONFIG"] == "2"
                        and v3_fit(J, v3_ic, v3_unit, *(int(e[P + "V3_" + n]) for n in V3_BUF_KNOBS),
                                   pv=e[P + "V3_PV"])[0]) else "cte"
    return {"impl": impl, "v3_bias_add": e[P + "V3_BIAS_ADD"], "v3_gate": e[P + "V3_GATE"], "v3_pv": e[P + "V3_PV"],
            "v3_gate_mul": e[P + "V3_GATE_MUL"], "v3_dma": e[P + "V3_DMA"],
            "v3_unit": v3_unit if impl == "v3" else None, "v3_rows_per_call": v3_ic if impl == "v3" else None,
            **{"v3_" + n.lower(): (int(e[P + "V3_" + n]) if n in V3_BUF_KNOBS + ("I_CHUNK",) else e[P + "V3_" + n])
               for n in V3_KERNEL_KNOBS},
            "v2_bias_dve": float(e[P + "V2_BIAS_DVE"]), "v2_norm": e[P + "V2_NORM"],
            "v2_rowtile": e[P + "V2_ROWTILE"] == "1", "v2_bias": e[P + "V2_BIAS"], "layout": lay,
            "i_chunk": int(e[P + "I_CHUNK"]),
            "tpout": e[P + "TPOUT"] == "1" and lay == "v1",
            "bias": e[P + "BIAS"] if lay == "v1" else "bf16", "k24_dge": e[P + "DGE"], "k24_pt": pt,
            "qk_rowtile": e[P + "QK_ROWTILE"] == "1", "rowmax": e[P + "ROWMAX"], "bias_mode": e[P + "BIAS_MODE"]}


def worker_main(a):
    """One configuration (env already set by the parent): every (N, node) graph timed on the device."""
    cfg = json.loads(a.worker)
    import socket

    import torch
    if not a.no_preamble:
        from boltz_neuron import preamble
        preamble.apply()          # the trunk's environment: bf16 patches (incl. the Tensor.float redirect)
    from boltz_neuron import k24_tri_attn as K
    dev = torch.device(a.device)
    sync = _device_sync(torch) if a.device != "cpu" else (lambda: None)
    if sync is None:
        raise SystemExit("no device synchronize (torch.neuron.synchronize / torch.accelerator.synchronize)")
    d = ref_dir(a)
    W, meta = torch.load(os.path.join(d, "weights.pt")), json.load(open(os.path.join(d, "meta.json")))
    base = {"bench": "k24", "config": cfg["name"], "knob": cfg.get("knob"), "env": cfg["env"], "config_id": cfg["id"],
            "residual": a.residual, "pad": a.pad, "layer": a.layer, "weights": meta["weights"], "reps": a.reps,
            "warmup": a.warmup, "host": socket.gethostname(), "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "boltz_neuron": os.path.dirname(K.__file__)}
    with torch.inference_mode():
        for n in a.n:
            z, mask = make_input(n, a.seed, a.pad)
            zd, md = z.to(torch.bfloat16).to(dev), mask.to(torch.bfloat16).to(dev)
            for node in a.nodes:
                row = {**base, "N": n, "node": node}
                mod = out = None
                try:
                    mod = node_class(node)(C_Z, C_HIDDEN, HEADS, inf=INF)
                    mod.load_state_dict(W[node], strict=True)
                    mod = mod.eval().to(torch.bfloat16).to(dev)
                    c0 = dict(K.CALLS)

                    def fn():
                        return K.forward(mod, zd, mask=md, residual=a.residual)

                    t = time.perf_counter()
                    out = fn()
                    sync()
                    row["first_call_s"] = round(time.perf_counter() - t, 2)   # trace + compile (or cache load)
                    for _ in range(a.warmup):
                        fn()
                    sync()
                    ts = []
                    for _ in range(a.reps):
                        t = time.perf_counter()
                        fn()
                        sync()
                        ts.append(1e3 * (time.perf_counter() - t))
                    t = time.perf_counter()
                    for _ in range(a.reps):
                        fn()
                    sync()
                    pipe = 1e3 * (time.perf_counter() - t) / a.reps
                    q = statistics.quantiles(ts, n=10)
                    row.update(ms_median=round(statistics.median(ts), 4), ms_p10=round(q[0], 4),
                               ms_p90=round(q[-1], 4), ms_min=round(min(ts), 4), ms_pipelined=round(pipe, 4))
                    calls = {k: K.CALLS[k] - c0.get(k, 0) for k in K.CALLS}
                    if calls.get("fallback"):
                        row["error"] = f"stock fallback taken ({calls}): not a K-24 timing"
                    eff = _effective(K, node == "start", n)
                    exp = _expected(cfg["env"], n, node == "start")
                    row["effective"] = eff
                    row["knob_mismatch"] = {k: [exp[k], eff[k]] for k in exp if k in eff and eff[k] != exp[k]}
                    if row["knob_mismatch"]:
                        row["error"] = f"knob not applied: {row['knob_mismatch']}"
                    ref = torch.load(ref_path(a, node, n))
                    oc = out.to("cpu")
                    if a.residual:   # errors of the update (out - bf16 input) and of the residual output
                        row.update(errors(oc.to(torch.float64) - zd.to("cpu").to(torch.float64), ref, n - a.pad))
                        row["out_rel_l2"] = errors(oc, z + ref)["rel_l2"]
                    else:
                        row.update(errors(oc, ref, n - a.pad))
                except Exception as e:  # one failing graph (e.g. a kernel_assert) must not end the sweep
                    row["error"] = f"{type(e).__name__}: {e}"[:2000]
                print(PREFIX + json.dumps(row), flush=True)
                del mod, out


def _spawn(cmd, env, log_path, timeout, echo):
    rows = []
    with open(log_path, "a") as log:
        log.write(f"$ {' '.join(cmd)}\n")
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        timer = threading.Timer(timeout, p.kill)
        timer.start()
        try:
            for line in p.stdout:
                log.write(line)
                if line.startswith(PREFIX):
                    rows.append(json.loads(line[len(PREFIX):]))
                elif echo:
                    sys.stdout.write(line)
            rc = p.wait()
        finally:
            timer.cancel()
    return rc, rows


def _common_args(a):
    args = ["--n", *map(str, a.n), "--nodes", *a.nodes, "--reps", str(a.reps), "--warmup", str(a.warmup),
            "--seed", str(a.seed), "--pad", str(a.pad), "--layer", str(a.layer), "--ckpt", a.ckpt or "",
            "--ref-root", a.ref_root, "--ref-chunk", str(a.ref_chunk)]
    return args + (["--residual"] if a.residual else []) + (["--no-preamble"] if a.no_preamble else []) \
        + (["--require-ckpt"] if a.require_ckpt else [])


def child_env(a, cfg, base=None):
    env = {k: v for k, v in (os.environ if base is None else base).items() if k not in MODULE_ENVS}
    env.update(cfg["env"])
    env["BOLTZ_NEURON_TRI_ATTN"] = "k24"          # preamble installs TriangleAttention._k24_stock_forward
    env["BOLTZ_NEURON_STOCK_ABOVE_N"] = "0"       # K-54 size switch off: always the K-24 path
    env.setdefault("NEURON_RT_VISIBLE_CORES", a.core)
    if not a.shared_cache:
        root = os.path.join(os.path.expanduser(a.cache_root), cfg["id"])
        env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(root, "inductor")
        env["TORCH_NEURONX_NEFF_CACHE_DIR"] = os.path.join(root, "neff")
    env["PYTHONPATH"] = REPO + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def _row_line(r):
    if r.get("error") and not r.get("ms_median"):
        return f"[k24-bench] {r['config']} N={r['N']} {r['node']}: ERROR {r['error'][:200]}"
    s = (f"[k24-bench] {r['config']} N={r['N']} {r['node']}: {r['ms_median']:.3f} ms "
         f"(p10 {r['ms_p10']:.3f}, p90 {r['ms_p90']:.3f}, pipelined {r['ms_pipelined']:.3f}) "
         f"rel_l2 {r.get('rel_l2', float('nan')):.4f} max_abs {r.get('max_abs_err', float('nan')):.3g}")
    return s + (f" ERROR {r['error'][:120]}" if r.get("error") else "")


def _load_rows(path):
    if not os.path.exists(path):
        return []
    return [json.loads(ln) for ln in open(path) if ln.strip()]


def run_sweep(a, cfgs):
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    log = os.path.splitext(a.out)[0] + ".log"
    me = [a.python, os.path.abspath(__file__)]
    old = _load_rows(a.out)   # rows of other settings in the same file are kept there but not compared
    rows = [r for r in old if r.get("residual", a.residual) == a.residual and r.get("pad", a.pad) == a.pad]
    if len(rows) < len(old):
        print(f"[k24-bench] {len(old) - len(rows)} rows in {a.out} have another --residual/--pad; ignored", flush=True)
    if a.phase in ("all", "sweep", "combo"):
        renv = {k: v for k, v in os.environ.items() if k not in MODULE_ENVS}
        renv.update(TORCH_DEVICE_BACKEND_AUTOLOAD="0", PYTHONPATH=REPO + os.pathsep + renv.get("PYTHONPATH", ""))
        print(f"[k24-bench] fp32 references -> {ref_dir(a)}", flush=True)
        rc, out = _spawn(me + ["--make-ref"] + _common_args(a), renv, log, a.timeout, echo=True)
        if rc != 0:
            raise SystemExit(f"reference subprocess failed (rc={rc}); see {log}")

    def run(cfg, again=False):
        done = {(r["N"], r["node"]) for r in rows if r["config"] == cfg["name"] and r.get("config_id") == cfg["id"]
                and not r.get("error")}
        if a.resume and not again and done >= {(n, nd) for n in a.n for nd in a.nodes}:
            print(f"[k24-bench] {cfg['name']}: already in {a.out}, skipped (--resume)", flush=True)
            return
        print(f"[k24-bench] === {cfg['name']}{' again (drift check)' if again else ''} ({cfg['id']}) "
              f"{' '.join(f'{k}={v}' for k, v in cfg['env'].items())}", flush=True)
        t = time.time()
        rc, new = _spawn(me + ["--worker", json.dumps(cfg)] + _common_args(a), child_env(a, cfg), log, a.timeout,
                         a.verbose)
        if rc != 0 and len(new) < len(a.n) * len(a.nodes):
            new.append({"config": cfg["name"], "knob": cfg["knob"], "env": cfg["env"], "config_id": cfg["id"],
                        "N": -1, "node": "-", "error": f"worker exited rc={rc} after {len(new)} rows; see {log}"})
        with open(a.out, "a") as f:
            for r in new:
                f.write(json.dumps(r) + "\n")
                print(_row_line(r), flush=True)
        rows.extend(new)
        print(f"[k24-bench] {cfg['name']}: {time.time() - t:.0f} s", flush=True)

    if a.phase in ("all", "sweep"):
        for cfg in cfgs:
            run(cfg)
        if a.repeat_default:
            run(cfgs[0], again=True)
    an = analyse(rows, a.min_gain, a.acc_tol)
    if a.phase in ("all", "combo"):
        if an["combo"]:
            combo = {**an["combo"], "id": config_id(an["combo"]["env"])}
            errs, warns = validate(combo["env"])
            for w in warns:
                print(f"[k24-bench] combo warning: {w}", flush=True)
            run(combo)
            an = analyse(rows, a.min_gain, a.acc_tol)
        else:
            print("[k24-bench] no combination to run (fewer than two winners, or it equals a measured config)",
                  flush=True)
    md = markdown(rows, an)
    if a.md:
        with open(a.md, "w") as f:
            f.write(md)
    print(md)


# ------------------------------------------------------------------------------- device profile (W2b, #79)

# Runtime inspect, device level. TorchNeuron (PJRT) executes asynchronously, and the runtime writes the device trace
# (.ntff) only in session mode there (Neuron Explorer capture guide, SDK 2.34). The output directory then holds
# neff_<id>.neff next to <id>_instid_<i>_vnc_<v>.ntff, so each trace names its own NEFF (the system trace's
# module.neff_<hash> names do not map to NEFF cache files).
PROFILE_ENV = {"NEURON_RT_INSPECT_ENABLE": "1", "NEURON_RT_INSPECT_DEVICE_PROFILE": "session"}


def profile_configs(a, cfgs):
    """The configs the profile phase captures: default, plus --only names and --config extras (not the sweep)."""
    only = set(a.only or ())
    return [c for c in cfgs if c["name"] == "default" or c["name"] in only or c.get("knob") == "custom"]


def profile_env(a, cfg, out_dir):
    env = child_env(a, cfg)
    env.update(PROFILE_ENV)
    env["NEURON_RT_INSPECT_OUTPUT_DIR"] = out_dir
    if a.nki_debug_info:
        env["NKI_DEBUG_INFO"] = "True"   # compile time: kernel source + NKI call stack in the profile (recompiles)
    return env


def profile_pairs(d):
    """{id: {"neff": path | None, "ntff": [paths]}} under a runtime inspect output directory."""
    out = {}
    for root, _, files in os.walk(d):
        for f in sorted(files):
            p = os.path.join(root, f)
            if f.startswith("neff_") and f.endswith(".neff"):
                out.setdefault(f[len("neff_"):-len(".neff")], {"neff": None, "ntff": []})["neff"] = p
            elif f.endswith(".ntff"):
                out.setdefault(f.split("_", 1)[0], {"neff": None, "ntff": []})["ntff"].append(p)
    return out


def run_profile(a, cfgs):
    """One worker per (config, N, node), each with its own inspect directory, then `neuron-explorer view`."""
    root = os.path.abspath(a.profile_root or os.path.join(os.path.dirname(os.path.abspath(a.out)), "k24_profile"))
    os.makedirs(root, exist_ok=True)
    log, jl = os.path.join(root, "profile.log"), os.path.join(root, "profile.jsonl")
    me = [a.python, os.path.abspath(__file__)]
    renv = {k: v for k, v in os.environ.items() if k not in MODULE_ENVS}
    renv.update(TORCH_DEVICE_BACKEND_AUTOLOAD="0", PYTHONPATH=REPO + os.pathsep + renv.get("PYTHONPATH", ""))
    rc, _ = _spawn(me + ["--make-ref"] + _common_args(a), renv, log, a.timeout, echo=True)
    if rc != 0:
        raise SystemExit(f"reference subprocess failed (rc={rc}); see {log}")
    done = {(r["config_id"], r["N"], r["node"]) for r in _load_rows(jl) if r.get("ntffs")}
    explorer = a.explorer if (os.path.sep in a.explorer or _which(a.explorer)) else None
    if explorer is None:
        print(f"[k24-bench] {a.explorer} not found: traces are captured but not summarised", flush=True)
    rows = []
    for cfg in profile_configs(a, cfgs):
        for n in a.n:
            for node in a.nodes:
                if a.resume and (cfg["id"], n, node) in done:
                    print(f"[k24-bench] profile {cfg['name']} N={n} {node}: in {jl}, skipped (--resume)", flush=True)
                    continue
                d = os.path.join(root, cfg["id"], f"n{n}-{node}")
                if os.path.isdir(d) and os.listdir(d):
                    raise SystemExit(f"{d} is not empty: move it away or use --resume")
                os.makedirs(d, exist_ok=True)
                one = argparse.Namespace(**{**vars(a), "n": [n], "nodes": [node]})
                t = time.time()
                rc, got = _spawn(me + ["--worker", json.dumps(cfg)] + _common_args(one), profile_env(a, cfg, d), log,
                                 a.timeout, a.verbose)
                pairs = profile_pairs(d)
                row = {"bench": "k24-profile", "config": cfg["name"], "config_id": cfg["id"], "env": cfg["env"],
                       "N": n, "node": node, "dir": d, "rc": rc, "wall_s": round(time.time() - t, 1),
                       "neffs": sum(1 for p in pairs.values() if p["neff"]),
                       "ntffs": sum(len(p["ntff"]) for p in pairs.values()),
                       "unpaired_ntff": sorted(i for i, p in pairs.items() if p["ntff"] and not p["neff"]),
                       "nki_debug_info": bool(a.nki_debug_info),
                       # timings under profiling: for orientation only, never a sweep result
                       "timing_profiled": {k: got[0][k] for k in ("ms_median", "ms_min", "rel_l2", "error")
                                           if got and k in got[0]}}
                if explorer and row["ntffs"]:
                    sp = os.path.join(d, "summary.txt")
                    with open(sp, "w") as f:
                        try:
                            row["explorer_rc"] = subprocess.run(
                                [explorer, "view", "-d", d, "--output-format", "summary-text"], stdout=f,
                                stderr=subprocess.STDOUT, timeout=a.timeout).returncode
                        except subprocess.TimeoutExpired:
                            row["explorer_rc"] = "timeout"
                    row["summary"] = sp
                if not row["ntffs"]:
                    row["error"] = (f"no .ntff under {d} (worker rc={rc}); is NEURON_RT_INSPECT_DEVICE_PROFILE=session "
                                    f"honoured by this runtime?")
                with open(jl, "a") as f:
                    f.write(json.dumps(row) + "\n")
                rows.append(row)
                print(f"[k24-bench] profile {cfg['name']} N={n} {node}: rc={rc}, {row['neffs']} NEFF / "
                      f"{row['ntffs']} NTFF, {row['wall_s']} s -> {d}" + (f" ERROR {row['error']}" if row.get("error")
                                                                          else ""), flush=True)
    return rows


def _which(prog):
    for p in os.environ.get("PATH", "").split(os.pathsep):
        f = os.path.join(p, prog)
        if os.path.isfile(f) and os.access(f, os.X_OK):
            return f
    return None


# ------------------------------------------------------------------------------------ CPU reference check

class EmulatedCTE:
    """CPU stand-in for the vendored nkilib attention_cte as k24_tri_attn calls it (tp_q=True, tp_k=False,
    no causal mask, bias_heads=H): q [B, Sq, d], k [B, d, Sk], v [B, Sk, d]; position_bias [H, Sq, Sk] is held in
    bf16 (as the kernel's SBUF cache; + position_bias_lo, also bf16, with hilo); batch b uses head b // (B / H);
    out = softmax(scale * (q k + bias)) v as [B, Sq, d] (tp_out: [B, d, Sq])."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        return self

    def __call__(self, q, k, v, scale=1.0, causal_mask=True, tp_q=True, tp_k=False, tp_out=False,
                 position_bias=None, bias_heads=0, position_bias_lo=None, k24_dge="auto", k24_pt="dma", **kw):
        import torch
        B = q.shape[0]
        assert tp_q and not tp_k and not causal_mask and bias_heads and B % bias_heads == 0 and B <= MAX_BS
        bias = position_bias.to(torch.bfloat16).to(torch.float32)
        if position_bias_lo is not None:
            bias = bias + position_bias_lo.to(torch.bfloat16).to(torch.float32)
        s = scale * (torch.bmm(q.to(torch.float32), k.to(torch.float32)) + bias.repeat_interleave(B // bias_heads, 0))
        o = torch.bmm(torch.softmax(s, -1), v.to(torch.float32)).to(q.dtype)
        self.calls.append({"batch": B, "tp_out": tp_out, "lo": position_bias_lo is not None, "dge": k24_dge,
                           "pt": k24_pt})
        return o.transpose(1, 2).contiguous() if tp_out else o


def reference64(mod, z, mask):
    """Algorithms 13/14 written out in fp64 (independent of Boltz's implementation). Masked keys get weight 0; a
    row whose keys are all masked (a padded row) averages v uniformly, which is what stock's 1e9 * (mask - 1)
    bias does in fp32 (the logits vanish next to -1e9; in fp64 they would not)."""
    import torch
    x, m = z.to(torch.float64), mask.to(torch.float64)
    if not mod.starting:
        x, m = x.transpose(1, 2), m.transpose(1, 2)
    f = lambda t: t.detach().to(torch.float64)  # noqa: E731
    x = torch.nn.functional.layer_norm(x, (x.shape[-1],), f(mod.layer_norm.weight), f(mod.layer_norm.bias), 1e-5)
    B, I, J, _ = x.shape
    H, D = mod.mha.no_heads, mod.mha.c_hidden
    tri = torch.einsum("bqkc,hc->bhqk", x, f(mod.linear.weight))            # shared over rows i
    proj = lambda w: (x @ f(w).T).view(B, I, J, H, D)                      # noqa: E731
    q, k, v = proj(mod.mha.linear_q.weight), proj(mod.mha.linear_k.weight), proj(mod.mha.linear_v.weight)
    s = torch.einsum("biqhd,bikhd->bihqk", q, k) / math.sqrt(D) + tri[:, None]
    p = torch.softmax(s.masked_fill(m[:, :, None, None, :] == 0, -math.inf), -1)
    p = torch.where((m.amax(-1) == 0)[:, :, None, None, None], torch.full_like(p, 1.0 / J), p)
    o = torch.einsum("bihqk,bikhd->biqhd", p, v)
    o = (torch.sigmoid(proj(mod.mha.linear_g.weight)) * o).reshape(B, I, J, H * D) @ f(mod.mha.linear_o.weight).T
    return o.transpose(1, 2) if not mod.starting else o


def k24_call(fn, mod, x, mask):
    """k24_tri_attn.forward's call of the graph function, without torch.compile."""
    mha = mod.mha
    return fn(x, mask.to(x.dtype), mod.layer_norm.weight, mod.layer_norm.bias, mod.linear.weight,
              mha.linear_q.weight, mha.linear_k.weight, mha.linear_v.weight, mha.linear_g.weight, mha.linear_o.weight,
              bool(mod.starting), float(mod.inf), int(mha.no_heads), int(mha.c_hidden))


def cpu_reference_check(quick=False, log=print):
    """Validate (1) the fp32 reference (stock Boltz, chunked as the bench computes it) against an fp64 rewrite,
    (2) the K-24 graph functions for every LAYOUT x I_CHUNK x TPOUT x BIAS/SPLIT combination with the kernel
    emulated on CPU, the K-24 v2 graph (IMPL=v2) x V2_NORM x I_CHUNK with the v2 kernel emulated
    (k24v2.Emulated) and the K-24 v3 graph (IMPL=v3) x V3_BIAS_ADD x I_CHUNK with the v3 kernel emulated
    (k24v3_ref.Emulated), (3) the error metrics. Returns the failed checks."""
    import torch
    torch.set_grad_enabled(False)
    from boltz_neuron import k24_tri_attn as K
    fails, n_checks = [], [0]

    def check(ok, what):
        n_checks[0] += 1
        if not ok:
            fails.append(what)
            log("FAIL " + what)

    e0 = errors(torch.ones(1, 4, 4, 2), torch.ones(1, 4, 4, 2))
    check(e0["max_abs_err"] == 0 and e0["rel_l2"] == 0, "errors(x, x) == 0")
    e1 = errors(torch.full((1, 2, 2, 1), 1.5), torch.ones(1, 2, 2, 1))
    check(abs(e1["max_abs_err"] - 0.5) < 1e-12 and abs(e1["rel_l2"] - 0.5) < 1e-12, "errors: known perturbation")
    saved = {k: getattr(K, k) for k in ("_kernel", "_kernel_v2", "_kernel_v3", "I_CHUNK", "TP_OUT", "BIAS_PREC",
                                        "SPLIT", "V2_NORM", "V3_BIAS_ADD")}
    emu = EmulatedCTE()
    from boltz_neuron import k24v2
    emu2 = k24v2.Emulated()
    from boltz_neuron import k24v3_ref
    emu3 = k24v3_ref.Emulated()
    ns, chunks = ((24, 40), (16, 64)) if quick else ((24, 40, 64), (16, 32, 64))
    try:
        K._kernel = lambda: emu
        K._kernel_v2 = lambda: emu2
        K._kernel_v3 = lambda: emu3
        for i, node in enumerate(NODES):
            mod = randomize(node_class(node)(C_Z, C_HIDDEN, HEADS, inf=INF).eval(), 11 + i)
            for n in ns:
                for pad in (0, 5):
                    z, mask = make_input(n, 3, pad)
                    tag = f"{node} N={n} pad={pad}"
                    stock = mod(z, mask=mask)
                    r64 = reference64(mod, z, mask)
                    rs = errors(stock, r64)["rel_l2"]
                    check(rs < 1e-5, f"{tag}: stock fp32 vs fp64 rewrite rel_l2 {rs:.1e}")
                    dch = (mod(z, mask=mask, chunk_size=7) - stock).abs().max().item()
                    check(dch <= 1e-6, f"{tag}: chunked stock (the bench reference) vs unchunked max |d| {dch:.1e}")
                    worst = {}
                    for lay, fn in (("v1", K._forward_fn), ("v2", K._forward_fn_v2)):
                        for ic in chunks:
                            for tp in ((False, True) if lay == "v1" else (False,)):
                                outs = {}
                                for bias, split in (("bf16", "veltkamp"), ("hilo", "veltkamp"), ("hilo", "bitmask")):
                                    K.I_CHUNK, K.TP_OUT, K.BIAS_PREC, K.SPLIT = ic, tp, bias, split
                                    emu.calls.clear()
                                    o = outs[bias, split] = k24_call(fn, mod, z, mask)
                                    e = errors(o, r64, n - pad)
                                    exact = lay == "v1" and bias == "hilo"
                                    key = f"{lay} {'hilo' if exact else 'bf16-bias'}"
                                    worst[key] = max(worst.get(key, 0.0), e["rel_l2"])
                                    what = f"{tag} {lay} I_CHUNK={ic} TPOUT={int(tp)} BIAS={bias}/{split}"
                                    check(e["rel_l2"] < (3e-5 if exact else 2e-2), f"{what}: rel_l2 {e['rel_l2']:.1e}")
                                    rows = sum(c["batch"] for c in emu.calls) // HEADS   # each row exactly once
                                    check(rows == n and all(c["tp_out"] == (tp and lay == "v1") and c["lo"] == exact
                                                            for c in emu.calls), f"{what}: kernel calls {emu.calls}"[:300])
                                if lay == "v2":
                                    check(torch.equal(outs["bf16", "veltkamp"], outs["hilo", "bitmask"]),
                                          f"{tag} v2 I_CHUNK={ic}: BIAS=hilo has no effect on v2 (as documented)")
                    # K-24 v2 graph (BOLTZ_NEURON_K24_IMPL=v2) with the v2 kernel emulated: both output layouts
                    for norm in ("pe", "dve"):
                        for ic in chunks:
                            K.I_CHUNK, K.V2_NORM = ic, norm
                            emu2.calls.clear()
                            o = k24_call(K._forward_fn_k24v2, mod, z, mask)
                            e = errors(o, r64, n - pad)
                            worst["v2"] = max(worst.get("v2", 0.0), e["rel_l2"])
                            what = f"{tag} IMPL=v2 V2_NORM={norm} I_CHUNK={ic}"
                            check(e["rel_l2"] < 2e-2 and bool(torch.isfinite(o).all()),
                                  f"{what}: rel_l2 {e['rel_l2']:.1e}")
                            rows = sum(c["batch"] for c in emu2.calls) // HEADS
                            check(rows == n and all(c["norm"] == norm and c["J"] == n for c in emu2.calls),
                                  f"{what}: kernel calls {emu2.calls}"[:300])
                    K.V2_NORM = saved["V2_NORM"]
                    # K-24 v3 graph (BOLTZ_NEURON_K24_IMPL=v3) with the v3 kernel emulated (k24v3_ref.v3)
                    for ba in ("head", "pair"):
                        for ic in chunks:
                            K.I_CHUNK, K.V3_BIAS_ADD = ic, ba
                            emu3.calls.clear()
                            o = k24_call(K._forward_fn_k24v3, mod, z, mask)
                            e = errors(o, r64, n - pad)
                            worst["v3"] = max(worst.get("v3", 0.0), e["rel_l2"])
                            what = f"{tag} IMPL=v3 V3_BIAS_ADD={ba} I_CHUNK={ic}"
                            check(e["rel_l2"] < 2e-2 and bool(torch.isfinite(o).all()),
                                  f"{what}: rel_l2 {e['rel_l2']:.1e}")
                            rows = sum(c["rows"] for c in emu3.calls)
                            check(rows == n and all(c["bias_add"] == ba and c["J"] == n and c["transposed"] is
                                                    (node == "end") for c in emu3.calls),
                                  f"{what}: kernel calls {emu3.calls}"[:300])
                    K.V3_BIAS_ADD = saved["V3_BIAS_ADD"]
                    K.I_CHUNK, K.TP_OUT, K.BIAS_PREC = 64, False, "bf16"
                    dres = (k24_call(K._res_wrap(K._forward_fn), mod, z, mask) - z - k24_call(K._forward_fn, mod, z,
                                                                                            mask)).abs().max().item()
                    check(dres <= 1e-5, f"{tag}: residual graph = x + module ({dres:.1e})")
                    log(f"ok   {tag}: stock vs fp64 {rs:.1e}; emulated K-24 max rel_l2 "
                        + ", ".join(f"{k} {v:.1e}" for k, v in sorted(worst.items())))
    finally:
        for k, v in saved.items():
            setattr(K, k, v)
    log(f"{n_checks[0] - len(fails)}/{n_checks[0]} checks passed")
    return fails


# ------------------------------------------------------------------------------------------------------- CLI

def print_list(a, cfgs, dry):
    print("K-24 knobs (every one needs a fresh process; the bench runs one per configuration):")
    print(f"  {'env':34} {'default':9} {'valid':28} {'swept':16} read at / note")
    for k in KNOBS:
        valid = "|".join(v or "(unset)" for v in k.values) if k.kind == "choice" else f"int {k.lo}..{k.hi}"
        print(f"  {k.env:34} {k.default or '(unset)':9} {valid:28} {','.join(k.sweep) or '-':16} "
              f"{READ[k.read]}; {k.note}")
    print(f"\nConfiguration matrix ({len(cfgs)} one-at-a-time configs"
          + (", + default re-run" if a.repeat_default else "")
          + ", then the winners combined, chosen after the sweep):")
    bad = 0
    for c in cfgs:
        errs, warns = validate(c["env"])
        bad += bool(errs)
        flag = "INVALID " + "; ".join(errs) if errs else ("warn: " + "; ".join(warns) if warns else "ok")
        print(f"  {c['name']:40} id {c['id']}  {flag}")
    print(f"\nPer config: N = {', '.join(map(str, a.n))} x nodes {', '.join(a.nodes)}; {a.warmup} warm-up + {a.reps} "
          f"timed calls; residual graph {a.residual}; fp32 reference: stock Boltz on CPU (chunk {a.ref_chunk}), "
          f"cached in {ref_dir(a)}")
    if dry:
        me = [a.python, os.path.abspath(__file__)]
        print("\nCommands:")
        print("  " + " ".join(me + ["--make-ref"] + _common_args(a)) + "   # CPU, TORCH_DEVICE_BACKEND_AUTOLOAD=0")
        for c in cfgs:
            env = child_env(a, c)
            shown = {k: env[k] for k in sorted(env) if k in c["env"] or k in (
                "TORCHINDUCTOR_CACHE_DIR", "TORCH_NEURONX_NEFF_CACHE_DIR", "NEURON_RT_VISIBLE_CORES",
                "BOLTZ_NEURON_STOCK_ABOVE_N")}
            print(f"  [{c['name']}] " + " ".join(f"{k}={v}" for k, v in shown.items()) + " "
                  + " ".join(me + ["--worker", "'<config json>'"] + _common_args(a)))
        stray = sorted(k for k in os.environ if k in MODULE_ENVS)
        if stray:
            print(f"\nNote: {', '.join(stray)} set in this shell; removed for every config (defaults = code defaults).")
    return bad


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    m = ap.add_mutually_exclusive_group()
    m.add_argument("--list", action="store_true", help="knob table + configuration matrix (no torch import)")
    m.add_argument("--dry-run", action="store_true", help="--list + subprocess commands, env and cache dirs")
    m.add_argument("--cpu-reference-check", action="store_true", help="validate reference and K-24 math on CPU")
    m.add_argument("--worker", metavar="JSON", help=argparse.SUPPRESS)
    m.add_argument("--make-ref", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--quick", action="store_true", help="--cpu-reference-check on fewer shapes")
    ap.add_argument("--phase", choices=("all", "sweep", "combo", "summary", "profile", "gate"), default="all",
                    help="sweep: one-at-a-time; combo: winners of the rows in --out; summary: markdown only; "
                         "profile: device-level traces of default (+ --only / --config) per N and node; "
                         "gate: exit 0 only if --gate's config beats default in --out (see gate())")
    ap.add_argument("--gate", metavar="NAME", help="gate phase: the configuration that must beat default")
    ap.add_argument("--profile-root", default=None, help="profile phase output (default: <out dir>/k24_profile)")
    ap.add_argument("--explorer", default="neuron-explorer", help="profile phase: neuron-explorer executable")
    ap.add_argument("--nki-debug-info", action="store_true",
                    help="profile phase: compile with NKI_DEBUG_INFO=True (kernel source in the trace; recompiles)")
    ap.add_argument("--n", type=int, nargs="+", default=list(NS_DEFAULT), help="padded token counts")
    ap.add_argument("--nodes", nargs="+", choices=NODES, default=list(NODES))
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--residual", action="store_true",
                    help="time the trunk's residual graph (x + attention, LAYER_FUSE=pair/XLAYER); errors on out - x")
    ap.add_argument("--pad", type=int, default=0, help="padded (masked) tokens at the end of each input")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layer", type=int, default=0, help="pairformer layer whose weights are used")
    ap.add_argument("--ckpt", default="~/.boltz/boltz2_conf.ckpt", help="Boltz-2 checkpoint ('' = random weights)")
    ap.add_argument("--require-ckpt", action="store_true", help="fail instead of falling back to random weights")
    ap.add_argument("--ref-root", default="~/.cache/k24_bench/ref", help="cache of fp32 references")
    ap.add_argument("--ref-chunk", type=int, default=32, help="row chunk of the CPU fp32 reference")
    ap.add_argument("--cache-root", default="/tmp/k24_bench_cache", help="per-config compile caches")
    ap.add_argument("--shared-cache", action="store_true", help="use the shell's compile caches for every config")
    ap.add_argument("--core", default="0", help="NEURON_RT_VISIBLE_CORES when the shell does not set it")
    ap.add_argument("--config", action="append", default=[], metavar="[NAME:]K24_X=v,...",
                    help="extra configuration (repeatable), e.g. K24_I_CHUNK=104")
    ap.add_argument("--only", nargs="+", metavar="NAME", help="run only these configs (+ default)")
    ap.add_argument("--no-repeat-default", dest="repeat_default", action="store_false",
                    help="do not re-run the default at the end (drift check)")
    ap.add_argument("--min-gain", type=float, default=0.01, help="winner: gmean time ratio < 1 - this")
    ap.add_argument("--acc-tol", type=float, default=0.10, help="winner: max rel_l2 <= default's x (1 + this)")
    ap.add_argument("--resume", action="store_true", help="skip configs already complete in --out")
    ap.add_argument("--timeout", type=float, default=4 * 3600, help="seconds per subprocess")
    ap.add_argument("--out", default="k24_bench.jsonl")
    ap.add_argument("--md", default=None, help="markdown summary path (default: <out>.md)")
    ap.add_argument("--python", default=sys.executable, help="interpreter for the subprocesses")
    ap.add_argument("--no-preamble", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--device", default="neuron", help=argparse.SUPPRESS)   # worker; "cpu" only in tests
    ap.add_argument("--verbose", action="store_true", help="echo worker output")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    if a.reps < 2:
        raise SystemExit("--reps must be >= 2")
    if a.make_ref:
        return ref_main(a)
    if a.worker:
        return worker_main(a)
    if a.cpu_reference_check:
        fails = cpu_reference_check(quick=a.quick)
        return 1 if fails else 0
    cfgs = build_matrix(extra=[parse_config(s) for s in a.config], only=a.only)
    if a.list or a.dry_run:
        return 1 if print_list(a, cfgs, a.dry_run) else 0
    a.md = a.md or os.path.splitext(a.out)[0] + ".md"
    if a.phase == "gate":
        if not a.gate:
            raise SystemExit("--phase gate needs --gate NAME")
        rows = [r for r in _load_rows(a.out) if r.get("residual", a.residual) == a.residual
                and r.get("pad", a.pad) == a.pad]
        ok, why = gate(rows, a.gate, a.n, a.min_gain, a.acc_tol)
        print(f"[k24-bench] gate {a.gate}: {'PASS' if ok else 'FAIL'}: {why}", flush=True)
        return 0 if ok else 1
    if a.phase == "summary":
        rows = _load_rows(a.out)
        md = markdown(rows, analyse(rows, a.min_gain, a.acc_tol))
        open(a.md, "w").write(md)
        print(md)
        return 0
    bad = [f"{c['name']}: {e}" for c in cfgs for e in validate(c["env"])[0]]
    if bad:
        raise SystemExit("invalid configurations:\n  " + "\n  ".join(bad))
    if a.phase == "profile":
        rows = run_profile(a, cfgs)
        return 1 if any(r.get("error") for r in rows) else 0
    run_sweep(a, cfgs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
