#!/usr/bin/env python3
"""SP-TUNE(trimul-nki) checks and device benchmark of BOLTZ_NEURON_TRIMUL_NKI (tutorial #80, trnsci/trnsci#142).

Phases:
  kernels  (no device)  the three NKI kernels compiled to trn2 NEFFs (NKI trace + neuronx-cc): seconds, NEFF size
  graphs   (no device)  the patches trimul graph functions (_tm_prologue, _tm_mid, _tm_epilogue_res, _tm_epilogue,
                        _tail_plus_pro) through torch.compile(backend="neuron") in compile-only mode, stock and NKI;
                        one subprocess per (mode, N) with its own NEFF cache, NEFFs counted after it exits
  bench    (trn2)       per-call device time of the same graphs, stock vs NKI, and the error of the trimul pair
                        (tri_mul_out + tri_mul_in as the trunk runs it: prologue, bmm, _tm_mid, bmm, _tm_epilogue_res)
                        against a CPU fp32 reference, with Boltz-2 trunk weights of one layer if the checkpoint is found

  python scripts/trimul_nki_bench.py --phase kernels --n 416 960
  python scripts/trimul_nki_bench.py --phase graphs --n 416 960
  python scripts/trimul_nki_bench.py --phase bench --n 416 960 --modes stock nki nki_fused --out trimul_nki.jsonl
  python scripts/trimul_nki_bench.py --phase bench --n 960 --modes nki_fused --tail nki --graphs tailpro --out ...
                                      # the NKI prologue inside _tail_plus_pro too (BOLTZ_NEURON_TRIMUL_NKI_TAIL=nki)
The XLAYER trunk runs one tailpro + one mid + one epires per layer: their sum is the glue per layer.
  python scripts/trimul_nki_bench.py --phase bench --n 64 --device cpu --no-preamble --graphs pro mid epires
                                      # off device: the error plumbing (CPU bf16 stock chain vs fp32: ~5e-3)
Environment as the port's trn2 runs: NEURON_PLATFORM_TARGET_OVERRIDE=trn2 NEURON_LOGICAL_NC_CONFIG=2 (off device also
NEURON_RT_FAKE_INSTANCE_TYPE=trn2.48xlarge). One JSON line per result on stdout (prefix TRIMULNKI), --out appends.
"""
import argparse
import copy
import glob
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
PREFIX = "TRIMULNKI "
C = 128
GRAPHS = ("pro", "mid", "epires", "epi", "tailpro")
MODES = ("stock", "nki", "nki_fused")
CKPT = os.path.expanduser("~/.boltz/boltz2_conf.ckpt")


def emit(row, out=None):
    line = json.dumps(row)
    print(PREFIX + line, flush=True)
    if out:
        with open(out, "a") as f:
            f.write(line + "\n")


# ----------------------------------------------------------------------------------------------- kernels (no device)
def compile_kernel_neff(kernel, args, kwargs, outdir):
    """NKI trace + neuronx-cc for the current target/LNC, no execution. Returns (trace s, neuronx-cc s, NEFF bytes)."""
    import dataclasses
    from nki._standalone.execute import _resolve_framework_and_get_kernel_frontend
    from nki.compiler.driver import _compile_bir_to_neff, _tensor_inputs
    from nki.framework.compiled import compile_kernel_to_nir

    kern, frontend = _resolve_framework_and_get_kernel_frontend(kernel, sys._getframe(0), *args, **kwargs)
    inputs = kern._bind_args(args, kwargs)
    opts = dataclasses.replace(kern._compile_opts(), artifacts_dir=outdir, output_path=os.path.join(outdir, "kernel.neff"))
    t0 = time.time()
    nir = compile_kernel_to_nir(kern, inputs=inputs, compile_opts=opts, frontend=frontend, enable_cache=False)
    t1 = time.time()
    _compile_bir_to_neff(nir, opts, _tensor_inputs(inputs))
    t2 = time.time()
    size = sum(os.path.getsize(p) for p in glob.glob(os.path.join(outdir, "**", "*.neff"), recursive=True))
    return t1 - t0, t2 - t1, size, opts


def phase_kernels(a):
    import numpy as np
    import ml_dtypes
    from boltz_neuron import trimul_nki_kernels as K

    bf = ml_dtypes.bfloat16
    for n in a.n:
        NN = n * n
        rnd = lambda *s: np.random.randn(*s).astype(bf)
        pro = (rnd(C), rnd(C), rnd(2 * C, C), rnd(2 * C, C))
        epi = (rnd(C), rnd(C), rnd(C, C), rnd(C, C))
        mask = np.ones(NN, dtype=bf)
        cases = {
            "trimul_prologue": (K.trimul_prologue, (rnd(NN, C), mask, *pro), {}),
            "trimul_epilogue(res)": (K.trimul_epilogue, (rnd(C, NN), rnd(NN, C), *epi), {"res": rnd(NN, C)}),
            "trimul_mid": (K.trimul_mid, (rnd(C, NN), rnd(NN, C), *epi, rnd(NN, C), mask, *pro), {}),
        }
        for name, (k, args, kw) in cases.items():
            row = {"phase": "kernels", "kernel": name, "N": n}
            with tempfile.TemporaryDirectory(prefix="trimul_nki_", dir=a.workdir) as d:
                try:
                    tr, cc, size, opts = compile_kernel_neff(k, args, kw, d)
                    row.update(target=str(opts.target), lnc=opts.lnc, trace_s=round(tr, 1), neuronx_cc_s=round(cc, 1),
                               neff_mb=round(size / 1e6, 2), ok=size > 0)
                except Exception as e:
                    row.update(ok=False, error=f"{type(e).__name__}: {e}"[:2000])
            emit(row, a.out)


# ------------------------------------------------------------------------------------------------- graphs and bench
def _inputs(torch, n, pad, seed, dev):
    g = torch.Generator().manual_seed(seed + n)
    z = torch.randn(1, n, n, C, generator=g)
    tok = torch.ones(n)
    if pad:
        tok[n - pad:] = 0
    pm = (tok[:, None] * tok[None, :])[None]
    s = torch.randn(1, n, 384, generator=g)
    return z, pm, tok[None], s


def _weights(torch, layer, seed):
    """(PairformerLayer fp32 eval, source): Boltz-2 trunk layer `layer` if the checkpoint is there, else random."""
    from boltz.model.layers.pairformer import PairformerLayer

    torch.manual_seed(seed)                       # module init draws from the global RNG: same weights in every worker
    lay = PairformerLayer(token_s=384, token_z=C, num_heads=16, v2=True).eval()
    if os.path.exists(CKPT):
        sd = torch.load(CKPT, map_location="cpu", weights_only=False)["state_dict"]
        pre = f"pairformer_module.layers.{layer}."
        lay.load_state_dict({k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}, strict=True)
        return lay, f"boltz2_conf pairformer layer {layer}"
    with torch.no_grad():
        for p in lay.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return lay, "random"


def _tm_w(m):
    return ((m.norm_in.weight, m.norm_in.bias, m.p_in.weight, m.g_in.weight),
            (m.norm_out.weight, m.norm_out.bias, m.p_out.weight, m.g_out.weight))


def _pair_chain(P, torch, fns, z, pm, lay):
    """tri_mul_out + tri_mul_in with residuals, as patches._tm_pair_forward / _layer_pair_from_pro run them."""
    (po, eo), (pi, ei) = _tm_w(lay.tri_mul_out), _tm_w(lay.tri_mul_in)
    xn, a, b = fns["pro"](z, pm, *po)
    o = torch.bmm(a, b.transpose(1, 2))
    z2, xn2, a2, b2 = fns["mid"](o, xn, *eo, z, pm, *pi)
    o2 = torch.bmm(a2.transpose(1, 2), b2)
    return fns["epires"](o2, xn2, *ei, z2)


def _graph_calls(P, torch, n, dev, lay, z, pm, tok, s):
    """name -> zero-arg callable of one compiled graph with fixed device inputs (as the trunk calls it)."""
    backend = "neuron" if dev.type == "neuron" else "eager"
    c = lambda f: torch.compile(f, backend=backend, fullgraph=True, dynamic=False)
    (po, eo), (pi, ei) = _tm_w(lay.tri_mul_out), _tm_w(lay.tri_mul_in)
    g = torch.Generator().manual_seed(n)
    o = (torch.randn(C, n, n, generator=g) * 4).to(torch.bfloat16).to(dev)     # made on the CPU: no eager device ops
    xn = torch.randn(1, n, n, C, generator=g).to(torch.bfloat16).to(dev)       # (compile-only mode has no runtime)
    fp, fm, fe, fer, ftp = c(P._tm_prologue), c(P._tm_mid), c(P._tm_epilogue), c(P._tm_epilogue_res), c(P._tail_plus_pro)
    return {
        "pro": lambda: fp(z, pm, *po),
        "mid": lambda: fm(o, xn, *eo, z, pm, *pi),
        "epires": lambda: fer(o, xn, *ei, z),
        "epi": lambda: fe(o, xn, *ei),
        "tailpro": lambda: ftp(s, z, tok, pm, lay, po),
    }, {"pro": fp, "mid": fm, "epires": fer}


def _sync(torch):
    f = getattr(getattr(torch, "neuron", None), "synchronize", None)
    if f is None and hasattr(torch, "accelerator"):
        f = torch.accelerator.synchronize
    return f


def worker(a):
    """One process: --mode stock|nki, every N; times graphs (bench) or only compiles them (graphs, compile-only)."""
    import torch
    if not a.no_preamble:
        from boltz_neuron import preamble
        preamble.apply()
    import boltz_neuron.patches as P0
    P = sys.modules.get("patches", P0)          # the copy the preamble applied (top-level `patches`), if any
    from boltz_neuron import sp_trimul_nki as T
    if a.mode != "stock":
        T.install(mid="fused" if a.mode == "nki_fused" else "split", tail=a.tail)
    dev = torch.device(a.device)
    sync = _sync(torch) if a.phase == "bench" and a.device != "cpu" else (lambda: None)
    lay32, wsrc = _weights(torch, a.layer, a.seed)
    lay = copy.deepcopy(lay32).to(torch.bfloat16).to(dev)     # Module.to is in place: keep lay32 fp32 on the CPU
    with torch.inference_mode():
        for n in a.n:
            z32, pm32, tok32, s32 = _inputs(torch, n, a.pad, a.seed, dev)
            z, pm, tok, s = (t.to(torch.bfloat16).to(dev) for t in (z32, pm32, tok32, s32))
            calls, chain_fns = _graph_calls(P, torch, n, dev, lay, z, pm, tok, s)
            for name in a.graphs:
                row = {"phase": a.phase, "mode": a.mode, "graph": name, "N": n, "pad": a.pad, "weights": wsrc,
                       "tail": a.tail if a.mode != "stock" else None}
                try:
                    t = time.perf_counter()
                    calls[name]()
                    sync()
                    row["first_call_s"] = round(time.perf_counter() - t, 2)
                    if a.phase == "bench":
                        for _ in range(a.warmup):
                            calls[name]()
                        sync()
                        ts = []
                        for _ in range(a.reps):
                            t = time.perf_counter()
                            calls[name]()
                            sync()
                            ts.append(1e3 * (time.perf_counter() - t))
                        row.update(ms_median=round(statistics.median(ts), 3), ms_min=round(min(ts), 3),
                                   ms_max=round(max(ts), 3))
                except Exception as e:
                    row["error"] = f"{type(e).__name__}: {e}"[:2000]
                emit(row, a.out)
            if a.phase == "bench":
                row = {"phase": "bench", "mode": a.mode, "graph": "pair_chain_error", "N": n, "pad": a.pad,
                       "weights": wsrc}
                try:
                    f32 = torch.float32          # not .float(): the preamble redirects Tensor.float (bf16 stays bf16)
                    out = _pair_chain(P, torch, chain_fns, z, pm, lay).cpu().to(f32)
                    zb = z.cpu().to(f32)
                    ref = ref_chain(P, torch, z32, pm32, lay32)
                    upd, rupd = out - zb, ref - z32.to(torch.bfloat16).to(f32)
                    row.update(update_rel_l2=float((upd - rupd).norm() / rupd.norm()),
                               out_rel_l2=float((out - ref).norm() / ref.norm()),
                               out_max_abs=float((out - ref).abs().max()))
                except Exception as e:
                    row["error"] = f"{type(e).__name__}: {e}"[:2000]
                emit(row, a.out)
    if a.mode != "stock":
        T.uninstall()


def ref_chain(P, torch, z32, pm32, lay32):
    """CPU fp32 reference of the pair chain from the bf16-rounded input and the fp32 weights. The installed graph
    functions take their previous (stock) path for CPU fp32 tensors, so the current ones serve in both modes."""
    fns = {"pro": P._tm_prologue, "mid": P._tm_mid, "epires": P._tm_epilogue_res}
    with torch.no_grad():
        return _pair_chain(P, torch, fns, z32.to(torch.bfloat16).to(torch.float32), pm32, lay32).to(torch.float32)


def phase_spawn(a):
    """graphs / bench: one subprocess per mode (graphs: and per N, compile-only, private NEFF cache)."""
    jobs = []
    for mode in a.modes:
        for ns in ([[n] for n in a.n] if a.phase == "graphs" else [a.n]):
            jobs.append((mode, ns))
    if a.workdir:
        os.makedirs(a.workdir, exist_ok=True)      # mkdtemp needs the parent (window 10.5: every step failed in 1 s)
    for mode, ns in jobs:
        env = dict(os.environ)
        cache = tempfile.mkdtemp(prefix=f"neff_{mode}_{'_'.join(map(str, ns))}_", dir=a.workdir)
        env.setdefault("TORCH_NEURONX_NEFF_CACHE_DIR", cache)
        if a.phase == "graphs":
            env.update(TORCH_NEURONX_COMPILE_ONLY="1", TORCH_NEURONX_NEFF_CACHE_DIR=cache)
            for k, v in (("BOLTZ_NEURON_AOT_CACHE", "0"), ("TORCHINDUCTOR_AUTOGRAD_CACHE", "0"),
                         ("TORCHINDUCTOR_FX_GRAPH_CACHE", "0"), ("NKI_ENABLE_TRACE_CACHE", "0")):
                env.setdefault(k, v)
        env.pop("BOLTZ_NEURON_TRIMUL_NKI", None)          # the worker installs the feature itself (--mode, --tail)
        env.pop("BOLTZ_NEURON_TRIMUL_NKI_TAIL", None)
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--phase", a.phase, "--mode", mode,
               "--n", *map(str, ns), "--graphs", *a.graphs, "--pad", str(a.pad), "--layer", str(a.layer),
               "--reps", str(a.reps), "--warmup", str(a.warmup), "--seed", str(a.seed), "--tail", a.tail]
        if a.no_preamble:
            cmd.append("--no-preamble")
        cmd += ["--device", a.device]
        t = time.time()
        p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=a.timeout)
        wall = time.time() - t
        rows = [json.loads(l[len(PREFIX):]) for l in p.stdout.splitlines() if l.startswith(PREFIX)]
        for r in rows:
            emit(r, a.out)
        neffs = sorted(os.path.getsize(f) for f in glob.glob(os.path.join(cache, "**", "*.neff"), recursive=True))
        emit({"phase": a.phase, "mode": mode, "N": ns, "subprocess_s": round(wall, 1), "returncode": p.returncode,
              "neffs": len(neffs), "neff_mb": [round(x / 1e6, 2) for x in neffs], "neff_cache": cache,
              **({"tail": p.stdout[-3000:]} if p.returncode or not rows else {})}, a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=("kernels", "graphs", "bench"), required=True)
    ap.add_argument("--n", type=int, nargs="+", default=[416, 960])
    ap.add_argument("--graphs", nargs="+", default=list(GRAPHS), choices=GRAPHS)
    ap.add_argument("--modes", nargs="+", default=["stock", "nki"], choices=MODES,
                    help="nki: _tm_mid as epilogue(res) + prologue kernels (BOLTZ_NEURON_TRIMUL_NKI=1); "
                         "nki_fused: as the one-kernel trimul_mid (=fused)")
    ap.add_argument("--pad", type=int, default=11, help="masked (padding) tokens at the end, as a padded target")
    ap.add_argument("--layer", type=int, default=0, help="trunk layer whose weights are used (checkpoint)")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tail", choices=("stock", "nki"), default="stock",
                    help="NKI modes: the prologue inside _tail_plus_pro (BOLTZ_NEURON_TRIMUL_NKI_TAIL)")
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--workdir", default=None, help="parent of the NEFF caches / kernel artifacts (default: TMPDIR)")
    ap.add_argument("--out", default=None, help="append the JSON lines here")
    ap.add_argument("--no-preamble", action="store_true", help="skip boltz_neuron.preamble.apply() in the workers")
    ap.add_argument("--device", default="neuron", help="cpu: check this script's error plumbing (stock bf16 on CPU, eager)")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--mode", default="stock", help=argparse.SUPPRESS)
    a = ap.parse_args()
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
    if a.worker:
        a.out = None
        return worker(a)
    if a.phase == "kernels":
        return phase_kernels(a)
    return phase_spawn(a)


if __name__ == "__main__":
    main()
