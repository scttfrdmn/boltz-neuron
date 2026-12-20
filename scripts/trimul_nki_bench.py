#!/usr/bin/env python3
"""SP-TUNE(trimul-nki) checks and device benchmark of BOLTZ_NEURON_TRIMUL_NKI (tutorial #80, trnsci/trnsci#142).

Phases:
  kernels  (no device)  the three NKI kernels compiled to trn2 NEFFs (NKI trace + neuronx-cc): seconds, NEFF size
  graphs   (no device)  the patches trimul graph functions (_tm_prologue, _tm_mid, _tm_epilogue_res, _tm_epilogue,
                        _tail_plus_pro) through torch.compile(backend="neuron") in compile-only mode, stock and NKI;
                        one subprocess per (mode, N) with its own NEFF cache, NEFFs counted after it exits
  bench    (trn2)       per-call device time of the same graphs, stock vs NKI, and the error of the trimul pair
                        (tri_mul_out + tri_mul_in as the trunk runs it: prologue, bmm, _tm_mid, bmm, _tm_epilogue_res)
                        against a CPU fp32 reference, with Boltz-2 trunk weights of one layer if the checkpoint is found;
                        with a transition mode also the error of the pair transition graph (noseq)
  acc      (no device)  SP-TRANSITION: the pair transition kernel in nki.simulate (through the installed
                        _noseq_transition) vs CPU fp32, next to the stock bf16 function vs CPU fp32; same weights
SP-TRANSITION (BOLTZ_NEURON_TRANSITION_NKI, boltz_neuron/sp_transition_nki.py): modes transition / transition_stock
install the pair transition kernel (hidden fused / stock) instead of the trimul kernels; graphs noseq
(_noseq_transition) and tailpro (_tail_plus_pro, whose layer tail then runs the kernel) are the two call sites:
  python scripts/trimul_nki_bench.py --phase kernels --n 416 960 --kernels transition
  python scripts/trimul_nki_bench.py --phase graphs --n 416 960 --modes stock transition --graphs noseq tailpro
  python scripts/trimul_nki_bench.py --phase acc --n 64 416 960 --modes transition transition_stock
  python scripts/trimul_nki_bench.py --phase bench --n 416 960 --modes stock transition --graphs noseq tailpro
Without the checkpoint the weights are random at Boltz's init scale (PairformerLayer init + 0.05 N(0, 1); fc3, which
Boltz zero-initialises, then has std 0.05 ~ 1 / sqrt(512)).

  python scripts/trimul_nki_bench.py --phase kernels --n 416 960
  python scripts/trimul_nki_bench.py --phase graphs --n 416 960
  python scripts/trimul_nki_bench.py --phase bench --n 416 960 --modes stock nki nki_fused --out trimul_nki.jsonl
  python scripts/trimul_nki_bench.py --phase bench --n 960 --modes nki_fused --tail nki --graphs tailpro --out ...
                                      # the NKI prologue inside _tail_plus_pro too (BOLTZ_NEURON_TRIMUL_NKI_TAIL=nki)
The XLAYER trunk runs one tailpro + one mid + one epires per layer: their sum is the glue per layer.
--rstd gps: the NKI modes' kernels with the LayerNorm rsqrt on GpSimd (BOLTZ_NEURON_TRIMUL_NKI_RSTD=gps in the model;
the bench never reads that variable). --no-chain: bench without the pair-chain error, so only the --graphs graphs
compile and run (a device profile then holds just those NEFFs):
  NEURON_RT_INSPECT_ENABLE=1 NEURON_RT_INSPECT_DEVICE_PROFILE=session NEURON_RT_INSPECT_OUTPUT_DIR=prof/mid960 \
    python scripts/trimul_nki_bench.py --phase bench --n 960 --modes nki_fused --graphs mid --reps 1 --warmup 0 --no-chain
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
GRAPHS = ("pro", "mid", "epires", "epi", "tailpro", "noseq")
MODES = ("stock", "nki", "nki_fused", "transition", "transition_stock")
TRANSITION_MODES = {"transition": "fused", "transition_stock": "stock"}   # BOLTZ_NEURON_TRANSITION_NKI hidden mode
KERNEL_SETS = ("trimul", "transition")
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
    if a.workdir:
        os.makedirs(a.workdir, exist_ok=True)
    for n in a.n:
        NN = n * n
        rnd = lambda *s: np.random.randn(*s).astype(bf)
        cases = {}
        if "trimul" in a.kernels:
            pro = (rnd(C), rnd(C), rnd(2 * C, C), rnd(2 * C, C))
            epi = (rnd(C), rnd(C), rnd(C, C), rnd(C, C))
            mask = np.ones(NN, dtype=bf)
            cases.update({
                "trimul_prologue": (K.trimul_prologue, (rnd(NN, C), mask, *pro), {}),
                "trimul_epilogue(res)": (K.trimul_epilogue, (rnd(C, NN), rnd(NN, C), *epi), {"res": rnd(NN, C)}),
                "trimul_mid": (K.trimul_mid, (rnd(C, NN), rnd(NN, C), *epi, rnd(NN, C), mask, *pro), {}),
            })
        if "transition" in a.kernels:
            from boltz_neuron import transition_nki_kernel as TK
            targs = TK.compile_args(n)
            cases["pair_transition"] = (TK.pair_transition, targs, {})
            cases["pair_transition(hidden=stock)"] = (TK.pair_transition, targs, {"hidden": "stock"})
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
    fns = c(P._noseq_transition)
    tw = _tr_w(lay)
    return {
        "pro": lambda: fp(z, pm, *po),
        "mid": lambda: fm(o, xn, *eo, z, pm, *pi),
        "epires": lambda: fer(o, xn, *ei, z),
        "epi": lambda: fe(o, xn, *ei),
        "tailpro": lambda: ftp(s, z, tok, pm, lay, po),
        "noseq": lambda: fns(z, *tw),
    }, {"pro": fp, "mid": fm, "epires": fer}


def _tr_w(lay):
    """The pair transition's weights (LayerNorm w / b, fc1, fc2, fc3), as patches._noseq_transition takes them."""
    t = lay.transition_z
    return t.norm.weight, t.norm.bias, t.fc1.weight, t.fc2.weight, t.fc3.weight


def transition_errors(P, torch, out, z32, lay32, stock_bf16=None):
    """rel-L2 of a pair transition output (z + T(z), [1, N, N, C]) against the CPU fp32 function of the bf16-rounded
    input and the fp32 weights: of the output and of the update out - z (the transition's own error; the output's is
    dominated by the residual's bf16 rounding). stock_bf16: the CPU bf16 stock output, reported the same way."""
    f32 = torch.float32
    zb = z32.to(torch.bfloat16).to(f32)
    with torch.no_grad():
        ref = _stock_noseq(P)(zb, *(t.to(f32) for t in _tr_w(lay32))).to(f32)

    def err(o):
        o = o.cpu().to(f32)
        return (float((o - ref).norm() / ref.norm()), float(((o - zb) - (ref - zb)).norm() / (ref - zb).norm()),
                float((o - ref).abs().max()))

    r = dict(zip(("out_rel_l2", "update_rel_l2", "out_max_abs"), err(out)))
    if stock_bf16 is not None:
        r.update(zip(("stock_out_rel_l2", "stock_update_rel_l2", "stock_out_max_abs"), err(stock_bf16)))
        r["ratio_out"] = r["out_rel_l2"] / r["stock_out_rel_l2"]
        r["ratio_update"] = r["update_rel_l2"] / r["stock_update_rel_l2"]
    return r


def _stock_noseq(P):
    """The stock _noseq_transition (the one BOLTZ_NEURON_TRANSITION_NKI replaced, if installed)."""
    orig = getattr(P, "_sp_transition_nki_orig", None)
    return orig["_noseq_transition"] if orig else P._noseq_transition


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
    from boltz_neuron import sp_transition_nki as TR
    if a.mode in TRANSITION_MODES:
        TR.install(hidden=TRANSITION_MODES[a.mode])
    elif a.mode != "stock":
        T.install(mid="fused" if a.mode == "nki_fused" else "split", tail=a.tail, rstd=a.rstd)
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
                       "tail": a.tail if a.mode in ("nki", "nki_fused") else None,
                       "rstd": a.rstd if a.mode in ("nki", "nki_fused") else None}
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
            if a.phase == "bench" and "noseq" in a.graphs:
                row = {"phase": "bench", "mode": a.mode, "graph": "transition_error", "N": n, "pad": a.pad,
                       "weights": wsrc}
                try:
                    out = calls["noseq"]()
                    zc = z.cpu()
                    with torch.no_grad():
                        sb = _stock_noseq(P)(zc, *(t.cpu() for t in _tr_w(lay)))     # CPU bf16 stock
                    row.update(transition_errors(P, torch, out, z32, lay32, stock_bf16=sb))
                except Exception as e:
                    row["error"] = f"{type(e).__name__}: {e}"[:2000]
                emit(row, a.out)
            if a.phase == "bench" and a.mode not in TRANSITION_MODES and not a.no_chain:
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
    if a.mode in TRANSITION_MODES:
        TR.uninstall()
    elif a.mode != "stock":
        T.uninstall()


def phase_acc(a):
    """SP-TRANSITION accuracy without a device: the kernel in nki.simulate through the installed _noseq_transition
    (CPU tensors take the kernel path), vs the CPU fp32 function, next to the CPU bf16 stock function."""
    import torch
    import nki
    import boltz_neuron.patches as P
    from boltz_neuron import sp_transition_nki as TR
    from boltz_neuron import transition_nki_kernel as TK
    from boltz_neuron.nki_strict import SimStrict

    lay32, wsrc = _weights(torch, a.layer, a.seed)
    tw = tuple(t.detach().to(torch.bfloat16) for t in _tr_w(lay32))
    for mode in a.modes:
        if mode not in TRANSITION_MODES:
            continue
        for n in a.n:
            row = {"phase": "acc", "mode": mode, "graph": "transition", "N": n, "weights": wsrc, "device": "sim",
                   "strict": a.strict}
            st = SimStrict(TK.__file__) if a.strict else None
            sim = nki.simulate(TK.pair_transition)

            def kern(*args, **kw):
                if st is None:
                    return sim(*args, **kw)
                with st:
                    return sim(*args, **kw)

            TR.uninstall()
            TR._DEVICE_TYPES = ("cpu",)
            TR.install(kernels={TR.KERNEL: lambda *t, **kw: torch.as_tensor(kern(*t, **kw))},
                       hidden=TRANSITION_MODES[mode])
            try:
                z32 = _inputs(torch, n, a.pad, a.seed, torch.device("cpu"))[0]
                z = z32.to(torch.bfloat16)
                t = time.time()
                with torch.no_grad():
                    out = P._noseq_transition(z, *tw)
                    row["sim_s"] = round(time.time() - t, 1)
                    sb = _stock_noseq(P)(z, *tw)
                row.update(transition_errors(P, torch, out, z32, lay32, stock_bf16=sb))
                d = out.to(torch.float32) - sb.to(torch.float32)
                row.update(vs_stock_rel_l2=float(d.norm() / sb.to(torch.float32).norm()),
                           vs_stock_mismatched=float((d != 0).to(torch.float32).mean()),
                           ok=bool(row["ratio_out"] <= 1.1 and row["ratio_update"] <= 1.1))
                if st is not None:
                    row["strict_errors"] = {f"{k[0]} {k[1]} L{k[2]}: {k[3]}": v for k, v in st.errors().items()}
                    row["ok"] = row["ok"] and not row["strict_errors"]
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"[:2000]
            finally:
                TR.uninstall()
                TR._DEVICE_TYPES = ("neuron",)
            emit(row, a.out)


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
        env.pop("BOLTZ_NEURON_TRANSITION_NKI", None)
        env.pop("BOLTZ_NEURON_TRIMUL_NKI_RSTD", None)   # never read here: --rstd says it (the worker installs the kernels)
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--phase", a.phase, "--mode", mode,
               "--n", *map(str, ns), "--graphs", *a.graphs, "--pad", str(a.pad), "--layer", str(a.layer),
               "--reps", str(a.reps), "--warmup", str(a.warmup), "--seed", str(a.seed), "--tail", a.tail,
               "--rstd", a.rstd]
        if a.no_preamble:
            cmd.append("--no-preamble")
        if a.no_chain:
            cmd.append("--no-chain")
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
    ap.add_argument("--phase", choices=("kernels", "graphs", "bench", "acc"), required=True)
    ap.add_argument("--kernels", nargs="+", default=["trimul"], choices=KERNEL_SETS, help="kernels phase: which")
    ap.add_argument("--strict", action="store_true", help="acc phase: run the simulator under nki_strict.SimStrict")
    ap.add_argument("--n", type=int, nargs="+", default=[416, 960])
    ap.add_argument("--graphs", nargs="+", default=list(GRAPHS), choices=GRAPHS)
    ap.add_argument("--modes", nargs="+", default=["stock", "nki"], choices=MODES,
                    help="nki: _tm_mid as epilogue(res) + prologue kernels (BOLTZ_NEURON_TRIMUL_NKI=1); "
                         "nki_fused: as the one-kernel trimul_mid (=fused); transition / transition_stock: the pair "
                         "transition kernel (BOLTZ_NEURON_TRANSITION_NKI=1 / =stock)")
    ap.add_argument("--pad", type=int, default=11, help="masked (padding) tokens at the end, as a padded target")
    ap.add_argument("--layer", type=int, default=0, help="trunk layer whose weights are used (checkpoint)")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tail", choices=("stock", "nki"), default="stock",
                    help="NKI modes: the prologue inside _tail_plus_pro (BOLTZ_NEURON_TRIMUL_NKI_TAIL)")
    ap.add_argument("--rstd", choices=("act", "gps"), default="act",
                    help="NKI modes: the kernels' LayerNorm 1 / sqrt (BOLTZ_NEURON_TRIMUL_NKI_RSTD; the env var itself "
                         "is not read here, the worker installs the kernels)")
    ap.add_argument("--no-chain", action="store_true",
                    help="bench: skip the trimul pair-chain error (stock / NKI modes), which compiles and runs the pro, "
                         "mid and epires graphs and two eager bmm whatever --graphs says; then a run (e.g. a device "
                         "profile) executes only the --graphs graphs")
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
    if a.phase == "acc":
        return phase_acc(a)
    return phase_spawn(a)


if __name__ == "__main__":
    main()
