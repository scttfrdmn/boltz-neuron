#!/usr/bin/env python3
"""K-24 v3, step 1 (tutorial #79): stabiliser statistics of the triangle-attention scores on real Boltz-2 trunk
activations. CPU only, fp32, stock Boltz-2 2.2.1 (none of the Neuron patches).

    python scripts/k24v3_stats.py run --target T1037 --out ~/.xtmp/sp-k24r/stats --threads 10
    python scripts/k24v3_stats.py report ~/.xtmp/sp-k24r/stats --targets T1037 T1061

run: `boltz predict` with the tutorial harness's CPU-oracle hook (harness.entry.install(fp32_cpu=True): Lightning
precision 32-true) and its input writer (harness.run.write_inputs: the target's ColabFold a3m, default MSA depth),
recycling_steps=3 (4 trunk passes), stopped after the trunk (the distogram head raises; no diffusion). --passes N
stops after N pairformer passes instead (pass 0 does not depend on the recycling count).

Every TriangleAttention call (pairformer trunk, MSA-module pair stack, template pairformer) is measured inside stock's
own primitives._attention, which is replaced by a copy that adds the two biases in stock's order and only reads the
score matrix (a = (q / sqrt(D)) k^T + mask_bias + tri_bias, fp32), so the forward pass is bit-identical to stock.
Per call and head, over real rows i and real queries q (keys k: real keys only; bias = tri = linear(LN(z))):
    B[i,h,q]    = scale |q| max_k |k|                          Cauchy-Schwarz term of K-62 shift_bound (margin 0)
    qk[i,h,q]   = scale max_k q.k                              attained
    brange[h,q] = max_k bias - min_k bias
    gap[i,h,q]  = (max_k bias + B) - max_k (scale q.k + bias)  >= 0: how far below 0 the largest exp argument sits
                  with the full shift (K-62 shift_gap per row; the whole row underflows if gap > ~87)
    exc[i,h,q]  = max_k (scale q.k + bias) - max_k bias        shift = max_k bias only (no bound term): exc > 0 is
                  the overflow side (largest exp argument = exc), -exc the underflow side
Output (not in the repo): <out>/<target>.jsonl, one line per call (per-head max / p99.9 / mean / fractions), and
<out>/<target>_hist.npz, histograms pooled per (module group, node) for the tables' pooled 99.9th percentiles.
--check-k62 N cross-checks gap against K-62's shift_gap (read from k62_tri_attn_kernel.py, no nki import) on the
first N calls. --dump NAME@PASS[,...] saves those calls' inputs (x, mask) and weights to <out>/../acts/<target>/
for scripts/k24v3_acc.py; --stop-after-dump ends the run once they are saved.
"""
import argparse
import json
import math
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.dont_write_bytecode = True          # never write __pycache__ into the tutorial checkout

TUTORIAL = os.path.expanduser("~/src/aws-trainium-tutorial-for-research/benchmarks/structure-prediction")
QUANT = ("B", "qk", "gap", "exc")       # per (row, head, query)
HIST_LO, HIST_HI, HIST_BIN = -400.0, 400.0, 0.02


class TrunkDone(Exception):
    pass


def _group(name):
    """(group, layer, node) from a module path."""
    parts = name.split(".")
    grp = {"pairformer_module": "pairformer", "msa_module": "msa", "template_module": "template"}.get(parts[0],
                                                                                                    parts[0])
    layer = next((int(p) for p in parts if p.isdigit()), -1)
    node = "start" if parts[-1].endswith("start") else ("end" if parts[-1].endswith("end") else parts[-1])
    return grp, layer, node


def _q(x, p):
    x = x.flatten()
    if x.numel() == 0:
        return float("nan")
    if x.numel() > 16_000_000:
        x = x[:: (x.numel() // 16_000_000) + 1]
    import torch
    return float(torch.quantile(x.double(), p))


class Stats:
    def __init__(self, out, target, check_k62=0, dump=(), dump_dir=None, stop_after_dump=False):
        import numpy as np
        self.dump = set(dump)
        self.dump_dir = dump_dir
        self.stop_after_dump = stop_after_dump
        self.np = np
        self.out = out
        self.target = target
        self.ctx = None
        self.count = {}
        self.f = open(os.path.join(out, f"{target}.jsonl"), "w")
        self.nb = int(round((HIST_HI - HIST_LO) / HIST_BIN))
        self.hist = {}
        self.check_k62 = check_k62
        self.ncalls = 0
        self.t0 = time.time()
        self.k62 = None
        if check_k62:
            from boltz_neuron.k24v3_ref import k62_torch_helpers
            self.k62 = k62_torch_helpers()

    def begin(self, name, mod, args=(), kwargs=None):
        n = self.count.get(name, 0)
        self.count[name] = n + 1
        if f"{name}@{n}" in self.dump:
            import torch
            from boltz_neuron.k24v3_ref import weights_of
            mask = (kwargs or {}).get("mask", args[1] if len(args) > 1 else None)
            os.makedirs(self.dump_dir, exist_ok=True)
            torch.save({"x": args[0].detach().float().clone(), "mask": mask.detach().float().clone(),
                        "W": {k: v.float().clone() for k, v in weights_of(mod).items()}, "starting": bool(mod.starting),
                        "name": name, "pass": n, "target": self.target},
                       os.path.join(self.dump_dir, f"{name}@{n}.pt"))
            self.dump.discard(f"{name}@{n}")
            print(f"[k24v3-stats] dumped {name}@{n}", flush=True)
        self.ctx = {"name": name, "pass": n, "starting": bool(mod.starting), "parts": {k: [] for k in QUANT},
                    "bias": None, "kok": None, "t": time.time(), "k62": []}

    def chunk(self, query, key, mask_bias, tri_bias, qkmax, rowmax):
        import torch
        c = self.ctx
        H, Q, D = query.shape[-3:]
        K = key.shape[-2]
        q = query.reshape(-1, H, Q, D)
        k = key.reshape(-1, H, K, D)
        R = q.shape[0]
        mb = mask_bias.expand(query.shape[:-3] + mask_bias.shape[-3:]).reshape(R, K)
        kok = mb > -1.0                                                   # [R, K] real keys per row
        real = kok.any(-1)
        if not bool(real.any()):
            return
        kref = kok[real][0]
        assert bool((kok[real] == kref).all()), "pair mask is not an outer product"
        lead = tri_bias.shape[:-3]
        shared = all(s == 1 or st == 0 for s, st in zip(lead, tri_bias.stride()[:len(lead)]))
        assert shared, "triangle bias differs between rows (batch > 1?)"
        if c["bias"] is None:
            tri = tri_bias[(0,) * len(lead)].float()                       # [H, Q, K]
            mx = tri.masked_fill(~kref, -math.inf).amax(-1)
            mn = tri.masked_fill(~kref, math.inf).amin(-1)
            c["bias"] = (mx, mn)
            c["kok"] = kref
            c["tri"] = tri
        else:
            assert bool((c["kok"] == kref).all())
        mx, mn = c["bias"]
        qok = kref                                                        # query q is token q
        qn = q.float().norm(dim=-1)                                       # scale |q| (stock pre-scales q)
        kmax = k.float().norm(dim=-1).masked_fill(~kok[:, None, :], 0).amax(-1)
        B = qn * kmax[..., None]                                          # [R, H, Q]
        qk = qkmax.reshape(R, H, Q)
        rm = rowmax.reshape(R, H, Q)
        gap = mx[None] + B - rm
        exc = rm - mx[None]
        for nm, t in (("B", B), ("qk", qk), ("gap", gap), ("exc", exc)):
            c["parts"][nm].append(t[real][:, :, qok].transpose(0, 1).reshape(H, -1).contiguous())
        if self.k62 is not None and self.ncalls < self.check_k62 and len(c["k62"]) < 2:
            # K-62's own diagnostic on the first 4 real rows of this chunk: max_rows scale * (ub - row max)
            rr = real.nonzero().flatten()[:4]
            scale = 1.0 / math.sqrt(D)
            qT = (q[rr] / scale).transpose(0, 1).reshape(-1, Q, D).transpose(1, 2).contiguous()   # head-major
            kT = k[rr].transpose(0, 1).reshape(-1, K, D).transpose(1, 2).contiguous()
            bs = ((c["tri"] + (-1e9) * (~kref).float()) / scale).contiguous()
            ref = self.k62["shift_gap"](qT, kT, bs, H, scale)
            mine = float(gap[rr][:, :, qok].max())
            c["k62"].append([ref, mine])

    def end(self):
        import torch
        c = self.ctx
        self.ctx = None
        if c is None or not c["parts"]["B"]:
            return
        grp, layer, node = _group(c["name"])
        v = {k: torch.cat(c["parts"][k], 1) for k in QUANT}             # [H, rows * queries]
        mx, mn = c["bias"]
        brange = (mx - mn)[:, c["kok"]]                                   # [H, real queries]
        rec = {"name": c["name"], "group": grp, "layer": layer, "node": node, "pass": c["pass"],
               "J": int(c["kok"].numel()), "J_real": int(c["kok"].sum()), "heads": []}
        for h in range(v["B"].shape[0]):
            d = {}
            for k in QUANT:
                x = v[k][h]
                d[k] = {"max": float(x.max()), "p999": _q(x, 0.999), "mean": float(x.mean()), "min": float(x.min()),
                        "p001": _q(x, 0.001)}
            e = v["exc"][h]
            d["exc"]["frac_pos"] = float((e > 0).double().mean())
            d["exc"]["frac_gt40"] = float((e > 40).double().mean())
            d["frac_B_gt40"] = float((v["B"][h] > 40).double().mean())
            br = brange[h]
            d["brange"] = {"max": float(br.max()), "p999": _q(br, 0.999), "mean": float(br.mean())}
            d["bias_max"] = float(mx[h][c["kok"]].max())
            d["bias_min"] = float(mn[h][c["kok"]].min())
            rec["heads"].append(d)
        if c["k62"]:
            rec["k62_check"] = c["k62"]
        rec["sec"] = round(time.time() - c["t"], 2)
        self.f.write(json.dumps(rec) + "\n")
        self.f.flush()
        for k, x in list(v.items()) + [("brange", brange)]:
            key = f"{grp}|{node}|{k}"
            hcount = self.np.histogram(x.flatten().clamp(HIST_LO, HIST_HI - 1e-3).numpy(), bins=self.nb,
                                       range=(HIST_LO, HIST_HI))[0]
            self.hist[key] = self.hist.get(key, 0) + hcount
        self.ncalls += 1
        if self.ncalls % 8 == 0 or self.ncalls < 3:
            hb = max(d["B"]["max"] for d in rec["heads"])
            hg = max(d["gap"]["max"] for d in rec["heads"])
            he = max(d["exc"]["max"] for d in rec["heads"])
            print(f"[k24v3-stats] {self.target} call {self.ncalls} {c['name']} pass {c['pass']}: B {hb:.1f} "
                  f"gap {hg:.1f} exc {he:.1f} ({rec['sec']} s; {time.time() - self.t0:.0f} s total)", flush=True)
        if self.stop_after_dump and not self.dump:
            raise TrunkDone()

    def save(self):
        self.np.savez_compressed(os.path.join(self.out, f"{self.target}_hist.npz"), lo=HIST_LO, hi=HIST_HI,
                                 bin=HIST_BIN, **{k: v for k, v in self.hist.items()})
        self.f.close()


def install_hooks(stats, passes):
    """Patch stock primitives._attention (same op order) and attach the TriangleAttention / stop hooks."""
    import torch
    import pytorch_lightning as pl
    from boltz.model.layers.triangular_attention import primitives as P
    from boltz.model.layers.triangular_attention.attention import TriangleAttention

    stock = P._attention

    def _attention(query, key, value, biases):
        if stats.ctx is None or len(biases) != 2:
            return stock(query, key, value, biases)
        a = torch.matmul(query, P.permute_final_dims(key, (1, 0)))
        mask_bias, tri_bias = biases
        a += mask_bias                     # stock: for b in [mask_bias, tri_bias]: a += b
        qkmax = a.amax(-1)
        a += tri_bias
        rowmax = a.amax(-1)
        stats.chunk(query, key, mask_bias, tri_bias, qkmax, rowmax)
        a = P.softmax_no_cast(a, -1)
        return torch.matmul(a, value)

    P._attention = _attention
    state = {"passes": 0}

    class _Hooks(pl.Callback):
        def on_predict_start(self, trainer, pl_module):
            n = 0
            for name, mod in pl_module.named_modules():
                if isinstance(mod, TriangleAttention):
                    mod.register_forward_pre_hook(lambda m, a, kw, name=name: stats.begin(name, m, a, kw),
                                                  with_kwargs=True)
                    mod.register_forward_hook(lambda m, a, o: stats.end())
                    n += 1
            print(f"[k24v3-stats] hooked {n} TriangleAttention modules", flush=True)

            def _pf_done(m, a, o):
                state["passes"] += 1
                print(f"[k24v3-stats] trunk pass {state['passes']} done", flush=True)
                if passes and state["passes"] >= passes:
                    raise TrunkDone()
            pl_module.pairformer_module.register_forward_hook(_pf_done)

            def _stop(m, a, o):
                raise TrunkDone()
            pl_module.distogram_module.register_forward_hook(_stop)

    orig = pl.Trainer.__init__

    def _init(self, *a, **kw):
        kw["callbacks"] = [_Hooks(), *list(kw.get("callbacks") or [])]
        orig(self, *a, **kw)

    pl.Trainer.__init__ = _init
    return state


def cmd_run(ns):
    import torch
    torch.set_num_threads(ns.threads)
    sys.path.insert(0, ns.tutorial)
    from harness import entry as E
    from harness import run as R
    out = os.path.expanduser(ns.out)
    os.makedirs(out, exist_ok=True)
    work = os.path.join(out, "work", ns.target)
    os.makedirs(work, exist_ok=True)
    targets = json.load(open(os.path.join(ns.tutorial, "targets", "targets.json")))
    targets = dict(targets, targets=[t for t in targets["targets"] if t["id"] == ns.target])
    assert targets["targets"], ns.target
    from pathlib import Path
    (yml,) = R.write_inputs(targets, Path(os.path.expanduser(ns.msa_dir)), Path(work) / "inputs")
    dump = [d for d in ns.dump.split(",") if d] if ns.dump else []
    stats = Stats(out, ns.target, ns.check_k62, dump, os.path.join(os.path.dirname(out.rstrip("/")), "acts", ns.target),
                  ns.stop_after_dump)
    E.install(E.TimingRecorder(Path(work) / "timing.json"), fp32_cpu=True)
    state = install_hooks(stats, ns.passes)
    from boltz.main import cli
    argv = ["boltz", "predict", str(yml), "--out_dir", str(Path(work) / "out"), "--cache",
            os.path.expanduser(ns.cache), "--recycling_steps", str(ns.recycling_steps), "--sampling_steps", "200",
            "--diffusion_samples", "1", "--num_workers", "0", "--seed", "0", "--override", "--no_kernels",
            "--accelerator", "cpu"]
    sys.argv = argv
    t0 = time.time()
    stopped = False
    try:
        cli(standalone_mode=False)
    except TrunkDone:
        stopped = True
    stats.save()
    meta = {"target": ns.target, "passes_done": state["passes"], "stopped_after_trunk": stopped,
            "recycling_steps": ns.recycling_steps, "passes_limit": ns.passes, "calls": stats.ncalls,
            "threads": ns.threads, "torch": torch.__version__, "sec": round(time.time() - t0, 1), "argv": argv}
    json.dump(meta, open(os.path.join(out, f"{ns.target}_meta.json"), "w"), indent=1)
    print(f"[k24v3-stats] done: {meta}", flush=True)
    if not stopped:
        raise SystemExit("boltz returned without reaching the distogram hook")


# ---------------------------------------------------------------- report


def _hist_quantile(h, p, lo, binw):
    import numpy as np
    c = np.cumsum(h)
    if c[-1] == 0:
        return float("nan")
    i = int(np.searchsorted(c, p * c[-1]))
    return lo + (i + 1) * binw


def cmd_report(ns):
    import numpy as np
    out = os.path.expanduser(ns.dir)
    for t in ns.targets:
        recs = [json.loads(x) for x in open(os.path.join(out, f"{t}.jsonl"))]
        meta = json.load(open(os.path.join(out, f"{t}_meta.json")))
        hz = np.load(os.path.join(out, f"{t}_hist.npz"))
        lo, binw = float(hz["lo"]), float(hz["bin"])
        print(f"\n### {t} (J={recs[0]['J']}, {meta['passes_done']} trunk passes, {len(recs)} calls)\n")
        groups = sorted({(r["group"], r["node"]) for r in recs}, key=lambda g: (["pairformer", "msa", "template"]
                                                                                .index(g[0]), g[1] != "start"))
        rows = []
        for sel in [("trunk+msa", lambda r: r["group"] in ("pairformer", "msa"))] + \
                [(f"{g}/{n}", (lambda r, g=g, n=n: r["group"] == g and r["node"] == n)) for g, n in groups]:
            lab, f = sel
            rs = [r for r in recs if f(r)]
            if not rs:
                continue

            def mx(path):
                return max(_get(h, path) for r in rs for h in r["heads"])

            def mn(path):
                return min(_get(h, path) for r in rs for h in r["heads"])

            keys = ([(g, n) for g, n in groups if g in ("pairformer", "msa")] if lab == "trunk+msa"
                    else [tuple(lab.split("/"))])

            def pooled(q, p):
                h = sum(hz[f"{g}|{n}|{q}"] for g, n in keys)
                return _hist_quantile(h, p, lo, binw)

            def worst(path):
                r = max(rs, key=lambda r: max(_get(h, path) for h in r["heads"]))
                return f"{r['group'][0]}{r['layer']}{r['node'][0]}/p{r['pass']}"

            rows.append([lab, len(rs),
                         f"{mx('B.max'):.1f} ({worst('B.max')})", f"{pooled('B', 0.999):.1f}",
                         f"{mx('qk.max'):.1f}",
                         f"{mx('brange.max'):.1f}", f"{pooled('brange', 0.999):.1f}",
                         f"{mx('gap.max'):.1f} ({worst('gap.max')})", f"{pooled('gap', 0.999):.1f}",
                         f"{mx('exc.max'):.1f} ({worst('exc.max')})", f"{pooled('exc', 0.999):.1f}",
                         f"{np.mean([h['exc']['frac_pos'] for r in rs for h in r['heads']]):.3f}",
                         f"{-mn('exc.min'):.1f}", f"{mn('gap.min'):.2g}"])
        hdr = ["calls", "n", "B max (where)", "B p99.9", "qk max", "brange max", "brange p99.9", "gap max (where)",
               "gap p99.9", "exc max (where)", "exc p99.9", "frac exc>0", "-exc max (no-bound underflow)",
               "gap min"]
        print("| " + " | ".join(hdr) + " |")
        print("|" + "---|" * len(hdr))
        for r in rows:
            print("| " + " | ".join(str(x) for x in r) + " |")
        chk = [c for r in recs for c in r.get("k62_check", [])]
        if chk:
            d = max(abs(a - b) for a, b in chk)
            print(f"\nK-62 shift_gap cross-check: {len(chk)} chunks, max |shift_gap - gap| = {d:.2e}")


def _get(d, path):
    for p in path.split("."):
        d = d[p]
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--target", required=True)
    r.add_argument("--out", default="~/.xtmp/sp-k24r/stats")
    r.add_argument("--tutorial", default=TUTORIAL)
    r.add_argument("--msa-dir", default="~/.xtmp/sp-prep/g7e/msas")
    r.add_argument("--cache", default="~/.xtmp/sp-prep/boltz-cache")
    r.add_argument("--threads", type=int, default=10)
    r.add_argument("--recycling-steps", type=int, default=3)
    r.add_argument("--passes", type=int, default=0, help="stop after N trunk passes (0: all)")
    r.add_argument("--check-k62", type=int, default=0)
    r.add_argument("--dump", default="", help="NAME@PASS[,...]: save these calls' inputs and weights")
    r.add_argument("--stop-after-dump", action="store_true")
    p = sub.add_parser("report")
    p.add_argument("dir")
    p.add_argument("--targets", nargs="+", required=True)
    ns = ap.parse_args()
    (cmd_run if ns.cmd == "run" else cmd_report)(ns)


if __name__ == "__main__":
    main()
