#!/usr/bin/env python3
"""K-24 v3 kernel (boltz_neuron/k24v3_kernel.py) in the NKI CPU simulator, under nki_strict.SimStrict, against its
emulator k24v3_ref.v3(shift="row", g_pre=True) and the fp64 exact() of the same bf16 inputs. Tutorial #79, step 3.
Host with the Neuron SDK (nki 0.8), no device:

    NEURON_PLATFORM_TARGET_OVERRIDE=trn2 NEURON_LOGICAL_NC_CONFIG=2 python scripts/k24v3_sim.py synthetic
    ... python scripts/k24v3_sim.py acts --acts ~/k3/acts --rows 4 --top 2
On a trn2 (the same comparisons with the kernel on a NeuronCore instead of the simulator; no strict checks):
    NEURON_LOGICAL_NC_CONFIG=2 python scripts/k24v3_sim.py acts --device neuron --acts ... --rows 4 --top 2
(--device neuron is untested on a device as of 2026-12-16; with TORCH_NEURONX_COMPILE_ONLY=1 it only compiles. Its
gate is accuracy only, GATE_EXACT_DEVICE: the engines' exp and bf16 rounding are not the simulator's.)

Per call (one node, a subset of pair rows i incl. padded rows): rel_l2 of the kernel against the emulator (gate 1e-3)
and against exact(), the emulator's own rel_l2 against exact() (the kernel's must be no worse), the fraction of
output elements that differ from the emulator, the strict findings (errors and W1 warnings) and instruction counts.
pv="vstat" rounds O and l to bf16 before 1 / l, so its emulator is v3(o_bf16=True); emu_pt_rel_exact is then the
default emulator's rel_l2 against exact(), and the kernel's may be at most GATE_O_BF16 times it.
"""
import argparse
import glob
import json
import math
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tests"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # k24v3_acc; the campaign runs `python -P` (no script dir)

import torch  # noqa: E402

from boltz_neuron import k24v3_ref as R  # noqa: E402
from boltz_neuron import k24v3_kernel as K  # noqa: E402

H, D = 4, 32
GATE_EMU = 1e-3
GATE_EXACT = 1.05          # kernel-vs-exact may exceed the emulator's by at most 5 % (summation-order noise)
# On a NeuronCore the engines' exp / reciprocal and bf16 rounding are not the simulator's, so the device gate is
# accuracy only: finite, and rel_l2 vs fp64 exact() at most 2x the emulator's own (v3's emulator is ~0.0018 at 960 on
# real inputs, cte's ~0.0045, so a pass is at least as accurate as the current kernel). rel_emu is still reported.
GATE_EXACT_DEVICE = 2.0
GATE_O_BF16 = 2.0          # pv="vstat" (O, l rounded to bf16): rel_l2 vs exact() <= 2x the default emulator's
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")


def kernel_args(q, k, v, g_pre, tri, tok, rr, starting):
    """The kernel's HBM inputs from the node-frame module inputs (natural layout; the ending node gets the layouts of
    the untransposed pair representation)."""
    qkvg = K.fuse(q, k, v, g_pre, H).to(torch.bfloat16)
    tri = tri.to(torch.bfloat16)
    if not starting:
        qkvg, tri = qkvg.transpose(0, 1).contiguous(), tri.transpose(0, 1).contiguous()
    return (qkvg.contiguous(), tri.contiguous(), tok.float().view(1, -1).contiguous(),
            rr.float().view(1, -1).contiguous())


def simulate(args, starting, strict=True, **kkw):
    import nki
    from boltz_neuron.nki_strict import SimStrict
    st = SimStrict(K.__file__) if strict else None
    t = time.time()
    if st is not None:
        with st:
            o = nki.simulate(K.k24v3_attention)(*args, scale=1.0 / math.sqrt(D), transposed=not starting, **kkw)
    else:
        o = nki.simulate(K.k24v3_attention)(*args, scale=1.0 / math.sqrt(D), transposed=not starting, **kkw)
    dt = time.time() - t
    o = torch.as_tensor(o)
    if not starting:
        o = o.transpose(0, 1)
    return o.contiguous(), dt, st


_DEV = {}


def on_device(args, starting, **kkw):
    """The kernel on a NeuronCore: torch_neuronx.wrap_nki inside a one-call torch.compile graph, as k24_tri_attn
    calls it (one graph per node, kwargs and shapes)."""
    import torch_neuronx
    key = (starting, json.dumps(kkw, sort_keys=True), tuple(tuple(a.shape) for a in args))
    fn = _DEV.get(key)
    if fn is None:
        kern = torch_neuronx.wrap_nki(K.k24v3_attention)[int(os.environ["NEURON_LOGICAL_NC_CONFIG"])]

        def call(qkvg, tri, tok, rows):
            return kern(qkvg, tri, tok, rows, scale=1.0 / math.sqrt(D), transposed=not starting, **kkw)

        fn = _DEV[key] = torch.compile(call, backend="neuron", fullgraph=True, dynamic=False)
    dev = torch.device("neuron")
    t = time.time()
    o = fn(*(a.to(dev) for a in args)).cpu()
    dt = time.time() - t
    if not starting:
        o = o.transpose(0, 1)
    return o.contiguous(), dt, None


def compare(o, q, k, v, g_pre, tri, tok, rr, offset=0.0, device="sim", o_bf16=False):
    emu = R.v3(q, k, v, g_pre, tri, tok, rr, H, shift="row", g_pre=True, offset=offset, o_bf16=o_bf16)
    ex = R.exact(q, k, v, g_pre, tri, tok, rr, H, g_pre=True)
    fin = bool(torch.isfinite(o.float()).all())
    r = {"finite": fin, "rel_emu": R.rel_l2(o, emu) if fin else float("nan"),
         "rel_exact": R.rel_l2(o, ex) if fin else float("nan"), "emu_rel_exact": R.rel_l2(emu, ex),
         "max_abs_emu": float((o.double() - emu.double()).abs().max()) if fin else float("nan"),
         "frac_diff_emu": float((o != emu).double().mean())}
    if device == "sim":
        r["ok"] = bool(fin and r["rel_emu"] <= GATE_EMU and r["rel_exact"] <= GATE_EXACT * r["emu_rel_exact"] + 1e-7)
    else:
        r["ok"] = bool(fin and r["rel_exact"] <= GATE_EXACT_DEVICE * r["emu_rel_exact"] + 1e-7)
    if o_bf16:
        r["o_bf16"] = True
        r["emu_pt_rel_exact"] = R.rel_l2(R.v3(q, k, v, g_pre, tri, tok, rr, H, shift="row", g_pre=True, offset=offset),
                                         ex)
        r["ok"] = r["ok"] and bool(r["rel_exact"] <= GATE_O_BF16 * r["emu_pt_rel_exact"] + 1e-7)
    return r


def run(x, mask, W, starting, rows, strict=True, device="sim", **kkw):
    q, k, v, g_pre, tri, tok, rr = R.module_inputs(x, mask, W, starting, rows=rows, g_pre=True)
    args = kernel_args(q, k, v, g_pre, tri, tok, rr, starting)
    if device == "sim":
        o, dt, st = simulate(args, starting, strict=strict, **kkw)
    else:
        o, dt, st = on_device(args, starting, **kkw)
    r = compare(o, q, k, v, g_pre, tri, tok, rr, offset=kkw.get("offset", 0.0), device=device,
                o_bf16=kkw.get("pv", "pt") == "vstat")
    r["sim_s" if device == "sim" else "device_s"] = round(dt, 3)
    r["I"] = int(q.shape[0])
    r["device"] = device
    if st is not None:
        err = st.errors()
        r["strict_errors"] = [f"{a} {b} l.{c}: {d} x{n}" for (a, b, c, d), n in sorted(err.items())]
        r["strict_warn"] = [f"{a} {b} l.{c}: {d} x{n}" for (a, b, c, d), n in sorted(st.findings.items())
                            if (a, b, c, d) not in err]
        r["ops"] = dict(sorted(st.ops.items()))
        r["ok"] = r["ok"] and not err
    return r


def synthetic(ns):
    from test_k24v3_ref import pair, weights
    from k24v3_acc import rows_for
    out = []
    sizes = {32: 28, 64: 60, 416: 404, 960: 949}
    for J in ns.j:
        n_real = sizes.get(J, J - J // 16)
        x, mask = pair(J, n_real)
        W = weights(x.shape[-1], 0)
        rows = None if J <= 64 else rows_for(J, n_real, ns.rows)
        for node in ns.nodes:
            for kv in ns.variants:
                kkw = json.loads(kv) if kv else {}
                r = run(x, mask, W, node == "start", rows, strict=not ns.no_strict, device=ns.device, **kkw)
                r.update(set="synthetic", J=J, node=node, kw=kkw)
                out.append(r)
                print(json.dumps(r), flush=True)
    return out


def acts(ns):
    from k24v3_acc import extreme_rows, pad_to, rows_for
    out = []
    for f in sorted(glob.glob(os.path.join(os.path.expanduser(ns.acts), "*", "*.pt"))):
        if ns.match and not any(m in f for m in ns.match):
            continue
        d = torch.load(f, map_location="cpu", weights_only=False)
        n = d["x"].shape[1]
        J = 32 * math.ceil(n / 32)
        x, mask = pad_to(d["x"], d["mask"], J)
        top = extreme_rows(x, mask, d["W"], d["starting"], n=ns.top)[0] if ns.top else []
        rows = torch.tensor(sorted(set(rows_for(J, n, ns.rows).tolist()) | set(top)))
        for kv in ns.variants:
            kkw = json.loads(kv) if kv else {}
            r = run(x, mask, d["W"], d["starting"], rows, strict=not ns.no_strict, device=ns.device, **kkw)
            r.update(set=f"{d['target']} {d['name'].replace('_module', '').replace('.pairformer_layer', '')}",
                     J=J, n=n, node="start" if d["starting"] else "end", rows=rows.tolist(), kw=kkw)
            out.append(r)
            print(json.dumps(r), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("synthetic", "acts"):
        p = sub.add_parser(name)
        p.add_argument("--rows", type=int, default=6, help="rows i per call above J = 64 (incl. padded rows)")
        p.add_argument("--variants", nargs="*", default=[""], help='kernel kwargs as JSON, e.g. \'{"unit": "chunk"}\'')
        p.add_argument("--no-strict", action="store_true")
        p.add_argument("--json", default="")
        p.add_argument("--threads", type=int, default=8)
        p.add_argument("--device", choices=("sim", "neuron"), default="sim",
                       help="sim = nki.simulate under SimStrict; neuron = the kernel on a NeuronCore (trn2)")
        if name == "synthetic":
            p.add_argument("--j", type=int, nargs="+", default=[32, 64, 416, 960])
            p.add_argument("--nodes", nargs="+", default=["start", "end"])
        else:
            p.add_argument("--acts", default="~/.xtmp/sp-k24r/acts")
            p.add_argument("--match", nargs="*", default=[])
            p.add_argument("--top", type=int, default=2, help="add the call's top rows by bound and excess")
    ns = ap.parse_args()
    torch.set_num_threads(ns.threads)
    torch.set_grad_enabled(False)
    out = synthetic(ns) if ns.cmd == "synthetic" else acts(ns)
    ok = all(r["ok"] for r in out)
    print(json.dumps({"all_ok": ok, "n": len(out)}))
    if ns.json:
        with open(ns.json, "w") as fh:
            json.dump(out, fh, indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
