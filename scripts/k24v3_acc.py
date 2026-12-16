#!/usr/bin/env python3
"""K-24 v3 (tutorial #79, plan step 2): accuracy of the v3 emulator (boltz_neuron/k24v3_ref.py) against fp64, beside
the cte-like baseline. CPU only.

    python scripts/k24v3_acc.py --weights ~/.xtmp/sp-k24r/weights/triattn.pt --acts ~/.xtmp/sp-k24r/acts \
        --json ~/.xtmp/sp-k24r/acc.json

Input sets, each at J = 416 (404 real tokens) and 960 (949 real), as K-24 pads T1037 and T1061, for start and end
nodes:
  synthetic   tests/test_k24v3_ref.py's random weights (C = 32) and random pair input (J = 32 / 64 also)
  boltz-L<n>  Boltz-2 pairformer layer n weights on a N(0, 1) pair input, k24_bench.py's setup. The device measured
              the current kernel at 0.0132 / 0.0127 (416) and 0.0136 / 0.0131 (960) module-level rel L2 against fp32
  acts        real trunk inputs of single calls dumped by scripts/k24v3_stats.py --dump (the call's own weights),
              zero-padded to the K-24 shape with the padded tokens masked; the rows evaluated include the call's
              3 rows of largest B and of largest exc
Errors per case, over a subset of rows i (incl. the last real row and a padded row):
  core       the gated output [I, J, H*D] from the same bf16 q / k / v / g / tri against exact() on those values
  module     linear_o of it, with the bf16 LayerNorm / projections, against the whole module in fp64 from fp32 inputs
  pre-round  v3 (bound, pe) core before the output's bf16 rounding (real rows): the kernel's own arithmetic error
--weights: a state dict holding '<prefix>.tri_att_{start,end}.*' (the checkpoint itself also works, slowly).
"""
import argparse
import glob
import json
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tests"))

import torch  # noqa: E402

from boltz_neuron import k24v3_ref as R  # noqa: E402

H, D = 4, 32
VARIANTS = [("cte-like", None), ("v3 bound pe", dict(bound_on=True, bound_via="pe")),
            ("v3 bound dve", dict(bound_on=True, bound_via="dve")), ("v3 no-bound", dict(bound_on=False)),
            ("v3 no-bound matmul-l", dict(bound_on=False, denom="matmul"))]
KEYMAP = {"ln_w": "layer_norm.weight", "ln_b": "layer_norm.bias", "w_tri": "linear.weight",
          "w_q": "mha.linear_q.weight", "w_k": "mha.linear_k.weight", "w_v": "mha.linear_v.weight",
          "w_g": "mha.linear_g.weight", "w_o": "mha.linear_o.weight"}


def rows_for(J, n_real, nrows):
    r = sorted(set([int(x) for x in torch.linspace(0, n_real - 1, nrows - 2)] + [n_real - 1] +
                   ([n_real, J - 1] if n_real < J else [])))
    return torch.tensor(r)


def extreme_rows(x, mask, W, starting, n=3, chunk=32):
    """Rows i with the largest B and the largest exc (row max - max bias) over heads and queries (fp32, all rows), so
    the evaluated subset includes the call's worst rows."""
    q, k, v, g, tri, tok, rr = R.module_inputs(x, mask, W, starting, dtype=torch.float32)
    bmax = R.bound(q, k, tok, H).masked_fill(~tok.view(1, 1, -1), 0).amax((1, 2))
    bias = R.full_bias(tri, tok)
    mb = bias.masked_fill(~tok.view(1, 1, -1), -math.inf).amax(-1)                    # [H, q]
    emax = torch.full((q.shape[0],), -math.inf)
    for i0 in range(0, q.shape[0], chunk):
        qh, kh = R.split_heads(q[i0:i0 + chunk], H), R.split_heads(k[i0:i0 + chunk], H)
        s = torch.einsum("ihqd,ihkd->ihqk", qh, kh) / math.sqrt(D) + bias[None]
        e = (s.amax(-1) - mb[None]).masked_fill(~tok.view(1, 1, -1), -math.inf)
        emax[i0:i0 + chunk] = e.amax((1, 2))
    bmax, emax = bmax.masked_fill(~rr, 0), emax.masked_fill(~rr, -math.inf)
    return sorted(set(bmax.topk(n).indices.tolist()) | set(emax.topk(n).indices.tolist())), float(emax.max())


def evaluate(x, mask, W, starting, rows):
    q, k, v, g, tri, tok, rr = R.module_inputs(x, mask, W, starting, rows=rows)
    W6 = {n: t.double() for n, t in W.items()}
    q6, k6, v6, g6, tri6, tok6, rr6 = R.module_inputs(x.double(), mask.double(), W6, starting, dtype=torch.float64,
                                                      rows=rows)
    ref_mod = torch.nn.functional.linear(R.exact(q6, k6, v6, g6, tri6, tok6, rr6, H), W6["w_o"])
    ref_core = R.exact(q, k, v, g, tri, tok, rr, H)
    b = R.bound(q.float(), k.float(), tok, H)[rr][:, :, tok]
    res = {"B_max": float(b.max()) if b.numel() else 0.0}
    wo = W["w_o"].to(torch.bfloat16)
    _, d = R.v3(q, k, v, g, tri, tok, rr, H, detail=True)
    pre = R.merge_heads(d["core"]) * g.float()                          # fp32, before the output's bf16 rounding
    res["v3 pre-round"] = R.rel_l2(pre[rr], ref_core[rr]) if bool(rr.any()) else 0.0
    for name, var in VARIANTS:
        o = R.cte_like(q, k, v, g, tri, tok, rr, H) if var is None else R.v3(q, k, v, g, tri, tok, rr, H, **var)
        fin = bool(torch.isfinite(o).all())
        res[name] = {"core": R.rel_l2(o, ref_core) if fin else float("nan"),
                     "module": R.rel_l2(torch.nn.functional.linear(o, wo), ref_mod) if fin else float("nan")}
    return res


def pad_to(x, mask, J):
    n = x.shape[1]
    if n == J:
        return x, mask
    xp = torch.zeros(1, J, J, x.shape[-1])
    xp[:, :n, :n] = x
    mp = torch.zeros(1, J, J)
    mp[:, :n, :n] = mask
    return xp, mp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="~/.xtmp/sp-k24r/weights/triattn.pt")
    ap.add_argument("--layers", type=int, nargs="*", default=[0])
    ap.add_argument("--acts", default="~/.xtmp/sp-k24r/acts")
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json", default="")
    ns = ap.parse_args()
    torch.set_num_threads(ns.threads)
    torch.set_grad_enabled(False)
    from test_k24v3_ref import pair, weights
    out = []

    def run(label, J, n_real, x, mask, Wn, nrows):
        for node in ("start", "end"):
            W = Wn(node)
            if W is None:
                continue
            r = evaluate(x, mask, W, node == "start", rows_for(J, n_real, nrows) if J > 64 else None)
            r.update(set=label, J=J, node=node)
            out.append(r)
            print(json.dumps(r), flush=True)

    for J, n_real in ((32, 28), (64, 60), (416, 404), (960, 949)):
        x, mask = pair(J, n_real)
        run("synthetic", J, n_real, x, mask, lambda node: weights(x.shape[-1], 0), ns.rows)
    wp = os.path.expanduser(ns.weights)
    if os.path.exists(wp):
        sd = torch.load(wp, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
        for L in ns.layers:
            def Wn(node, L=L):
                pre = f"pairformer_module.layers.{L}.tri_att_{node}."
                return {k: sd[pre + v].float() for k, v in KEYMAP.items()}
            for J, n_real in ((416, 404), (960, 949)):
                g = torch.Generator().manual_seed(1000003 * 0 + J)
                x = torch.randn(1, J, J, 128, generator=g)
                tok = torch.zeros(J)
                tok[:n_real] = 1
                run(f"boltz-L{L}", J, n_real, x, (tok[:, None] * tok[None, :])[None], Wn, ns.rows)
    for f in sorted(glob.glob(os.path.join(os.path.expanduser(ns.acts), "*", "*.pt"))):
        d = torch.load(f, map_location="cpu", weights_only=False)
        n = d["x"].shape[1]
        J = 32 * math.ceil(n / 32)
        x, mask = pad_to(d["x"], d["mask"], J)
        node = "start" if d["starting"] else "end"
        top, emax = extreme_rows(x, mask, d["W"], d["starting"])
        rows = torch.tensor(sorted(set(rows_for(J, n, ns.rows).tolist()) | set(top)))
        r = evaluate(x, mask, d["W"], d["starting"], rows)
        r["exc_max_fp32"] = emax
        r.update(set=f"{d['target']} {d['name'].replace('_module', '').replace('.pairformer_layer', '')}@{d['pass']}",
                 J=J, node=node)
        out.append(r)
        print(json.dumps(r), flush=True)
    names = [n for n, _ in VARIANTS]
    print("\n| set | J | node | B max (rows evaluated) | " + " | ".join(f"{n} core / module" for n in names)
          + " | v3 pre-round core |")
    print("|---|---:|---|---:|" + "---|" * len(names) + "---:|")
    for r in out:
        print(f"| {r['set']} | {r['J']} | {r['node']} | {r['B_max']:.0f} | "
              + " | ".join(f"{r[n]['core']:.4f} / {r[n]['module']:.4f}" for n in names)
              + f" | {r['v3 pre-round']:.5f} |")
    if ns.json:
        json.dump(out, open(os.path.expanduser(ns.json), "w"), indent=1)


if __name__ == "__main__":
    main()
