#!/usr/bin/env python3
"""K-24 v2 on the NKI CPU simulator (no device): v2 kernel vs the current attention_cte fork vs an fp64 reference,
and the stabiliser bound's looseness on Boltz-2 weights. Tutorial #79.

    NEURON_LOGICAL_NC_CONFIG=2 python scripts/k24v2_sim.py sim --j 128 256 384 --rows 2
    python scripts/k24v2_sim.py loose --ckpt ~/.boltz/boltz2_conf.ckpt --n 416 960 --layers 0 31 63

sim cases (all with D = 32, H = 4 heads, head-major batch, a padded tail of masked keys):
  normal   q, k, v ~ N(0, 1), bias ~ N(0, 2)
  stress   large logits: q, k ~ N(0, 3) (|scale q.k| up to ~60), bias ~ N(0, 10), one +40 spike per row
  allmask  every key masked (a padded row): v2 returns 0 (documented); attention_cte returns the uniform average
"""
import argparse
import json
import math
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch  # noqa: E402

from boltz_neuron import k24v2 as V  # noqa: E402

H, D = 4, 32


def make_case(case, J, rows, seed, pad=None):
    g = torch.Generator().manual_seed(seed)
    pad = max(1, J // 10) if pad is None else pad
    sd_qk, sd_b = (3.0, 10.0) if case == "stress" else (1.0, 2.0)
    q = (sd_qk * torch.randn(H, rows, J, D, generator=g)).to(torch.bfloat16)
    k = (sd_qk * torch.randn(H, rows, J, D, generator=g)).to(torch.bfloat16)
    v = torch.randn(H, rows, J, D, generator=g).to(torch.bfloat16)
    tri = sd_b * torch.randn(H, J, J, generator=g)
    if case == "stress":
        idx = torch.randint(0, J - pad, (H, J), generator=g)
        tri.scatter_add_(-1, idx[..., None], torch.full((H, J, 1), 40.0))
    key_ok = torch.ones(J, dtype=torch.bool)
    if case == "allmask":
        key_ok[:] = False
    else:
        key_ok[J - pad:] = False
    bias = tri.to(torch.bfloat16).float() + (1e9 * (key_ok.float() - 1.0))[None, None, :]   # tri is bf16 in Boltz
    return q, k, v, bias, key_ok


def errs(o, ref, rows_ok=None):
    o, ref = o.to(torch.float64), ref.to(torch.float64)
    d = (o - ref)
    return {"max_abs": d.abs().max().item(), "rel_l2": (d.norm() / ref.norm().clamp(min=1e-30)).item(),
            "finite": bool(torch.isfinite(o).all().item())}


def run_v2(q, k, v, bias, key_ok, scale, **kw):
    import nki
    from boltz_neuron.k24v2_kernel import k24v2_attention
    ex = bool(kw.get("bias_exact", False))
    qT, kT, vb, negm, biasT = V.kernel_inputs(q, k, v, bias, key_ok, scale, exact=ex)
    t = time.time()
    o = nki.simulate(k24v2_attention)(qT, kT, vb, negm, biasT, scale=scale, **kw)
    dt = time.time() - t
    Hh, R, J, Dd = q.shape
    emu = V.emulate(qT, kT, vb, negm, biasT, scale=scale, norm="dve", bias_exact=ex)
    o = o.reshape(Hh, R, J, Dd) if kw.get("norm", "pe") == "pe" else o.reshape(Hh, R, Dd, J).transpose(-1, -2)
    return o, dt, emu.reshape(Hh, R, Dd, J).transpose(-1, -2)


def run_cte(q, k, v, bias, scale):
    import nki
    from boltz_neuron.k24nkilib.core.attention.attention_cte import attention_cte
    Hh, R, J, Dd = q.shape
    qb = q.reshape(Hh * R, J, Dd).contiguous()
    kb = k.reshape(Hh * R, J, Dd).transpose(1, 2).contiguous()
    vb = v.reshape(Hh * R, J, Dd).contiguous()
    t = time.time()
    o = nki.simulate(attention_cte)(qb, kb, vb, scale=scale, causal_mask=False, tp_q=True, tp_k=False,
                                    position_bias=(bias / scale).float().contiguous(), bias_heads=Hh,
                                    k24_dge="none", k24_pt="dma")
    return o.reshape(Hh, R, J, Dd), time.time() - t


def sim_main(a):
    scale = 1.0 / math.sqrt(D)
    rows_out = []
    for J in a.j:
        for case in a.cases:
            q, k, v, bias, key_ok = make_case(case, J, a.rows, a.seed + J)
            if case == "allmask":
                ref = torch.zeros(H, a.rows, J, D, dtype=torch.float64)       # v2's documented output
                ref_cte = v.to(torch.float64).mean(2, keepdim=True).expand_as(ref)
            else:
                ref = ref_cte = V.reference(q, k, v, bias, scale)
            o2, t2, emu = run_v2(q, k, v, bias, key_ok, scale, **json.loads(a.kw))
            row = {"J": J, "case": case, "rows": a.rows, "B": H * a.rows, "kw": json.loads(a.kw), "lnc": os.environ.get(
                "NEURON_LOGICAL_NC_CONFIG"), "v2": errs(o2, ref), "v2_sim_s": round(t2, 1),
                "v2_vs_emulation": errs(o2, emu)}
            if case != "allmask":
                row["loose"] = V.looseness(q, k, bias, key_ok, scale)
            if not a.no_cte:
                try:
                    oc, tc = run_cte(q, k, v, bias, scale)
                    row["cte"] = errs(oc, ref_cte)
                    row["cte_sim_s"] = round(tc, 1)
                except Exception as e:     # keep the v2 result
                    row["cte"] = {"error": f"{type(e).__name__}: {e}"[:300]}
            print(json.dumps(row), flush=True)
            rows_out.append(row)
    if a.out:
        with open(a.out, "a") as f:
            for r in rows_out:
                f.write(json.dumps(r) + "\n")
    bad = [r for r in rows_out if not r["v2"]["finite"] or r["v2"]["rel_l2"] > a.tol]
    return 1 if bad else 0


def loose_main(a):
    """Stabiliser looseness on Boltz-2 trunk triangle-attention weights (or random ones) with the bench's inputs."""
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("k24_bench", os.path.join(REPO, "scripts", "k24_bench.py"))
    Bm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Bm)
    torch.set_grad_enabled(False)
    sd = None
    if a.ckpt:
        ck = torch.load(os.path.expanduser(a.ckpt), map_location="cpu", weights_only=False)
        sd = ck.get("state_dict", ck)
    scale = 1.0 / math.sqrt(D)
    out = []
    for layer in a.layers:
        for node in ("start", "end"):
            mod = Bm.node_class(node)(Bm.C_Z, Bm.C_HIDDEN, Bm.HEADS, inf=Bm.INF).eval()
            if sd is not None:
                pre = f"pairformer_module.layers.{layer}.tri_att_{node}."
                w = {kk[len(pre):]: vv for kk, vv in sd.items() if kk.startswith(pre)}
                mod.load_state_dict(w, strict=True)
            else:
                Bm.randomize(mod, 11 + layer)
            for n in a.n:
                for zs in a.z_scale:
                    z, mask = Bm.make_input(n, a.seed, a.pad)
                    z = z * zs
                    x, m = z, mask
                    if node == "end":
                        x, m = x.transpose(1, 2), m.transpose(1, 2)
                    x = torch.nn.functional.layer_norm(x, (x.shape[-1],), mod.layer_norm.weight, mod.layer_norm.bias,
                                                       1e-5)[0]
                    I, J = x.shape[0], x.shape[1]
                    tri = torch.nn.functional.linear(x, mod.linear.weight).permute(2, 0, 1)
                    key_ok = m[0].amax(0) > 0
                    bias = tri.to(torch.bfloat16).float() + (1e9 * (key_ok.float() - 1.0))[None, None, :]
                    mha = mod.mha
                    proj = lambda w: torch.nn.functional.linear(x, w).view(I, J, H, D).permute(2, 0, 1, 3)  # noqa
                    q, k = proj(mha.linear_q.weight), proj(mha.linear_k.weight)
                    rr = slice(0, I, max(1, I // a.sample_rows))
                    st = V.looseness(q[:, rr].to(torch.bfloat16), k[:, rr].to(torch.bfloat16), bias, key_ok, scale)
                    qn = torch.linalg.vector_norm(q.float(), dim=-1)
                    row = {"layer": layer, "node": node, "N": n, "z_scale": zs, "weights": "ckpt" if sd else "random",
                           "q_norm_max": qn.max().item(), "bias_absmax": tri.abs().max().item(), **st}
                    print(json.dumps(row), flush=True)
                    out.append(row)
    if a.out:
        with open(a.out, "a") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
    return 0 if all(r["overflow_rows"] == 0 and r["underflow_rows"] == 0 for r in out) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sim")
    s.add_argument("--j", type=int, nargs="+", default=[128, 256, 384])
    s.add_argument("--rows", type=int, default=2)
    s.add_argument("--cases", nargs="+", default=["normal", "stress", "allmask"])
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--no-cte", action="store_true")
    s.add_argument("--kw", default="{}", help="v2 kernel kwargs (JSON), e.g. '{\"norm\": \"dve\"}'")
    s.add_argument("--tol", type=float, default=0.02)
    s.add_argument("--out")
    lo = sub.add_parser("loose")
    lo.add_argument("--ckpt", default="")
    lo.add_argument("--n", type=int, nargs="+", default=[416, 960])
    lo.add_argument("--layers", type=int, nargs="+", default=[0, 31, 63])
    lo.add_argument("--z-scale", type=float, nargs="+", default=[1.0])
    lo.add_argument("--pad", type=int, default=16)
    lo.add_argument("--seed", type=int, default=0)
    lo.add_argument("--sample-rows", type=int, default=32)
    lo.add_argument("--out")
    a = ap.parse_args(argv)
    return sim_main(a) if a.cmd == "sim" else loose_main(a)


if __name__ == "__main__":
    sys.exit(main())
