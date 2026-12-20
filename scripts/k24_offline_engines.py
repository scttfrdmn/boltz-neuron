#!/usr/bin/env python3
"""K-24 attention kernel: offline per-engine estimate from neuronx-cc's perf_sim (no Neuron device needed).

Compiles the vendored attention_cte exactly as k24_tri_attn._core calls it (tp_q=True, bias_heads=H, one LNC=2 call
of batch = H x I_CHUNK rows) to a NEFF with walrus' performance simulator enabled, then summarises the simulated
per-engine timeline. Runs on any x86 host with the Neuron SDK (compile-only trn2 target env, see below).

    # compile + analyse (writes <out>/kernel.neff, perf_sim JSON, instruction/DMA stats, summary.json)
    python scripts/k24_offline_engines.py compile --j 960 --out /tmp/k24off/j960
    BOLTZ_NEURON_K24_BIAS_MODE=evict python scripts/k24_offline_engines.py compile --j 960 --out /tmp/k24off/j960e
    # analyse an existing artifacts dir again; one table row per dir
    python scripts/k24_offline_engines.py analyze /tmp/k24off/j960
    python scripts/k24_offline_engines.py table /tmp/k24off/*/
    # K-24 v2 kernel (boltz_neuron/k24v2_kernel.py), same call shape (batch = H x rows, LNC=2)
    python scripts/k24_offline_engines.py compile --impl v2 --j 960 --out /tmp/k24off/j960_v2
    # SP-TRANSITION pair transition kernel over N*N pairs (one LNC=2 call; --t-kw: kernel kwargs as JSON)
    python scripts/k24_offline_engines.py compile --impl transition --j 416 --out /tmp/k24off/tr416
    # on trn2: run the same NEFF with the profiler, then put the device engine fields next to the model
    neuron-explorer capture -n /tmp/k24off/j960/kernel.neff -s /tmp/k24off/j960/dev.ntff --num-exec 3
    neuron-explorer view -n /tmp/k24off/j960/kernel.neff -s /tmp/k24off/j960/dev.ntff \
        --output-format summary-json > /tmp/k24off/j960/dev_summary.json
    python scripts/k24_offline_engines.py compare /tmp/k24off/j960 /tmp/k24off/j960/dev_summary.json

Env for compile-only on a host without a device: NEURON_PLATFORM_TARGET_OVERRIDE=trn2
NEURON_RT_FAKE_INSTANCE_TYPE=trn2.48xlarge NEURON_LOGICAL_NC_CONFIG=2 TORCH_DEVICE_BACKEND_AUTOLOAD=0, and the
boltz-neuron checkout on PYTHONPATH. Kernel-import knobs (BOLTZ_NEURON_K24_BIAS_MODE / ROWMAX / QK_ROWTILE) are read
from the environment as in the trunk; --dge / --pt are the trace-time kwargs (defaults = k24_tri_attn defaults).
ROWMAX=scalar does not compile for trn2 with nki 0.8.0 (nisa.activate2 needs NC gen4).

What the numbers are: walrus --enable-perf-sim replays the final (post-scheduler) instruction order through the
compiler's own latency model and writes perf_sim.<nc>_sg00.*.json (one event per instruction per engine, with
start/duration in ns; DMA events carry their packet schedule on the DMA rings). It is a model, not a measurement:
it does not see runtime effects (instruction fetch, descriptor processing beyond its model, HBM contention from the
other core, semaphore wake-up latency). Durations of one engine overlap when it pipelines, so "occ" (time with at
least one instruction in flight) is the busy measure, not the sum. For DMA the busy measure is "ring": time with at
least one packet on the rings; the per-DMA durations are mostly fixed latency and overlap heavily.
Calibration (2026-12-09, SDK 2.34): against the K-25 on-core per-call times (N = 384 / 1,024 / 1,408) the model is
1.5-2.1x optimistic, and it overstates every compute-side knob delta (BIAS_MODE=evict, TPOUT, PT=pe) relative to the
measurements. Use it for counts, per-engine work and relative placement, not for absolute time or the binding engine.
nc00/sg00/instruction_stats.txt and dma_stats.txt (static opcode counts and DMA descriptor counts per queue) come from
the final NEFF and are exact; the kernel is fully unrolled, so static = executed counts.
"""
import argparse
import collections
import glob
import json
import math
import os
import re
import sys

ENGINES = ("Tensor0", "Vector0", "Scalar0", "GPSIMD0", "SyncDMA0")
LABEL = {"Tensor0": "PE", "Vector0": "DVE", "Scalar0": "ACT", "GPSIMD0": "Pool", "SyncDMA0": "DMA"}


def compile_kernel(a):
    import dataclasses

    import ml_dtypes
    import numpy as np
    from nki._standalone.execute import _resolve_framework_and_get_kernel_frontend
    from nki.compiler.ncc_driver import compile_bir_to_neff
    from nki.framework.compiled import compile_kernel_to_nir

    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    B, J, D, H = a.heads * a.rows, a.j, a.d, a.heads
    bf = ml_dtypes.bfloat16
    if a.impl == "v3":
        # K-24 v3 (boltz_neuron/k24v3_kernel.py): qkvg [I, J, 4 H D] (end node: [J, I, 4 H D]) bf16, tri [J, J, H]
        # bf16, tok [1, J] / rows [1, I] fp32; one call = --rows pair rows of one node
        from boltz_neuron.k24v3_kernel import k24v3_attention
        I, F, tr = a.rows, 4 * H * D, a.node == "end"
        args = (np.zeros((J, I, F) if tr else (I, J, F), bf), np.zeros((J, J, H), bf), np.ones((1, J), np.float32),
                np.ones((1, I), np.float32))
        kw = dict(scale=1.0 / math.sqrt(D), transposed=tr, dge=a.dge, **json.loads(a.v3_kw))
        fn = k24v3_attention
    elif a.impl == "k62v3":
        # K-62 v3 core (k62_tri_attn_kernel.tri_attn_shift): qT, kT [B, D, J], v [B, J, D] bf16, bias [H, J, J] and
        # shift [B, J] fp32
        from boltz_neuron.k62_tri_attn_kernel import tri_attn_shift
        args = (np.zeros((B, D, J), bf), np.zeros((B, D, J), bf), np.zeros((B, J, D), bf),
                np.zeros((H, J, J), np.float32), np.zeros((B, J), np.float32))
        kw = dict(scale=1.0 / math.sqrt(D), dge=a.dge)
        fn = tri_attn_shift
    elif a.impl == "v2":
        # K-24 v2 (boltz_neuron/k24v2_kernel.py): qT, kT [B, D, J], v [B, J, D], negm [B, 1, J], biasT [H, J, J] bf16
        from boltz_neuron.k24v2_kernel import k24v2_attention
        args = (np.zeros((B, D, J), bf), np.zeros((B, D, J), bf), np.zeros((B, J, D), bf), np.zeros((B, 1, J), bf),
                np.zeros((H, J, J), bf))
        kw = dict(scale=1.0 / math.sqrt(D), dge=a.dge, **json.loads(a.v2_kw))
        fn = k24v2_attention
    elif a.impl == "transition":
        # SP-TRANSITION pair transition (boltz_neuron/transition_nki_kernel.py): z [N*N, 128] bf16 + LayerNorm /
        # fc1 / fc2 / fc3 weights, one LNC=2 call over all N*N pairs (--j = N)
        from boltz_neuron.transition_nki_kernel import compile_args, pair_transition
        args = compile_args(J)
        kw = {k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(a.t_kw).items()}   # lookahead
        fn = pair_transition
    else:
        from boltz_neuron.k24nkilib.core.attention.attention_cte import attention_cte
        args = (np.zeros((B, J, D), bf), np.zeros((B, D, J), bf), np.zeros((B, J, D), bf))
        kw = dict(scale=1.0 / math.sqrt(D), causal_mask=False, tp_q=True, tp_k=False, tp_out=a.tp_out,
                  position_bias=np.zeros((H, J, J), np.float32), bias_heads=H, k24_dge=a.dge, k24_pt=a.pt)
        fn = attention_cte
    kernel, fe = _resolve_framework_and_get_kernel_frontend(fn[a.lnc], sys._getframe(0), *args, **kw)
    inputs = kernel._bind_args(args, kw)
    bopts = ["--enable-perf-sim"] + (["--dump-postsched-trace"] if a.postsched_trace else [])
    opts = dataclasses.replace(kernel._compile_opts(), artifacts_dir=out, output_path=os.path.join(out, "kernel.neff"),
                               use_colz=False, neuronx_cc_backend_opts=tuple(bopts))
    nir = compile_kernel_to_nir(kernel, inputs=inputs, compile_opts=opts, frontend=fe, enable_cache=False)
    compile_bir_to_neff(opts, nir, input_arrays=[], argument_names=[s.name for s in nir.descriptor.input_specs],
                        output_arg_names=[s.name for s in nir.descriptor.output_specs])
    meta = {"impl": a.impl, "v2_kw": json.loads(a.v2_kw) if a.impl == "v2" else None,
            "v3_kw": json.loads(a.v3_kw) if a.impl == "v3" else None, "node": a.node, "rows": a.rows,
            "t_kw": json.loads(a.t_kw) if a.impl == "transition" else None,
            "J": J, "B": B, "D": D, "H": H, "lnc": a.lnc, "dge": a.dge, "pt": a.pt if a.impl != "v2" else "-",
            "tp_out": a.tp_out,
            "mac_count_nki": nir.mac_count, "scheduling": nir.scheduling, "allocation": nir.allocation,
            "env": {k: v for k, v in os.environ.items() if k.startswith("BOLTZ_NEURON_K24_")}}
    with open(os.path.join(out, "k24_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return out


def _ap_elems(ap):
    """'[{[1664,128],[1,416]},{...}]' -> element count of each access pattern (product of the sizes)."""
    res = []
    for grp in re.findall(r"\{([^{}]*)\}", ap or ""):
        n = 1
        for _, size in re.findall(r"\[(-?\d+),(\d+)\]", grp):
            n *= int(size)
        res.append(n)
    return res


def _union(intervals):
    tot, cur_s, cur_e = 0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot


def _critical_path(ev):
    """Walk back from the last-finishing instruction along its latest-finishing dependency. Each step charges
    [dependency end, instruction end] to the instruction's engine (and edge type), so the parts sum to the makespan.
    Returns {engine: ns} and {engine/edge: ns} (edge = how the step was bound: Flow = data, Engine = same-queue order,
    Anti = buffer reuse)."""
    by_id, eng_of = {}, {}
    for eng in ENGINES:
        for e in ev.get(eng, []):
            by_id[e["bir_id"]] = e
            eng_of[e["bir_id"]] = eng
    if not by_id:
        return {}, {}
    cur = max(by_id.values(), key=lambda e: e["start_ts"] + e["duration_ns"])
    acc, acc_edge, seen = collections.Counter(), collections.Counter(), set()
    while cur is not None and cur["bir_id"] not in seen:
        seen.add(cur["bir_id"])
        end = cur["start_ts"] + cur["duration_ns"]
        # binding dependency: finished latest but no later than this start (a DMA queue's Engine edge can end
        # after the next DMA starts: the queue pipelines, so such an edge did not delay it)
        deps = [d for d in cur.get("dependencies", []) if d["bir_id"] in by_id and d["end_time"] <= cur["start_ts"] + 1]
        name = LABEL[eng_of[cur["bir_id"]]]
        if not deps:
            acc[name] += end
            acc_edge[name + "/start"] += end
            break
        d = max(deps, key=lambda d: d["end_time"])
        acc[name] += end - d["end_time"]
        acc_edge[f"{name}/{d.get('edge_type')}"] += end - d["end_time"]
        cur = by_id[d["bir_id"]]
    return dict(acc), dict(acc_edge)


# Device calibration (tutorial #79 design draft, from the cte device profile at N = 960): PE ~40 ns per matmul plus
# 0.42 ns per moving column, ACT ~1.4 ns per element per lane, both per core. Applied per instruction to the perf_sim
# events (all PE instructions incl. transposes; all ACT instructions, the exp rate standing in for copies). Busy time
# of one engine, not a makespan: it assumes the other engines and the DMA keep up.
CAL_PE_NS, CAL_PE_COL_NS, CAL_ACT_ELEM_NS = 40.0, 0.42, 1.4


def _free_elems(ap):
    """Free-dim element count per partition of the first access pattern ('[{[p_stride,P],[s,n],...}]')."""
    grp = re.findall(r"\{([^{}]*)\}", ap or "")
    if not grp:
        return 0
    dims = [int(n) for _, n in re.findall(r"\[(-?\d+),(\d+)\]", grp[0])]
    return math.prod(dims[1:]) if len(dims) > 1 else 1


def calibrated(ev):
    pe = [_free_elems(e.get("output_aps")) for e in ev.get("Tensor0", [])]
    act = [_free_elems(e.get("output_aps")) for e in ev.get("Scalar0", [])]
    return {"PE_ns": sum(CAL_PE_NS + CAL_PE_COL_NS * c for c in pe), "PE_moving_cols": sum(pe),
            "ACT_ns": CAL_ACT_ELEM_NS * sum(act), "ACT_elems_per_lane": sum(act)}


def analyze(d, nc="nc00", top=6):
    pj = sorted(glob.glob(os.path.join(d, f"perf_sim.{nc}_sg00.*.json")))
    if not pj:
        raise SystemExit(f"no perf_sim.{nc}_sg00.*.json under {d} (compile with --enable-perf-sim)")
    sim = json.load(open(pj[0]))
    ev = sim["engine_events"]
    makespan = max(e["start_ts"] + e["duration_ns"] for lst in ev.values() for e in lst)
    est, spill = None, None
    log = os.path.join(d, "log-neuron-cc.txt")
    if os.path.exists(log):
        for line in open(log, errors="replace"):
            m = re.search(rf"\({nc}/sg00\) \[PerfSimPass\]: perf_sim_at_end: Estimated latency \(ns\).*: (\d+)", line)
            if m:
                est = int(m.group(1))
            m = re.search(rf"Peak internal HBM memory usage of {nc}/sg00: (\d+)B \(including (\d+)B anticipated spills", line)
            if m:
                spill = {"internal_hbm_bytes": int(m.group(1)), "sb_spill_bytes": int(m.group(2))}
    src_cache = {}

    def src(loc):
        path, _, ln = (loc or "").rpartition(":")
        if path and path not in src_cache:
            try:
                src_cache[path] = open(path).read().splitlines()
            except OSError:
                src_cache[path] = []
        lines = src_cache.get(path, [])
        txt = lines[int(ln) - 1].strip() if ln.isdigit() and 1 <= int(ln) <= len(lines) else ""
        return f"L{ln} {txt[:60]}"

    engines = {}
    for eng in ENGINES:
        lst = ev.get(eng, [])
        busy = sum(e["duration_ns"] for e in lst)
        seq = ev.get(eng + ".seq", [])
        occ = _union([(e["start_ts"], e["start_ts"] + e["duration_ns"]) for e in lst])
        row = {"instructions": len(lst), "busy_ns": busy, "busy_frac": round(busy / makespan, 3) if makespan else 0,
               # time with >= 1 instruction of this engine in flight (durations overlap when the engine pipelines)
               "occupied_ns": occ, "occupied_frac": round(occ / makespan, 3) if makespan else 0,
               "seq_ns": sum(e["duration_ns"] for e in seq),
               "out_elems": sum(sum(_ap_elems(e.get("output_aps"))) for e in lst),
               "in_elems": sum(sum(_ap_elems(e.get("input_aps"))) for e in lst)}
        if eng == "SyncDMA0":
            pk = [(p["start"], p["end"]) for e in lst for p in e.get("packet_schedule", [])]
            row["ring_busy_ns"] = _union(pk)            # time with >= 1 DMA packet in flight
            row["ring_busy_frac"] = round(row["ring_busy_ns"] / makespan, 3) if makespan else 0
            row["packet_ns_sum"] = sum(e - s for s, e in pk)
            row["instr_span_union_ns"] = _union([(e["start_ts"], e["start_ts"] + e["duration_ns"]) for e in lst])
            row["dge_types"] = dict(collections.Counter(str(e.get("dge_type")) for e in lst))
        by = collections.defaultdict(lambda: [0, 0, 0])
        for e in lst:
            key = (e["opcode"], src(e.get("nki_source_location")))
            by[key][0] += 1
            by[key][1] += e["duration_ns"]
            if eng == "SyncDMA0":
                by[key].append(sum(p["end"] - p["start"] for p in e.get("packet_schedule", [])))
            by[key][2] += sum(_ap_elems(e.get("output_aps")))
        row["top"] = [{"opcode": k[0], "src": k[1], "n": v[0], "ns": v[1], "mean_ns": round(v[1] / v[0]),
                       "out_elems": v[2], **({"ring_ns": sum(v[3:])} if len(v) > 3 else {})}
                      for k, v in sorted(by.items(), key=lambda kv: -kv[1][1])[:top]]
        engines[LABEL[eng]] = row
    res = {"dir": d, "nc": nc, "perf_sim_json": os.path.basename(pj[0]), "makespan_ns": makespan,
           "perf_sim_at_end_ns": est, "engines": engines, "calibrated": calibrated(ev)}
    res["critical_path_ns"], res["critical_path_by_edge_ns"] = _critical_path(ev)
    mp = os.path.join(d, "k24_meta.json")
    if os.path.exists(mp):
        res["meta"] = json.load(open(mp))
    for name in ("instruction_stats.txt", "dma_stats.txt"):
        p = os.path.join(d, nc, "sg00", name)
        if os.path.exists(p):
            res[name] = open(p).read()
    m = re.search(r"ACT_TABLE_LOAD\s*│\s*(\d+)", res.get("instruction_stats.txt", ""))
    res["act_table_loads"] = int(m.group(1)) if m else 0
    res["spill"] = spill
    return res


def report(res):
    m = res.get("meta", {})
    print(f"== {res['dir']} ({res['nc']})  J={m.get('J')} B={m.get('B')} D={m.get('D')} env={m.get('env')}")
    print(f"   perf_sim makespan {res['makespan_ns'] / 1e3:.1f} us (log perf_sim_at_end {res['perf_sim_at_end_ns']}); "
          f"ACT_TABLE_LOAD {res.get('act_table_loads')}; spill {res.get('spill')}")
    print(f"   {'eng':5s} {'instr':>7s} {'sum_us':>9s} {'occ_us':>9s} {'occ%':>6s} {'out_Melem':>10s}  notes")
    for name, r in res["engines"].items():
        note = ""
        if name == "DMA":
            note = (f"ring busy {r['ring_busy_ns'] / 1e3:.1f} us ({100 * r['ring_busy_frac']:.0f}%), "
                    f"packet-ns sum {r['packet_ns_sum'] / 1e3:.1f} us; per-DMA latency sum, not occupancy")
        print(f"   {name:5s} {r['instructions']:7d} {r['busy_ns'] / 1e3:9.1f} {r['occupied_ns'] / 1e3:9.1f} "
              f"{100 * r['occupied_frac']:6.1f} {r['out_elems'] / 1e6:10.2f}  {note}")
        for t in r["top"][:4]:
            ring = f" ring {t['ring_ns'] / 1e3:.1f} us" if "ring_ns" in t else ""
            print(f"         {t['opcode']:22s} n={t['n']:6d} {t['ns'] / 1e3:8.1f} us mean {t['mean_ns']:5d} ns{ring}  "
                  f"{t['src']}")
    cal = res.get("calibrated") or {}
    if cal:
        print(f"   calibrated busy (us, one core): PE {cal['PE_ns'] / 1e3:.1f} (40 ns + 0.42 ns/col), "
              f"ACT {cal['ACT_ns'] / 1e3:.1f} (1.4 ns/elem/lane); DVE / Pool / DMA: perf_sim only")
    print(f"   critical path (us): " + ", ".join(f"{k} {v / 1e3:.1f}" for k, v in
                                               sorted(res["critical_path_ns"].items(), key=lambda kv: -kv[1])))
    print(f"   critical path by bound edge (us): " + ", ".join(
        f"{k} {v / 1e3:.1f}" for k, v in sorted(res["critical_path_by_edge_ns"].items(), key=lambda kv: -kv[1])[:8]))


def _dma_descriptors(txt):
    """dma_stats.txt -> {"cast": n, "copy": n, "transpose": n, "total": n} (static descriptors in the NEFF)."""
    out = {}
    for op in ("cast", "copy", "transpose"):
        m = re.search(rf"│\s*{op}\s*│\s*(\d+)", txt or "")
        if m:
            out[op] = int(m.group(1))
    m = re.search(r"Total descriptors:\s*(\d+)", txt or "")
    if m:
        out["total"] = int(m.group(1))
    return out


def table(results):
    print(f"{'dir':16s} {'J':>5s} {'dge':4s} {'pt':3s} {'knobs':18s} {'sim_us':>7s} | occupied % of makespan: "
          f"{'PE':>5s} {'DVE':>5s} {'ACT':>5s} {'Pool':>5s} {'DMAr':>5s} | {'PE_n':>6s} {'DVE_n':>6s} {'ACT_n':>5s} "
          f"{'DMA_n':>5s} {'desc_k':>6s} {'tpos_k':>6s} | calibrated us: {'PE':>6s} {'ACT':>6s}")
    for r in results:
        m, e = r.get("meta", {}), r["engines"]
        knobs = ("v2" + "".join(f",{k}={v}" for k, v in (m.get("v2_kw") or {}).items()) + ";"
                 if m.get("impl") == "v2" else "")
        if m.get("impl") == "v3":
            knobs = f"v3 {m.get('node')}" + "".join(f",{k}={v}" for k, v in (m.get("v3_kw") or {}).items()) + ";"
        elif m.get("impl") == "k62v3":
            knobs = "k62v3;"
        elif m.get("impl") == "transition":
            knobs = "tr" + "".join(f",{k}={v}" for k, v in (m.get("t_kw") or {}).items()) + ";"
        knobs += ",".join(f"{k[len('BOLTZ_NEURON_K24_'):]}={v}" for k, v in sorted(m.get("env", {}).items())
                         if k not in ("BOLTZ_NEURON_K24_DGE", "BOLTZ_NEURON_K24_PT")) + (",TPOUT" if m.get("tp_out")
                                                                                          else "")
        dd = _dma_descriptors(r.get("dma_stats.txt"))
        print(f"{os.path.basename(os.path.normpath(r['dir'])):16s} {m.get('J', 0):5d} {m.get('dge', '?'):4s} "
              f"{m.get('pt', '?'):3s} {knobs or '-':18s} {r['makespan_ns'] / 1e3:7.1f} | {'':23s}"
              + " ".join(f"{100 * e[k]['occupied_frac']:5.1f}" for k in ("PE", "DVE", "ACT", "Pool"))
              + f" {100 * e['DMA']['ring_busy_frac']:5.1f} | {e['PE']['instructions']:6d} {e['DVE']['instructions']:6d} "
              f"{e['ACT']['instructions']:5d} {e['DMA']['instructions']:5d} {dd.get('total', 0) // 1000:6d} "
              f"{dd.get('transpose', 0) // 1000:6d} | {'':15s}{r['calibrated']['PE_ns'] / 1e3:6.1f} "
              f"{r['calibrated']['ACT_ns'] / 1e3:6.1f}")


DEVICE_FIELDS = ("total_time", "tensor_engine_active_time_percent", "vector_engine_active_time_percent",
                 "scalar_engine_active_time_percent", "gpsimd_engine_active_time_percent",
                 "sync_engine_active_time_percent", "dma_active_time_percent", "static_dma_active_time_percent",
                 "software_dynamic_dma_active_time_percent", "hardware_dynamic_dma_active_time_percent",
                 "tensor_engine_instruction_count", "vector_engine_instruction_count",
                 "scalar_engine_instruction_count", "gpsimd_engine_instruction_count", "sync_engine_instruction_count",
                 "dma_transfer_count", "dma_transfer_total_bytes", "dma_packet_time", "hbm_read_bytes",
                 "hbm_write_bytes", "event_count", "throttle_avg_util_limit_nc0_percent",
                 "throttle_avg_util_limit_nc1_percent")


def compare(model_dir, device_json):
    """Model summary next to a `neuron-explorer view --output-format summary-json` of the same NEFF.
    Untested on device as of 2026-12-09: field names are from `neuron-explorer view --terminology` (2.34)."""
    res = analyze(model_dir)
    dev = json.load(open(device_json))
    found = []

    def walk(x, path):
        if isinstance(x, dict):
            if "total_time" in x:
                found.append((path or "/", x))
            for k, v in x.items():
                walk(v, f"{path}/{k}")
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{path}[{i}]")

    walk(dev, "")
    e = res["engines"]
    model = {"total_time": res["makespan_ns"] * 1e-9,
             "tensor_engine_active_time_percent": 100 * e["PE"]["occupied_frac"],
             "vector_engine_active_time_percent": 100 * e["DVE"]["occupied_frac"],
             "scalar_engine_active_time_percent": 100 * e["ACT"]["occupied_frac"],
             "gpsimd_engine_active_time_percent": 100 * e["Pool"]["occupied_frac"],
             "dma_active_time_percent": 100 * e["DMA"]["ring_busy_frac"],
             "tensor_engine_instruction_count": e["PE"]["instructions"],
             "vector_engine_instruction_count": e["DVE"]["instructions"],
             "scalar_engine_instruction_count": e["ACT"]["instructions"],
             "gpsimd_engine_instruction_count": e["Pool"]["instructions"]}
    if not found:
        print(f"no metrics dict with 'total_time' in {device_json}")
    for path, d in found:
        print(f"== device {path} vs model {res['dir']} ({res['nc']}, one core; model instruction counts are BIR "
              f"instructions, the device counts ISA instructions incl. semaphores/LDWEIGHTS)")
        for f in DEVICE_FIELDS:
            if f in d or f in model:
                print(f"   {f:44s} device {str(d.get(f, 'n/a')):>16s}   model {str(model.get(f, '')):>16s}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compile")
    c.add_argument("--j", type=int, required=True, help="padded tokens N (= kernel seq len J)")
    c.add_argument("--rows", type=int, default=64, help="pair rows per kernel call (BOLTZ_NEURON_K24_I_CHUNK)")
    c.add_argument("--heads", type=int, default=4)
    c.add_argument("--d", type=int, default=32)
    c.add_argument("--lnc", type=int, default=2)
    c.add_argument("--dge", default=os.environ.get("BOLTZ_NEURON_K24_DGE", "none"))
    c.add_argument("--pt", default=os.environ.get("BOLTZ_NEURON_K24_PT", "dma"))
    c.add_argument("--tp-out", action="store_true")
    c.add_argument("--impl", choices=("cte", "v2", "v3", "k62v3", "transition"), default="cte",
                   help="cte: vendored attention_cte (current K-24); v2: boltz_neuron/k24v2_kernel.py (K-24 v2); "
                        "v3: boltz_neuron/k24v3_kernel.py (K-24 v3, --node); k62v3: K-62 tri_attn_shift core; "
                        "transition: boltz_neuron/transition_nki_kernel.py over N*N pairs (--j = N, --t-kw)")
    c.add_argument("--v2-kw", default="{}", help="v2 kernel kwargs as JSON, e.g. '{\"group\": 2, \"lag\": 2}'")
    c.add_argument("--v3-kw", default="{}", help="v3 kernel kwargs as JSON, e.g. '{\"unit\": \"chunk\"}'")
    c.add_argument("--t-kw", default="{}", help="transition kernel kwargs as JSON, e.g. '{\"hidden\": \"stock\"}'")
    c.add_argument("--node", choices=("start", "end"), default="start", help="v3: starting / ending node layout")
    c.add_argument("--postsched-trace", action="store_true", help="also --dump-postsched-trace (ps_trace.*.json)")
    c.add_argument("--out", required=True)
    z = sub.add_parser("analyze")
    z.add_argument("dirs", nargs="+")
    for p in (c, z):
        p.add_argument("--json", help="append the summary as one JSON line to this file")
    t = sub.add_parser("table", help="one row per artifacts dir (re-analyses each)")
    t.add_argument("dirs", nargs="+")
    k = sub.add_parser("compare", help="model vs a device neuron-explorer summary-json of the same NEFF")
    k.add_argument("dir")
    k.add_argument("device_json")
    a = ap.parse_args(argv)
    if a.cmd == "table":
        table([analyze(d) for d in a.dirs if glob.glob(os.path.join(d, "perf_sim.nc00_sg00.*.json"))])
        return
    if a.cmd == "compare":
        compare(a.dir, a.device_json)
        return
    dirs = [compile_kernel(a)] if a.cmd == "compile" else a.dirs
    for d in dirs:
        res = analyze(d)
        with open(os.path.join(d, "summary.json"), "w") as f:
            json.dump(res, f, indent=1)
        report(res)
        if a.json:
            with open(a.json, "a") as f:
                f.write(json.dumps({k: v for k, v in res.items() if not k.endswith(".txt")}) + "\n")


if __name__ == "__main__":
    main()
