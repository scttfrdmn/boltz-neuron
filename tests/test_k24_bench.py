"""scripts/k24_bench.py off device: knob table vs the code, matrix generation, validation, winner/combo analysis,
the orchestration (subprocesses faked), the CPU reference check and the worker's plumbing on CPU (tutorial #133)."""
import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "k24_bench.py")
spec = importlib.util.spec_from_file_location("k24_bench", SCRIPT)
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)
P = B.P
ENV_GET = re.compile(r'environ\.get\(\s*"([A-Z0-9_]+)"(?:\s*,\s*"([^"]*)")?\s*\)')


def _src(*parts):
    return open(os.path.join(ROOT, "boltz_neuron", *parts)).read()


def test_knob_table_matches_the_code():
    tri = _src("k24_tri_attn.py")
    cte = _src("k24nkilib", "core", "attention", "attention_cte.py")
    pre = dict(re.findall(r'os\.environ\.setdefault\(\s*"([A-Z0-9_]+)"\s*,\s*"([^"]*)"\s*\)', _src("preamble.py")))
    for name, default in ENV_GET.findall(tri):           # read by k24_tri_attn: defaults are the effective ones
        if name == "BOLTZ_NEURON_STOCK_ABOVE_N":          # K-54 size switch: the bench pins it to 0
            continue
        if name == "TORCH_NEURONX_COMPILE_ONLY":           # the SDK's off-box mode, not a knob (mask check only)
            continue
        assert name in B.BY_ENV, name
        default = pre.get(name, default)                  # the bench applies the preamble (e.g. K-62 on by default)
        assert B.BY_ENV[name].default == default, (name, default)
    for name, default in ENV_GET.findall(cte):
        if name.startswith("NKI_"):
            continue
        k = B.BY_ENV[name]
        if k.read == "kernel-import":
            assert k.default == default, (name, default)
        else:   # DGE / PT: the kernel's module default is overwritten from the kernel kwargs on every call
            assert k.read == "trace" and name in (P + "DGE", P + "PT"), name
    assert "_K24_DGE = {" in cte and ".get(k24_dge, None)" in cte and "_K24_PT = k24_pt" in cte
    mentioned = set(re.findall(r"BOLTZ_NEURON_K(?:24_[A-Z0-9_]*[A-Z0-9]|62(?:_[A-Z0-9_]*[A-Z0-9])?)\b", tri + cte))
    assert mentioned <= set(B.BY_ENV), mentioned - set(B.BY_ENV)
    for k in B.KNOBS:
        if k.scope == "module":
            assert k.env in mentioned, k.env
        if k.kind == "choice":
            assert k.default in k.values and set(k.sweep) <= set(k.values) - {k.default}
    assert B.BY_ENV[P + "I_CHUNK"].hi * B.HEADS == B.MAX_BS == int(re.search(r"_MAX_BS = (\d+)", cte).group(1))


def test_matrix_is_one_knob_at_a_time():
    cfgs = B.build_matrix()
    assert cfgs[0]["name"] == "default" and cfgs[0]["env"] == {}
    names, ids = [c["name"] for c in cfgs], [c["id"] for c in cfgs]
    assert len(set(names)) == len(names) and len(set(ids)) == len(ids)
    swept = {}
    for c in cfgs[1:]:
        k = B.BY_ENV[c["knob"]]
        assert k.scope == "module"
        assert c["env"] == {**dict(k.requires), k.env: c["env"][k.env]}
        assert c["env"][k.env] != k.default
        assert B.validate(c["env"])[0] == [], c
        swept.setdefault(k.env, set()).add(c["env"][k.env])
    for k in B.KNOBS:
        assert swept.get(k.env, set()) == set(k.sweep), k.env
    assert not any(c["env"].get("BOLTZ_NEURON_XLAYER") or c["env"].get("NEURON_LOGICAL_NC_CONFIG") for c in cfgs)
    assert B.config_id({}) == cfgs[0]["id"] == B.build_matrix()[0]["id"]  # stable (names the cache dirs)
    only = B.build_matrix(only=["K24_ROWMAX=scalar"])
    assert [c["name"] for c in only] == ["default", "K24_ROWMAX=scalar"]


@pytest.mark.parametrize("env, msg", [
    ({P + "ROWMAX": "Scalar"}, "valid"),
    ({P + "I_CHUNK": "0"}, "1..128"),
    ({P + "I_CHUNK": "129"}, "1..128"),
    ({P + "I_CHUNK": "sixty"}, "integer"),
    ({P + "BIAS_MODE": "preload"}, "valid"),
    ({P + "LAYUOT": "v2"}, "unknown"),
    ({P + "BIAS": "hilo", P + "BIAS_MODE": "evict"}, "needs"),
    ({"BOLTZ_NEURON_XLAYER": "0"}, "not a module knob"),
])
def test_validate_rejects(env, msg):
    errs, _ = B.validate(env)
    assert errs and any(msg in e for e in errs), errs


@pytest.mark.parametrize("env, msg", [
    ({P + "SPLIT": "bitmask"}, "without K24_BIAS=hilo"),
    ({P + "LAYOUT": "v2", P + "TPOUT": "1"}, "no effect"),
    ({P + "LAYOUT": "v2", P + "BIAS": "hilo"}, "no effect"),
    ({P + "PT": "pe", P + "PT_PE_MAX_N": "512"}, "ignored"),
    ({P + "I_CHUNK": "48"}, "divides"),
])
def test_validate_warns(env, msg):
    errs, warns = B.validate(env)
    assert not errs and any(msg in w for w in warns), warns


def test_parse_config():
    c = B.parse_config("wide:K24_I_CHUNK=104,K24_PT=pe")
    assert c["name"] == "wide" and c["env"] == {P + "I_CHUNK": "104", P + "PT": "pe"} and c["knob"] == "custom"
    assert B.parse_config("K24_ROWMAX=scalar")["name"] == "K24_ROWMAX=scalar"
    assert B.parse_config("K24_PT=")["env"] == {}
    c = B.parse_config("v3all:K24_IMPL=v3,K62_MAX_N=0,K62=1")          # K-62 short names expand too
    assert c["env"] == {P + "IMPL": "v3", "BOLTZ_NEURON_K62_MAX_N": "0", "BOLTZ_NEURON_K62": "1"}
    for k in B.build_matrix():                                           # matrix names round-trip (',' for '+')
        if k["name"] != "default":
            assert B.parse_config(k["name"].replace("+", ","))["env"] == k["env"], k["name"]


def _rows(spec, ns=(256, 416), rel=0.02):
    """spec: name -> (env, knob, {N: ratio} or ratio, rel or None, error)."""
    rows = []
    for name, (env, knob, ratio, r, err) in spec.items():
        for n in ns:
            for node in B.NODES:
                x = ratio.get(n, 1.0) if isinstance(ratio, dict) else ratio
                row = {"config": name, "knob": knob, "env": env, "N": n, "node": node, "ms_median": 10.0 * x,
                       "rel_l2": rel if r is None else r, "max_abs_err": 0.01}
                if err and n == ns[-1] and node == "end":
                    row["error"] = err
                rows.append(row)
    return rows


def test_analyse_winners_suggestion_and_combo():
    rows = _rows({
        "default": ({}, None, 1.0, None, None),
        "K24_ROWMAX=scalar": ({P + "ROWMAX": "scalar"}, P + "ROWMAX", 0.90, None, None),
        "K24_DGE=sw": ({P + "DGE": "sw"}, P + "DGE", 1.05, None, None),
        "K24_DGE=hw": ({P + "DGE": "hw"}, P + "DGE", 0.95, None, None),
        "K24_QK_ROWTILE=1": ({P + "QK_ROWTILE": "1"}, P + "QK_ROWTILE", 0.98, None, None),
        "K24_TPOUT=1": ({P + "TPOUT": "1"}, P + "TPOUT", 1.005, None, None),        # inside min_gain
        "K24_BIAS=hilo": ({P + "BIAS": "hilo"}, P + "BIAS", 0.97, 0.03, None),       # less accurate
        "K24_PT=pe": ({P + "PT": "pe"}, P + "PT", {256: 0.90, 416: 1.15}, None, None),
        "K24_BIAS_MODE=evict": ({P + "BIAS_MODE": "evict"}, P + "BIAS_MODE", 0.80, None, "kernel_assert"),
    })
    rows += [dict(r, ms_median=r["ms_median"] * 1.02) for r in rows if r["config"] == "default"]  # re-run
    an = B.analyse(rows)
    assert an["winners"] == {P + "ROWMAX": "K24_ROWMAX=scalar", P + "DGE": "K24_DGE=hw",
                             P + "QK_ROWTILE": "K24_QK_ROWTILE=1"}
    assert an["suggest"] == {P + "PT_PE_MAX_N": "256"}
    assert an["combo"]["env"] == {P + "ROWMAX": "scalar", P + "DGE": "hw", P + "QK_ROWTILE": "1",
                                  P + "PT_PE_MAX_N": "256"}
    s = an["stats"]["K24_ROWMAX=scalar"]
    assert s["complete"] and s["acc_ok"] and abs(s["gmean"] - 0.90 / 1.01) < 1e-9  # vs the median of both runs
    assert not an["stats"]["K24_BIAS=hilo"]["acc_ok"] and an["stats"]["K24_BIAS_MODE=evict"]["errors"]
    assert max(an["drift"].values()) == pytest.approx(0.02 / 1.01)
    md = B.markdown(rows, an)
    assert "| K24_ROWMAX=scalar | 9.00 (0.891)" in md and "winner" in md and "PT_PE_MAX_N=256" in md
    assert "accuracy worse than default" in md and "1 error(s): kernel_assert" in md and "drift" in md


def test_combo_drops_conflicting_winner():
    rows = _rows({
        "default": ({}, None, 1.0, None, None),
        "K24_BIAS=hilo": ({P + "BIAS": "hilo"}, P + "BIAS", 0.90, 0.015, None),
        "K24_BIAS_MODE=evict": ({P + "BIAS_MODE": "evict"}, P + "BIAS_MODE", 0.95, None, None),
    })
    an = B.analyse(rows)
    assert set(an["winners"]) == {P + "BIAS", P + "BIAS_MODE"}
    assert an["combo_env"] == {P + "BIAS": "hilo"} and an["combo"] is None   # already measured


def test_gate_passes_only_a_complete_accurate_faster_config(tmp_path, capsys):
    v3 = {P + "IMPL": "v3"}
    rows = _rows({
        "default": ({}, None, 1.0, None, None),
        "K24_IMPL=v3": (v3, P + "IMPL", {960: 0.55, 416: 1.0}, None, None),
        "slow": (v3, "custom", 0.995, None, None),
        "worse": (v3, "custom", 0.5, 0.03, None),
        "broken": (v3, "custom", 0.5, None, "knob not applied: {'impl': ['v3', 'cte']}"),
    }, ns=(416, 960))
    ok, why = B.gate(rows, "K24_IMPL=v3", [960])
    assert ok and why.startswith("time ratio 0.550") and "960 start 5.500/10.000 ms" in why
    assert not B.gate(rows, "K24_IMPL=v3", [416])[0]                    # equal time at 416
    assert "time ratio 0.995" in B.gate(rows, "slow", [960])[1]
    assert "rel_l2 0.03" in B.gate(rows, "worse", [960])[1]
    assert "knob not applied" in B.gate(rows, "broken", [960])[1]
    part = [r for r in rows if not (r["config"] == "K24_IMPL=v3" and r["node"] == "end")]
    assert "cells not measured: 960 end" in B.gate(part, "K24_IMPL=v3", [960])[1]
    assert B.gate(rows, "nope", [960]) == (False, "no rows for nope")
    assert B.gate([r for r in rows if r["config"] != "default"], "K24_IMPL=v3")[1] == "no default rows"
    out = tmp_path / "k.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert B.main(["--phase", "gate", "--gate", "K24_IMPL=v3", "--n", "960", "--out", str(out)]) == 0
    assert "gate K24_IMPL=v3: PASS" in capsys.readouterr().out
    assert B.main(["--phase", "gate", "--gate", "slow", "--n", "960", "--out", str(out)]) == 1
    assert B.main(["--phase", "gate", "--gate", "K24_IMPL=v3", "--out", str(tmp_path / "none.jsonl")]) == 1
    with pytest.raises(SystemExit, match="needs --gate"):
        B.main(["--phase", "gate", "--out", str(out)])


def test_list_needs_no_torch():
    code = ("import sys, runpy; sys.modules['torch'] = None; sys.argv = ['k24_bench.py', '--list']; "
            f"runpy.run_path({SCRIPT!r}, run_name='__main__')")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert "BOLTZ_NEURON_K24_ROWMAX" in p.stdout and "K24_BIAS=hilo+K24_SPLIT=bitmask" in p.stdout
    assert "INVALID" not in p.stdout
    bad = subprocess.run([sys.executable, SCRIPT, "--list", "--config", "K24_ROWMAX=fast"], capture_output=True,
                         text=True)
    assert bad.returncode == 1 and "INVALID" in bad.stdout


def test_cpu_reference_check_quick():
    pytest.importorskip("boltz.model.layers.triangular_attention.attention")
    lines = []
    assert B.cpu_reference_check(quick=True, log=lines.append) == []
    assert lines[-1].endswith("checks passed") and not any(ln.startswith("FAIL") for ln in lines)


def test_orchestration_with_faked_subprocesses(tmp_path, monkeypatch, capsys):
    calls = []

    def fake_spawn(cmd, env, log_path, timeout, echo):
        calls.append((cmd, env))
        if "--make-ref" in cmd:
            return 0, [{"ref": "x"}]
        cfg = json.loads(cmd[cmd.index("--worker") + 1])
        x = 0.9 if cfg["env"].get(P + "ROWMAX") == "scalar" else 1.0
        x *= 0.95 if cfg["env"].get(P + "DGE") == "hw" else 1.0
        return 0, [{"config": cfg["name"], "knob": cfg["knob"], "env": cfg["env"], "config_id": cfg["id"], "N": n,
                    "node": nd, "ms_median": 10 * x, "ms_p10": 9.9 * x, "ms_p90": 10.1 * x, "ms_pipelined": 9.8 * x,
                    "rel_l2": 0.02, "max_abs_err": 0.01} for n in (256, 416) for nd in B.NODES]

    monkeypatch.setattr(B, "_spawn", fake_spawn)
    monkeypatch.setenv(P + "ROWMAX", "scalar")          # stray shell setting: must not leak into "default"
    out = tmp_path / "k24.jsonl"
    argv = ["--out", str(out), "--n", "256", "416", "--cache-root", str(tmp_path / "cache")]
    assert B.main(argv) == 0
    workers = [(json.loads(c[c.index("--worker") + 1]), e) for c, e in calls if "--worker" in c]
    nmat = len(B.build_matrix())
    assert len(workers) == nmat + 2                      # matrix + default re-run + combo
    assert [w[0]["name"] for w in workers[-2:]] == ["default", "combo"]
    assert workers[-1][0]["env"] == {P + "ROWMAX": "scalar", P + "DGE": "hw"}
    for cfg, env in workers:
        assert {k: v for k, v in env.items() if k in B.MODULE_ENVS} == cfg["env"]
        assert env["BOLTZ_NEURON_STOCK_ABOVE_N"] == "0" and env["PYTHONPATH"].split(os.pathsep)[0] == B.REPO
        assert env["TORCH_NEURONX_NEFF_CACHE_DIR"] == str(tmp_path / "cache" / cfg["id"] / "neff")
    rows = [json.loads(ln) for ln in open(out)]
    assert len(rows) == 4 * (nmat + 2)
    md = open(tmp_path / "k24.md").read()
    assert "| combo |" in md and "Winners" in md
    calls.clear()
    assert B.main(argv + ["--resume", "--phase", "sweep"]) == 0  # complete configs skipped; default re-run forced
    assert [json.loads(c[c.index("--worker") + 1])["name"] for c, _ in calls if "--worker" in c] == ["default"]


def test_reference_and_worker_plumbing_on_cpu(tmp_path, monkeypatch, capsys):
    """ref subprocess for real (CPU, random weights); the worker with K-24's kernel emulated on CPU."""
    pytest.importorskip("boltz.model.layers.triangular_attention.attention")
    import torch

    monkeypatch.setenv(P + "I_CHUNK", "16")
    import boltz_neuron.k24_tri_attn as K
    K = importlib.reload(K)
    try:
        args = ["--n", "16", "32", "--reps", "3", "--warmup", "1", "--ckpt", "", "--ref-root", str(tmp_path),
                "--pad", "3"]
        B.main(["--make-ref"] + args)
        rdir = B.ref_dir(B.parser().parse_args(args))
        assert sorted(os.listdir(rdir)) == ["meta.json", "ref_end_N16.pt", "ref_end_N32.pt", "ref_start_N16.pt",
                                            "ref_start_N32.pt", "weights.pt"]
        emu = B.EmulatedCTE()
        monkeypatch.setattr(K, "_kernel", lambda: emu)

        def forward(self, x, mask=None, chunk_size=None, use_kernels=False, residual=False):
            fn = K._forward_fn_v2 if K._layout_for(bool(self.starting), x.shape[1]) == "v2" else K._forward_fn
            o = B.k24_call(fn, self, x, mask)
            return x + o if residual else o

        monkeypatch.setattr(K, "forward", forward)
        cfg = {"name": "K24_I_CHUNK=16", "knob": P + "I_CHUNK", "env": {P + "I_CHUNK": "16"}, "id": "x"}
        capsys.readouterr()
        for residual in ([], ["--residual"]):
            B.main(["--worker", json.dumps(cfg), "--device", "cpu", "--no-preamble"] + args + residual)
        rows = [json.loads(ln[len(B.PREFIX):]) for ln in capsys.readouterr().out.splitlines()
                if ln.startswith(B.PREFIX)]
        assert len(rows) == 8
        for r in rows:
            assert "error" not in r, r
            assert r["ms_p10"] <= r["ms_median"] <= r["ms_p90"] and r["knob_mismatch"] == {}
            assert r["effective"]["i_chunk"] == 16 and r["effective"]["k24_dge"] == "none"
            assert r["effective"]["layout"] == ("v1" if r["node"] == "start" else "v2")
            assert r["effective"]["kernel_calls"] == r["N"] // 16
            assert 0 < r["rel_l2"] < 0.05 and r["rel_l2_real"] < 0.05    # bf16 module vs fp32 stock
        assert all(c["batch"] == 4 * 16 for c in emu.calls)
        assert "random" in rows[0]["weights"] and torch.load(os.path.join(rdir, "ref_start_N16.pt")).dtype == \
            torch.float32
    finally:
        monkeypatch.delenv(P + "I_CHUNK")
        importlib.reload(K)


def _fake_profile_spawn(calls, ntff=True):
    """A worker that 'captures': writes neff_<id>.neff + <id>_instid_0_vnc_0.ntff into its inspect directory."""
    def fake_spawn(cmd, env, log_path, timeout, echo):
        calls.append((cmd, env))
        if "--make-ref" in cmd:
            return 0, []
        d = env["NEURON_RT_INSPECT_OUTPUT_DIR"]
        sub = os.path.join(d, "i-0abc_pid_42")
        os.makedirs(sub, exist_ok=True)
        open(os.path.join(sub, "neff_123.neff"), "wb").close()
        if ntff:
            open(os.path.join(sub, "123_instid_0_vnc_0.ntff"), "wb").close()
            open(os.path.join(sub, "999_instid_0_vnc_0.ntff"), "wb").close()     # no NEFF next to it
        cfg = json.loads(cmd[cmd.index("--worker") + 1])
        n, nd = int(cmd[cmd.index("--n") + 1]), cmd[cmd.index("--nodes") + 1]
        return 0, [{"config": cfg["name"], "N": n, "node": nd, "ms_median": 50.0, "ms_min": 49.0, "rel_l2": 0.02}]
    return fake_spawn


def test_profile_phase_with_faked_capture(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(B, "_spawn", _fake_profile_spawn(calls))
    exp = tmp_path / "neuron-explorer"
    exp.write_text('#!/bin/sh\necho "summary of $3"\n')
    exp.chmod(0o755)
    root = tmp_path / "prof"
    argv = ["--phase", "profile", "--n", "416", "960", "--reps", "2", "--warmup", "1", "--out", str(tmp_path / "k.jsonl"),
            "--profile-root", str(root), "--explorer", str(exp), "--config", "rt:K24_ROWMAX=scalar",
            "--cache-root", str(tmp_path / "cache")]
    assert B.main(argv) == 0
    workers = [(json.loads(c[c.index("--worker") + 1]), c, e) for c, e in calls if "--worker" in c]
    # default + the --config extra (never the sweep matrix), one worker per (config, N, node)
    assert sorted({w[0]["name"] for w in workers}) == ["default", "rt"]
    assert len(workers) == 2 * 2 * len(B.NODES)
    for cfg, cmd, env in workers:
        assert env["NEURON_RT_INSPECT_ENABLE"] == "1" and env["NEURON_RT_INSPECT_DEVICE_PROFILE"] == "session"
        n, nd = cmd[cmd.index("--n") + 1], cmd[cmd.index("--nodes") + 1]
        assert cmd[cmd.index("--n") + 2].startswith("--") and cmd[cmd.index("--nodes") + 2].startswith("--")
        assert env["NEURON_RT_INSPECT_OUTPUT_DIR"] == str(root / cfg["id"] / f"n{n}-{nd}")
        assert {k: v for k, v in env.items() if k in B.MODULE_ENVS} == cfg["env"]
        assert "NKI_DEBUG_INFO" not in env
    rows = [json.loads(ln) for ln in open(root / "profile.jsonl")]
    assert len(rows) == 8 and all(r["bench"] == "k24-profile" and not r.get("error") for r in rows)
    r = rows[0]
    assert (r["neffs"], r["ntffs"], r["unpaired_ntff"], r["explorer_rc"]) == (1, 2, ["999"], 0)
    assert open(r["summary"]).read().strip() == f"summary of {r['dir']}"
    assert r["timing_profiled"] == {"ms_median": 50.0, "ms_min": 49.0, "rel_l2": 0.02}
    # a re-run refuses to mix traces into a non-empty directory; --resume skips what is captured
    with pytest.raises(SystemExit, match="not empty"):
        B.main(argv)
    calls.clear()
    assert B.main(argv + ["--resume"]) == 0
    assert not [c for c, _ in calls if "--worker" in c]


def test_profile_phase_without_ntff_fails(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(B, "_spawn", _fake_profile_spawn(calls, ntff=False))
    argv = ["--phase", "profile", "--n", "416", "--nodes", "start", "--out", str(tmp_path / "k.jsonl"),
            "--profile-root", str(tmp_path / "prof"), "--explorer", "no-such-explorer-binary", "--nki-debug-info",
            "--cache-root", str(tmp_path / "cache")]
    assert B.main(argv) == 1
    (_, env), = [(c, e) for c, e in calls if "--worker" in c]
    assert env["NKI_DEBUG_INFO"] == "True"
    (row,) = [json.loads(ln) for ln in open(tmp_path / "prof" / "profile.jsonl")]
    assert row["ntffs"] == 0 and "session" in row["error"] and "summary" not in row


def test_profile_pairs(tmp_path):
    for f in ("a/neff_7.neff", "a/7_instid_0_vnc_0.ntff", "a/7_instid_0_vnc_1.ntff", "b/8_instid_0_vnc_0.ntff",
              "b/other.json"):
        p = tmp_path / f
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"")
    got = B.profile_pairs(str(tmp_path))
    assert set(got) == {"7", "8"} and got["7"]["neff"].endswith("neff_7.neff") and len(got["7"]["ntff"]) == 2
    assert got["8"] == {"neff": None, "ntff": [str(tmp_path / "b" / "8_instid_0_vnc_0.ntff")]}
