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
    for name, default in ENV_GET.findall(tri):           # read by k24_tri_attn: defaults are the effective ones
        if name == "BOLTZ_NEURON_STOCK_ABOVE_N":          # K-54 size switch: the bench pins it to 0
            continue
        assert name in B.BY_ENV, name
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
    mentioned = set(re.findall(r"BOLTZ_NEURON_K24_[A-Z_]*[A-Z]", tri + cte))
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
        assert {k: v for k, v in env.items() if k.startswith(P)} == cfg["env"]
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
