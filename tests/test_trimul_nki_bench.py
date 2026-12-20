"""scripts/trimul_nki_bench.py plumbing, CPU only (no Neuron SDK): --rstd reaches the kernels' install (the env var
BOLTZ_NEURON_TRIMUL_NKI_RSTD is not read by the bench), --no-chain drops the trimul pair-chain error, so a bench or
device-profile run executes only the --graphs graphs (tutorial #80: window 13's glue bench and graph profiles)."""
import argparse
import importlib.util
import os
import subprocess

import pytest

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "trimul_nki_bench.py")
spec = importlib.util.spec_from_file_location("trimul_nki_bench", SCRIPT)
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)


def _args(**kw):
    a = dict(phase="bench", modes=["nki_fused"], n=[32], graphs=["noseq"], pad=3, layer=0, reps=1, warmup=0, seed=0,
             tail="stock", rstd="act", no_chain=False, timeout=60, workdir=None, out=None, no_preamble=True,
             device="cpu", worker=False, mode="stock", kernels=["trimul"], strict=False)
    a.update(kw)
    return argparse.Namespace(**a)


def test_spawn_passes_rstd_and_no_chain(monkeypatch, tmp_path):
    seen = []

    def fake_run(cmd, env=None, **kw):
        seen.append((cmd, env))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=None)

    monkeypatch.setattr(B.subprocess, "run", fake_run)
    monkeypatch.setenv("BOLTZ_NEURON_TRIMUL_NKI_RSTD", "gps")
    B.phase_spawn(_args(rstd="gps", no_chain=True, workdir=str(tmp_path)))
    (cmd, env), = seen
    assert cmd[cmd.index("--rstd") + 1] == "gps" and "--no-chain" in cmd
    assert "BOLTZ_NEURON_TRIMUL_NKI_RSTD" not in env          # only --rstd says it
    seen.clear()
    B.phase_spawn(_args(workdir=str(tmp_path)))
    (cmd, _), = seen
    assert cmd[cmd.index("--rstd") + 1] == "act" and "--no-chain" not in cmd


def test_worker_rstd_reaches_install(monkeypatch):
    pytest.importorskip("boltz.model.layers.pairformer")
    from boltz_neuron import sp_trimul_nki as T

    class Stop(Exception):
        pass

    got = {}

    def fake_install(**kw):
        got.update(kw)
        raise Stop

    monkeypatch.setattr(T, "install", fake_install)
    with pytest.raises(Stop):
        B.worker(_args(worker=True, mode="nki_fused", rstd="gps"))
    assert got == {"mid": "fused", "tail": "stock", "rstd": "gps"}


@pytest.mark.parametrize("no_chain", [False, True])
def test_bench_cpu_no_chain(no_chain, monkeypatch):
    pytest.importorskip("boltz.model.layers.pairformer")
    monkeypatch.setattr(B, "CKPT", "/nonexistent/boltz2_conf.ckpt")      # random weights: no 2 GB load
    rows = []
    monkeypatch.setattr(B, "emit", lambda row, out=None: rows.append(row))
    B.worker(_args(worker=True, mode="stock", graphs=["noseq"], no_chain=no_chain))
    graphs = [r["graph"] for r in rows]
    assert graphs.count("noseq") == 1 and all("error" not in r for r in rows), rows
    assert ("pair_chain_error" in graphs) is (not no_chain)
