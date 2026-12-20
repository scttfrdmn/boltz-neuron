"""boltz_neuron/nki_strict.py (tutorial #79, plan step 2): the strict NKI rules on toy kernels, then trace() and lint()
on the v2 and K-62 kernels. The v2 norm=pe block must be flagged; the device-good paths must not be."""
import os
import textwrap

import numpy as np
import pytest

from boltz_neuron import nki_strict as S

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(HERE, "boltz_neuron", "k24v2_kernel.py")
K62 = os.path.join(HERE, "boltz_neuron", "k62_tri_attn_kernel.py")


def line_of(path, needle, after=None):
    """1-based line of the first `needle` (after the first `after` line, if given)."""
    lines = open(path).read().splitlines()
    start = next(i for i, ln in enumerate(lines) if after in ln) if after else 0
    return next(i + 1 for i, ln in enumerate(lines) if i >= start and needle in ln)


def test_rule_functions():
    st = np.zeros((4, 8), np.int8)
    assert S.check_matmul(st, True)[0] == "R2a"
    assert S.check_matmul(st, None) is None and S.check_matmul(st, None, strict=True)[0] == "R2c"
    assert S.check_matmul(st, False) is None
    st[...] = 1
    assert S.check_matmul(st, True) is None and S.check_matmul(st, None)[0] == "R2b"
    st[0, 0] = 2
    assert "value-initialised" in S.check_matmul(st, True)[1]
    assert [r for r, _ in S.check_transpose("float32", 33)] == ["R3a", "R3b"]
    assert S.check_transpose("bfloat16", 64) == [] and S.check_transpose("bfloat16", 96)[0][0] == "R3b"
    assert S.check_psum_dst(0, 2048) == [] and S.check_psum_dst(132, 264)[0][0] == "R4"
    assert "cross" in S.check_psum_dst(1024, 3072)[1][1] and "cross" in S.check_psum_dst(0, 4096)[0][1]
    assert S.check_psum_read(np.zeros(3, np.int8))[0] == "R1" and S.check_psum_read(np.ones(3, np.int8)) is None
    # numpy semantics: accumulating onto a poisoned tile is NaN; an unspecified accumulate is refused
    p = S.poison(np.zeros((2, 2), np.float32))
    a = np.ones((3, 2), np.float32)
    assert np.isnan(S.matmul_np(p.copy(), a, a, accumulate=True)).all()
    assert (S.matmul_np(p.copy(), a, a, accumulate=False) == 3).all()
    with pytest.raises(S.StrictError):
        S.matmul_np(p, a, a, accumulate=None)


TOY = '''
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def toy(x, case="good"):
    a = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=a, src=x)
    out = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.shared_hbm)
    ps = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
    sb = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
    if case == "good":
        nisa.nc_matmul(ps[:, 0:128], a, a, accumulate=False)
        nisa.nc_matmul(ps[:, 0:128], a, a, accumulate=True)
    elif case == "acc_fresh":
        nisa.nc_matmul(ps[:, 0:128], a, a, accumulate=True)
    elif case == "acc_memset":
        nisa.memset(ps[:, 0:128], value=0.0)
        nisa.nc_matmul(ps[:, 0:128], a, a, accumulate=True)
    elif case == "rotated":
        bufs = [nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum) for _ in range(2)]
        for i in range(4):
            nisa.nc_matmul(bufs[i % 2][:, 0:128], a, a)
            nisa.tensor_copy(dst=sb[:, 0:128], src=bufs[i % 2][:, 0:128])
        ps = bufs[0]
    elif case == "fresh_default":
        for i in range(2):
            t = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(t[:, 0:128], a, a)
            nisa.tensor_copy(dst=sb[:, 0:128], src=t[:, 0:128])
        ps = t
    elif case == "t32":
        f = nl.ndarray((33, 128), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(f, value=1.0)
        i32 = nl.shared_identity_matrix(128, dtype=nl.float32)
        tp = nl.ndarray((128, 4, 33), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(tp[:, 1, :], f, i32[0:33, 0:33], is_transpose=True)
        nisa.tensor_copy(dst=sb[:, 0:33], src=tp[:, 1, :])
        nisa.nc_matmul(ps[:, 0:128], a, a, accumulate=False)
    elif case == "tbf16":
        tp = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=tp[0:128, 0:64], data=a[0:64, 0:128])
        nisa.nc_transpose(dst=tp[0:128, 0:96], data=a[0:96, 0:128])
        nisa.nc_matmul(ps[:, 0:128], a, a, accumulate=False)
    elif case == "cross":
        big = nl.ndarray((128, 1024), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(big[:, 256:768], a, a, accumulate=False)
        nisa.nc_matmul(ps[:, 0:128], a, a, accumulate=False)
    elif case == "read_unwritten":
        nisa.nc_matmul(ps[:, 0:128], a, a, accumulate=False)
        nisa.tensor_copy(dst=sb[:, 0:256], src=ps[:, 0:256])
    nisa.tensor_copy(dst=sb[:, 0:128], src=ps[:, 0:128])
    nisa.dma_copy(dst=out[:, 0:128], src=sb[:, 0:128])
    return out
'''


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    p = tmp_path_factory.mktemp("k") / "toy_kernel.py"
    p.write_text(textwrap.dedent(TOY))
    return str(p)


@pytest.mark.parametrize("case,strict,rules", [
    ("good", True, set()), ("acc_fresh", False, {"R2a", "R1"}), ("acc_memset", False, {"R2a"}),
    ("rotated", False, {"R2b"}), ("rotated", True, {"R2b", "R2c"}), ("fresh_default", False, set()),
    ("fresh_default", True, {"R2c"}), ("t32", False, {"R3a", "R3b", "R4"}), ("tbf16", False, {"R3b"}),
    ("cross", False, {"R4"}), ("read_unwritten", False, {"R1"})])
def test_toy_kernels(toy, case, strict, rules):
    tr = S.trace(toy, "toy", [S.hbm((128, 128))], {"case": case}, strict=strict)
    assert {f.rule for f in tr.report()} == rules, S.format_trace(tr)


def test_toy_no_nki_leak(toy):
    import sys
    S.trace(toy, "toy", [S.hbm((128, 128))])
    assert "nki" not in sys.modules or getattr(sys.modules["nki"], "__file__", None) is not None


@pytest.mark.parametrize("J", [416, 960])
def test_trace_v2_flags_the_norm_block(J):
    ln = line_of(V2, "is_transpose=True")
    tr = S.trace_k24v2(J)
    got = {(f.rule, f.lines[0]) for f in tr.report()}
    assert got == {("R2b", ln), ("R3a", ln), ("R3b", ln), ("R4", ln)}, S.format_trace(tr)
    assert S.trace_k24v2(J, norm="dve").report() == []          # the norm=dve path is correct on the device


@pytest.mark.parametrize("J", [416, 960])
def test_trace_k62(J):
    assert S.trace_k62("tri_attn_shift", J).report() == []      # device-good
    strict = S.trace_k62("tri_attn_shift", J, strict=True).report()
    assert {f.rule for f in strict} == {"R2c"}
    assert strict[0].lines[0] == line_of(K62, "nisa.nc_matmul(", after="def tri_attn_shift")   # the QK matmul
    assert S.trace_k62("tri_attn_packed", J, pt="dman").report() == []
    assert S.trace_k62("tri_attn_packed_v2", J).report() == []
    assert {f.rule for f in S.trace_k62("tri_attn_packed", J, pt="pe").report()} == {"R4"}


def test_lint_v2_and_k62():
    ln = line_of(V2, "is_transpose=True")
    v2 = [(f.rule, f.line) for f in S.lint(V2, {"D": 32}) if f.severity == "warn"]
    assert sorted(v2) == [("L1", ln), ("L2", ln), ("L3", ln), ("L4", ln)]
    k62 = S.lint(K62, {"D": 32})
    warn = sorted((f.rule, f.line) for f in k62 if f.severity == "warn")
    tp_lines = [i + 1 for i, s in enumerate(open(K62).read().splitlines()) if "nisa.nc_transpose(dst=tp[" in s]
    assert warn == [("L4", n) for n in tp_lines]                 # pt=mix / pt=pe only (not the device default)
    info_l1 = [f for f in k62 if f.rule == "L1"]
    assert len(info_l1) == 1 and info_l1[0].severity == "info" and info_l1[0].func == "tri_attn_shift"


def test_stand_in_rejects_keywords_nki_rejects():
    """The stand-in's nisa calls take only nki 0.8's keyword arguments (scalar_tensor_tensor has no engine=)."""
    _, nl, nisa = S._make_fake()
    t = S.Tile((128, 4), S._DTYPES["float32"], "sbuf", "t", written=True)
    tr = S.Trace("x", strict=True, nprog=1)
    S._T["tr"] = tr
    try:
        nisa.scalar_tensor_tensor(dst=t, data=t, op0=nl.multiply, operand0=1.0, op1=nl.multiply, operand1=t)
        with pytest.raises(TypeError, match="engine"):
            nisa.scalar_tensor_tensor(dst=t, data=t, op0=nl.multiply, operand0=1.0, op1=nl.multiply, operand1=t,
                                      engine=nisa.vector_engine)
        with pytest.raises(TypeError, match="engine"):
            nisa.reciprocal(dst=t, data=t, engine=nisa.vector_engine)
        nisa.tensor_scalar(dst=t, data=t, op0=nl.add, operand0=1.0, engine=nisa.vector_engine)
    finally:
        S._T["tr"] = None
