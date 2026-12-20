"""Strict NKI semantics for CPU checks (tutorial #79, plan step 2): what the NKI simulator idealises.

The NKI CPU simulator (nki.simulate) passed the v2 kernel whose V2_NORM=pe path is wrong on trn2. It treats PSUM as
ordinary zeroed memory, ignores the accumulate flag's hardware state, and runs is_transpose as `stationary.T @ I` for
any dtype and partition count. This module states the stricter semantics as functions, and applies them three ways:

  * rule functions (check_matmul, check_transpose, check_psum_dst, check_psum_read), poison() and matmul_np().
    These are the pieces a wrapper around the real simulator needs (plan step 3, where nki is installed).
  * trace(): runs a kernel's Python on CPU against a stand-in `nki` (no nki install, no numerics). Every
    instruction's operands are resolved to (buffer, dtype, partitions, byte range), and per-element PSUM / SBUF
    state is tracked, so the rules fire with exact shapes at J = 416 / 960.
  * lint(): an AST pass over a kernel file, for what has to be checked statically.
  * SimStrict: a context manager that wraps nki.isa for one nki.simulate run on a host with nki 0.8 (plan step 3),
    so the rules (plus R6, PSUM aliasing between tiles at one address) hold on the simulator's real numerics.

Rules. "doc" means the rule comes from the nki 0.8 docs as quoted in this repo's kernels. "evidence" means it rests on
device results. "hypothesis" means it is unconfirmed and may be relaxed when a device micro-test says so (device
window step 1).
  R1  PSUM poisoning (doc-implied: nl.ndarray does not initialise, nl.zeros does; the simulator zero-fills). A PSUM
      tile is NaN-filled (poison) or tracked as unwritten, and an engine read of unwritten PSUM is an error.
  R2  accumulate (doc + evidence + hypothesis). nc_matmul's docstring, quoted in k24v2_kernel.py: "The first matmul
      targeting a PSUM location must use this overwrite mode [accumulate=False]", and "On NeuronCore-v3, matmul
      accumulating into a PSUM location that was value-initialized by a non-matmul instruction (e.g., memset,
      tensor_copy) is not supported".
        R2a accumulate=True onto a region that was never written, or that was written by a non-matmul
            instruction: error (doc).
        R2b accumulate unspecified (None) on a region already written, such as a rotated / reused PSUM buffer: error,
            because the default may accumulate onto stale values (hypothesis: v2 hypothesis 2, the norm block's
            rotated t_ps).
        R2c accumulate unspecified on a region never written since its nl.ndarray allocation (a fresh logical tile):
            error in strict=True mode, allowed by default (evidence: K-62 tri_attn_shift's QK matmuls rely on the
            default and are correct on the device; tutorial #79, 12-16).
  R3  transposes (hypothesis: v2 hypothesis 1, "the hardware transposes on the 32 / 64 / 128 tile grid").
        R3a an nc_matmul(is_transpose=True) / nc_transpose input must be bf16 / fp16 / fp8. fp32 is flagged. v2's
            docstring calls fp32 PE transposes bit-exact on v3, but that was seen in the simulator only.
        R3b the input's partition count must be 32, 64 or 128. v2 transposes a 33-row fp32 stationary, the
            denominator row, at k24v2_kernel.py l.284.
  R4  PSUM destinations (hypothesis: v2 hypothesis 3). A matmul / transpose destination must start at a 2 KiB bank
      boundary of its tile, and each tile is assumed to start on a bank. It must not cross a bank (doc-implied: one
      bank = 512 fp32 columns = the moving free size, k62_tri_attn_kernel._MM). v2's t_ps[:n, ci, :] starts at
      132 * ci bytes.
  R5  tiling (doc: nc_matmul tile_size / tile_position, as k24v2_kernel._tile uses them): tile_size entries in
      {32, 64, 128}, tile_position a multiple of tile_size, and the stationary partitions within tile_size[0].
  R7  DMAs (doc: nisa.dma_copy): source and destination element counts must match, and engine= needs
      dge_mode=hwdge. HBM access patterns (tensor.ap) are resolved to their element sets; out of bounds raises.
  W1  read of unwritten SBUF: a warning, not an error. Kernels may read padding they later ignore.
lint() codes: L1 = nc_matmul without accumulate=. It is a warning when the destination is allocated outside every
enclosing loop (R2b), info when allocated inside one (R2c). L2 = R3a, L3 = R3b, L4 = R4 (free-dim offset stride not
a multiple of 2 KiB). Operands lint cannot resolve statically are reported as info and left to trace().

Status (tests/test_nki_strict.py). v2 norm=pe: trace and lint flag exactly the norm block's is_transpose matmul
(R2b, R3a, R3b, R4), and the norm=dve path, which is correct on the device, is clean. K-62: the device-good paths
(tri_attn_packed pt=dman, tri_attn_shift) are clean. tri_attn_shift's QK matmul is R2c, flagged only in strict
mode. pt=pe / pt=mix write PE transposes at 256 / 512-byte PSUM offsets (R4); those paths are not validated on
the device.
"""
import ast
import importlib.util
import math
import os
import sys
import types
from dataclasses import dataclass, field

import numpy as np

BANK = 2048                 # bytes per partition per PSUM bank
TRANSPOSE_P = (32, 64, 128)
TRANSPOSE_DT = ("bfloat16", "float16", "float8_e4m3", "float8_e5m2", "float8e4", "float8e5")


class StrictError(AssertionError):
    pass


# ---------------------------------------------------------------- rule functions


def poison(a):
    """R1: NaN-fill a (numpy) PSUM tile, as allocated; returns it."""
    a[...] = np.nan
    return a


def matmul_np(dst, stationary, moving, accumulate):
    """numpy nc_matmul semantics on a poisoned PSUM tile: dst = stationary^T @ moving (accumulate=False) or
    dst += ... (True). accumulate=None raises (strict: the caller must choose)."""
    if accumulate is None:
        raise StrictError("R2: nc_matmul accumulate unspecified")
    r = stationary.astype(np.float32).T @ moving.astype(np.float32)
    if accumulate:
        dst += r
    else:
        dst[...] = r
    return dst


def check_matmul(state, accumulate, strict=False):
    """R2 on the destination region's state (numpy int8: 0 unwritten, 1 matmul-written, 2 written by another
    engine). Returns (rule, message) or None."""
    unw, val = bool((state == 0).any()), bool((state == 2).any())
    if accumulate is True:
        if unw:
            return "R2a", "accumulate=True onto unwritten (NaN-poisoned) PSUM"
        if val:
            return "R2a", "accumulate=True onto PSUM value-initialised by a non-matmul instruction (UB on NC-v3)"
        return None
    if accumulate is None:
        if bool((state != 0).any()):
            return "R2b", "accumulate unspecified on previously written PSUM (rotated buffer?): may accumulate"
        if strict:
            return "R2c", "accumulate unspecified on fresh PSUM (allowed unless strict: K-62 v3 device evidence)"
    return None


def check_transpose(dtype_name, partitions):
    """R3 on a transpose input. Returns a list of (rule, message)."""
    out = []
    if dtype_name not in TRANSPOSE_DT:
        out.append(("R3a", f"PE transpose of {dtype_name} (only bf16/fp16/fp8 assumed safe)"))
    if partitions not in TRANSPOSE_P:
        out.append(("R3b", f"PE transpose input has {partitions} partitions (not 32/64/128)"))
    return out


def check_psum_dst(byte_lo, byte_hi):
    """R4 on a PSUM destination's byte range [lo, hi) within its tile's partition row."""
    out = []
    if byte_lo % BANK:
        out.append(("R4", f"PSUM destination at byte offset {byte_lo} (not 2 KiB-bank aligned)"))
    if byte_hi > byte_lo and byte_lo // BANK != (byte_hi - 1) // BANK:
        out.append(("R4", f"PSUM destination bytes [{byte_lo}, {byte_hi}) cross a 2 KiB bank"))
    return out


def check_psum_read(state):
    """R1: an engine read of PSUM must see only written elements."""
    if bool((state == 0).any()):
        return "R1", "read of unwritten (NaN-poisoned) PSUM"
    return None


# ---------------------------------------------------------------- trace: a stand-in nki


@dataclass(frozen=True)
class DType:
    name: str
    bytes: int


_DTYPES = {n: DType(n, b) for n, b in (("bfloat16", 2), ("float16", 2), ("float32", 4), ("float8_e4m3", 1),
                                        ("float8_e5m2", 1), ("int32", 4), ("int8", 1), ("uint8", 1),
                                        ("int16", 2), ("uint16", 2), ("uint32", 4))}


def _norm_idx(idx, shape):
    if not isinstance(idx, tuple):
        idx = (idx,)
    out = []
    for i in idx:
        if isinstance(i, slice):
            out.append(i)
        elif isinstance(i, (int, np.integer)):
            out.append(int(i))
        else:
            raise TypeError(f"nki_strict: unsupported index {i!r}")
    out += [slice(None)] * (len(shape) - len(out))
    assert len(out) == len(shape), (idx, shape)
    return tuple(out)


class Tile:
    """One allocation: shape (partition dim first), dtype, buffer, per-element state."""

    def __init__(self, shape, dtype, buffer, name="", line=None, written=False):
        self.shape = tuple(int(s) for s in shape)
        self.dtype = dtype
        self.buffer = buffer
        self.name = name
        self.line = line
        self.state = np.full(self.shape, 2 if written else 0, np.int8)
        self._elems = None

    def elems(self):
        if self._elems is None:
            self._elems = np.arange(int(np.prod(self.shape[1:], dtype=np.int64))).reshape(self.shape[1:])
        return self._elems

    def __getitem__(self, idx):
        return View(self, _norm_idx(idx, self.shape))

    def view(self):
        return View(self, _norm_idx((), self.shape))

    def expand_dim(self, dim):
        return self.view().expand_dim(dim)

    def broadcast(self, dim, size):
        return self.view().broadcast(dim, size)

    def permute(self, dims):
        return self.view().permute(dims)

    def ap(self, pattern, offset=0):
        """nki's explicit access pattern: [[stride, num], ...] over the tile's flat elements (the first pair is the
        partition dim), offset in elements. HBM tensors only here; an out-of-bounds pattern raises."""
        if self.buffer != "hbm":
            raise TypeError("nki_strict: .ap() is supported on HBM tensors only")
        off = np.asarray(int(offset), np.int64)
        for st, n in pattern:
            off = np.add.outer(off, int(st) * np.arange(int(n), dtype=np.int64))
        if off.size and (int(off.min()) < 0 or int(off.max()) >= int(np.prod(self.shape))):
            raise StrictError(f"nki_strict: access pattern {pattern} offset {offset} outside {self.name}{self.shape}")
        return APView(self, np.unravel_index(off, self.shape), off.shape)


class View:
    def __init__(self, tile, idx, post=()):
        self.tile, self.idx = tile, idx
        self.dtype = tile.dtype
        self.post = tuple(post)      # expand_dim / broadcast / permute (shape only: the element set is unchanged)

    @property
    def shape(self):
        s = self.tile.state[self.idx]
        for t in self.post:
            if t[0] == "expand":
                s = np.expand_dims(s, t[1])
            elif t[0] == "bcast":
                assert t[1] > 0 and s.shape[t[1]] == 1, ("broadcast of a non-1 or partition dim", t, s.shape)
                s = np.broadcast_to(s, s.shape[:t[1]] + (t[2],) + s.shape[t[1] + 1:])
            else:
                assert t[1][0] == 0, ("permute moves the partition dim", t)
                s = np.transpose(s, t[1])
        return s.shape

    def _with(self, t):
        return View(self.tile, self.idx, self.post + (t,))

    def expand_dim(self, dim):
        assert dim > 0
        return self._with(("expand", dim))

    def broadcast(self, dim, size):
        return self._with(("bcast", dim, size))

    def permute(self, dims):
        return self._with(("perm", tuple(dims)))

    def partitions(self):
        i0 = self.idx[0]
        return 1 if isinstance(i0, int) else len(range(*i0.indices(self.tile.shape[0])))

    def byte_range(self):
        e = self.tile.elems()[self.idx[1:]]
        if e.size == 0:
            return 0, 0
        b = self.tile.dtype.bytes
        return int(e.min()) * b, (int(e.max()) + 1) * b

    def region(self):
        return self.tile.state[self.idx]

    def __getitem__(self, idx):
        """A basic slice of a basic view (no expand / broadcast / permute): composed into one tile index."""
        if self.post:
            raise TypeError("nki_strict: slicing a transformed view is not supported")
        kept = [d for d, i in enumerate(self.idx) if isinstance(i, slice)]
        new = _norm_idx(idx, self.shape)
        out = list(self.idx)
        for d, j in zip(kept, new):
            base = range(*self.idx[d].indices(self.tile.shape[d]))
            if isinstance(j, int):
                out[d] = base[j]
            else:
                sub = base[j]
                assert sub.step == 1 or len(sub) <= 1, "nki_strict: strided view slices are not supported"
                out[d] = slice(sub.start, sub.start + len(sub)) if len(sub) else slice(0, 0)
        return View(self.tile, tuple(out))


class APView(View):
    """Tile.ap(): the element set as a fancy index (shape = the pattern's counts); no further slicing."""

    def __init__(self, tile, idx, shape):
        super().__init__(tile, idx)
        self._shape = tuple(shape)

    @property
    def shape(self):
        return self._shape

    def partitions(self):
        return self._shape[0] if self._shape else 1

    def byte_range(self):
        raise TypeError("nki_strict: byte_range of an HBM access pattern")

    def __getitem__(self, idx):
        raise TypeError("nki_strict: slicing an access pattern is not supported")

    def _with(self, t):
        raise TypeError("nki_strict: expand / broadcast / permute of an access pattern is not supported")


def _v(x):
    if isinstance(x, Tile):
        return x.view()
    return x if isinstance(x, View) else None


@dataclass
class Finding:
    rule: str
    msg: str
    lines: tuple
    op: str
    count: int = 1
    detail: str = ""


@dataclass
class Trace:
    path: str
    strict: bool = False
    findings: dict = field(default_factory=dict)
    nins: int = 0
    pid: int = 0
    nprog: int = 1
    ops: dict = field(default_factory=dict)

    def lines(self):
        f, out = sys._getframe(2), []
        while f is not None:
            if os.path.abspath(f.f_code.co_filename) == self.path:
                out.append(f.f_lineno)
            f = f.f_back
        return tuple(out[:3])

    def flag(self, rule, msg, op, detail=""):
        ln = self.lines()
        key = (rule, ln[:1], msg.split(" (")[0] if rule != "R4" else msg.split(" at")[0])
        if key in self.findings:
            self.findings[key].count += 1
        else:
            self.findings[key] = Finding(rule, msg, ln, op, 1, detail)

    def report(self, rules=None):
        fs = sorted(self.findings.values(), key=lambda f: (f.rule, f.lines))
        return [f for f in fs if rules is None or f.rule in rules]


_T = {"tr": None}


def _read(op, *xs):
    tr = _T["tr"]
    for x in xs:
        v = _v(x)
        if v is None or v.tile.buffer == "hbm":
            continue
        st = v.region()
        if v.tile.buffer == "psum":
            r = check_psum_read(st)
            if r:
                tr.flag(*r, op, f"{v.tile.name}{v.shape}")
        elif bool((st == 0).any()):
            tr.flag("W1", "read of unwritten SBUF", op, f"{v.tile.name}{v.shape}")


def _write(op, *xs, code=2):
    tr = _T["tr"]
    for x in xs:
        v = _v(x)
        if v is None:
            continue
        v.tile.state[v.idx] = code


def _mm_dst(op, dst):
    tr = _T["tr"]
    v = _v(dst)
    if v.tile.buffer != "psum":
        tr.flag("R2a", f"{op} destination is not PSUM ({v.tile.buffer})", op)
        return v
    for r in check_psum_dst(*v.byte_range()):
        tr.flag(*r, op, f"{v.tile.name}{v.tile.shape} {v.tile.dtype.name}")
    return v


def _transpose_in(op, x):
    v = _v(x)
    for r in check_transpose(v.dtype.name, v.partitions()):
        _T["tr"].flag(*r, op, f"{v.tile.name}{v.shape}")


# Keyword arguments of the nki.isa calls the stand-in knows, from nki 0.8.0 (SDK 2.34) inspect.signature. A keyword
# outside the set raises TypeError, as the real call does (gate_mul="dve" first passed scalar_tensor_tensor(engine=),
# which nki 0.8 rejects: the instruction is Vector-engine only).
REAL_KW = {
    "dma_copy": {"dst", "src", "priority", "oob_mode", "dge_mode", "engine", "name", "dma_engines"},
    "dma_transpose": {"dst", "src", "axes", "priority", "dge_mode", "oob_mode", "name"},
    "tensor_copy": {"dst", "src", "engine", "name"},
    "memset": {"dst", "value", "engine", "name"},
    "tensor_scalar": {"dst", "data", "op0", "operand0", "reverse0", "op1", "operand1", "reverse1", "engine", "name"},
    "tensor_tensor": {"dst", "data1", "data2", "op", "engine", "name"},
    "scalar_tensor_tensor": {"dst", "data", "op0", "operand0", "op1", "operand1", "reverse0", "reverse1", "reduce_cmd",
                             "reduce_op", "reduce_res", "name"},
    "tensor_scalar_reduce": {"dst", "data", "op0", "operand0", "reduce_op", "reduce_res", "reverse0", "reduce_cmd",
                             "reduce_init", "reduce_res_negate", "name"},
    "tensor_reduce": {"dst", "op", "data", "axis", "negate", "keepdims", "name", "engine"},
    "activation": {"dst", "op", "data", "bias", "scale", "reduce_op", "reduce_res", "reduce_cmd", "engine", "name"},
    "reciprocal": {"dst", "data", "name"},
    "nc_stream_shuffle": {"dst", "src", "shuffle_mask", "name"},
    "iota": {"dst", "pattern", "offset", "channel_multiplier", "name"},
    "tensor_partition_reduce": {"dst", "op", "data", "name"},
    "nc_matmul": {"dst", "stationary", "moving", "is_stationary_onezero", "is_moving_onezero", "is_transpose",
                  "accumulate", "tile_position", "tile_size", "perf_mode", "name"},
    "nc_transpose": {"dst", "data", "engine", "name"},
}


def _check_kw(op, kw):
    bad = sorted(set(kw) - REAL_KW.get(op.split("(")[0], set(kw)))
    if bad:
        raise TypeError(f"{op}() got unexpected keyword argument(s) {bad} (nki 0.8 signature)")


class _Names:
    """Attribute namespace returning a constant per name (ops, engines, dge modes, reduce commands)."""

    def __init__(self, prefix):
        self._p = prefix

    def __getattr__(self, n):
        if n.startswith("__"):
            raise AttributeError(n)
        return f"{self._p}.{n}"


def _make_fake():
    nki = types.ModuleType("nki")
    nl = types.ModuleType("nki.language")
    nisa = types.ModuleType("nki.isa")
    nki.language, nki.isa = nl, nisa
    nki.jit = lambda f=None, **kw: f if f is not None else (lambda g: g)
    for n, d in _DTYPES.items():
        setattr(nl, n, d)
    nl.float8_e4m3fn = _DTYPES["float8_e4m3"]
    for b in ("sbuf", "psum", "shared_hbm", "hbm", "private_hbm"):
        setattr(nl, b, b)
    ops = _Names("nl")
    for n in ("add", "subtract", "multiply", "divide", "maximum", "minimum", "exp", "copy", "log", "tanh",
              "sigmoid", "rsqrt", "sqrt", "reciprocal", "abs", "negative", "power", "square", "gelu", "silu"):
        setattr(nl, n, ops.__getattr__(n))
    nl.tile_size = types.SimpleNamespace(pmax=128, psum_fmax=512, gemm_stationary_fmax=128, gemm_moving_fmax=512)

    def ndarray(shape, dtype, buffer="sbuf", name="", **kw):
        tr = _T["tr"]
        ln = tr.lines() if tr else ()
        buf = "hbm" if "hbm" in str(buffer) else str(buffer)
        return Tile(shape, dtype, buf, name or f"{buf}@{ln[:1]}", ln)

    nl.ndarray = ndarray
    nl.zeros = lambda shape, dtype, buffer="sbuf", **kw: _written(ndarray(shape, dtype, buffer))
    nl.shared_identity_matrix = lambda n, dtype=_DTYPES["bfloat16"], **kw: _written(ndarray((n, n), dtype, "sbuf",
                                                                                            "identity"))
    nl.program_ndim = lambda: 0 if _T["tr"].nprog == 1 else 1
    nl.num_programs = lambda axes=0: _T["tr"].nprog
    nl.program_id = lambda axis=0: _T["tr"].pid
    nl.ds = lambda start, size: slice(start, start + size)

    nisa.dge_mode = _Names("dge_mode")
    nisa.reduce_cmd = _Names("reduce_cmd")
    nisa.nc_version = _Names("nc_version")
    nisa.get_nc_version = lambda: "nc_version.gen3"
    for e in ("scalar_engine", "vector_engine", "gpsimd_engine", "tensor_engine", "sync_engine"):
        setattr(nisa, e, f"engine.{e}")
    nisa.engine = _Names("engine")

    def count(op):
        tr = _T["tr"]
        tr.nins += 1
        tr.ops[op] = tr.ops.get(op, 0) + 1

    def nc_matmul(dst, stationary, moving, accumulate=None, is_transpose=False, tile_position=None, tile_size=None,
                  **kw):
        op = "nc_matmul(is_transpose)" if is_transpose else "nc_matmul"
        _check_kw("nc_matmul", kw)
        count(op)
        tr = _T["tr"]
        _read(op, stationary, moving)
        if is_transpose:
            _transpose_in(op, stationary)
        if tile_size:
            ts, tp = tuple(tile_size), tuple(tile_position or (0, 0))
            if any(s not in TRANSPOSE_P for s in ts) or any(p % s for p, s in zip(tp, ts)):
                tr.flag("R5", f"tile_size {ts} / tile_position {tp} off the 32/64/128 grid", op)
            elif _v(stationary).partitions() > ts[0]:
                tr.flag("R5", f"stationary partitions {_v(stationary).partitions()} > tile_size {ts[0]}", op)
        v = _mm_dst(op, dst)
        if v.tile.buffer != "psum":
            return
        r = check_matmul(v.region(), accumulate, tr.strict)
        if r:
            tr.flag(*r, op, f"{v.tile.name}{v.tile.shape}")
        if accumulate is True:
            v.tile.state[v.idx] = np.where(v.region() == 0, 0, 1)
        else:
            v.tile.state[v.idx] = 1

    def nc_transpose(dst, data, engine=None, **kw):
        op = "nc_transpose"
        _check_kw(op, kw)
        count(op)
        _read(op, data)
        _transpose_in(op, data)
        v = _v(dst)
        if v.tile.buffer == "psum":
            _mm_dst(op, dst)
            v.tile.state[v.idx] = 1
        else:
            _write(op, dst)

    def simple(op, dsts, srcs):
        def f(*a, **kw):
            _check_kw(op, kw)
            count(op)
            vals = dict(zip(f.params, a))
            vals.update(kw)
            if op == "dma_copy":
                d, s_ = _v(vals.get("dst")), _v(vals.get("src"))
                if d is not None and s_ is not None and math.prod(d.shape) != math.prod(s_.shape):
                    _T["tr"].flag("R7", f"dma_copy element counts differ: dst {d.shape} src {s_.shape}", op)
                if "engine" in kw and str(kw.get("dge_mode")) != "dge_mode.hwdge":
                    _T["tr"].flag("R7", "dma_copy engine= without dge_mode=hwdge", op)
            _read(op, *[vals.get(s) for s in srcs])
            _write(op, *[vals.get(d) for d in dsts])
        return f

    specs = {
        "dma_copy": (("dst",), ("src",), ("dst", "src")),
        "dma_transpose": (("dst",), ("src",), ("dst", "src")),
        "tensor_copy": (("dst",), ("src",), ("dst", "src")),
        "memset": (("dst",), (), ("dst", "value")),
        "tensor_scalar": (("dst",), ("data", "operand0", "operand1"), ("dst", "data")),
        "tensor_tensor": (("dst",), ("data1", "data2"), ("dst", "data1", "data2", "op")),
        "scalar_tensor_tensor": (("dst",), ("data", "operand0", "operand1"), ("dst", "data")),
        "tensor_scalar_reduce": (("dst", "reduce_res"), ("data", "operand0"), ("dst", "data")),
        "tensor_reduce": (("dst",), ("data",), ("dst", "op", "data")),
        "activation": (("dst", "reduce_res"), ("data", "bias"), ("dst", "op", "data")),
        "reciprocal": (("dst",), ("data",), ("dst", "data")),
        "nc_stream_shuffle": (("dst",), ("src",), ("src", "dst")),
        "iota": (("dst",), (), ("dst",)),
        "tensor_partition_reduce": (("dst",), ("data",), ("dst", "op", "data")),
        "bn_stats": (("dst",), ("data",), ("dst", "data")),
        "bn_aggr": (("dst",), ("data",), ("dst", "data")),
    }
    for op, (dsts, srcs, params) in specs.items():
        fn = simple(op, dsts, srcs)
        fn.params = params
        setattr(nisa, op, fn)
    nisa.nc_matmul = nc_matmul
    nisa.nc_transpose = nc_transpose
    return nki, nl, nisa


def _written(t):
    t.state[...] = 2
    return t


def load_kernel_module(path):
    """Import a kernel file against the stand-in nki (sys.modules restored afterwards)."""
    path = os.path.abspath(path)
    nki, nl, nisa = _make_fake()
    keys = ("nki", "nki.language", "nki.isa")
    saved = {k: sys.modules.get(k) for k in keys}
    sys.modules.update({"nki": nki, "nki.language": nl, "nki.isa": nisa})
    try:
        name = "_nki_strict_" + os.path.splitext(os.path.basename(path))[0]
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    mod._nki_strict_nl = nl
    return mod


def hbm(shape, dtype="bfloat16"):
    """A kernel input in HBM (written)."""
    return Tile(shape, _DTYPES[dtype], "hbm", "input", written=True)


def trace(path, fn_name, args, kwargs=None, grid=1, strict=False):
    """Run kernel `fn_name` of file `path` on CPU with the stand-in nki, once per program id of a 1-D grid.
    args: hbm() tiles or plain values. Returns the Trace (findings, instruction counts)."""
    mod = load_kernel_module(path)
    tr = Trace(os.path.abspath(path), strict=strict, nprog=grid)
    fn = getattr(mod, fn_name)
    _T["tr"] = tr
    try:
        for pid in range(grid):
            tr.pid = pid
            fn(*args, **(kwargs or {}))
    finally:
        _T["tr"] = None
    return tr


# ---------------------------------------------------------------- lint (static)


@dataclass
class LintFinding:
    rule: str
    line: int
    func: str
    msg: str
    severity: str = "warn"


class _Eval:
    """Safe constant evaluation of shape / index expressions with bindings."""

    def __init__(self, env):
        self.env = env

    def __call__(self, node):
        try:
            return self._e(node)
        except Exception:
            return None

    def _e(self, n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.Name):
            v = self.env[n.id]
            return self._e(v) if isinstance(v, ast.AST) else v
        if isinstance(n, ast.BinOp):
            a, b = self._e(n.left), self._e(n.right)
            return {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b,
                    ast.FloorDiv: lambda: a // b, ast.Mod: lambda: a % b}[type(n.op)]()
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("min", "max"):
            return (min if n.func.id == "min" else max)(self._e(a) for a in n.args)
        raise ValueError(ast.dump(n))


def _attr_name(n):
    if isinstance(n, ast.Attribute):
        b = _attr_name(n.value)
        return f"{b}.{n.attr}" if b else n.attr
    if isinstance(n, ast.Name):
        return n.id
    return None


def _call_name(c):
    return _attr_name(c.func) if isinstance(c, ast.Call) else None


def _kw(c, name):
    for k in c.keywords:
        if k.arg == name:
            return k.value
    return None


def _alloc(node):
    """(shape AST, dtype name, buffer, is_list) of nl.ndarray / nl.zeros / nl.shared_identity_matrix, also through a
    list comprehension; else None."""
    is_list = isinstance(node, ast.ListComp)
    if is_list:
        node = node.elt
    if not isinstance(node, ast.Call):
        return None
    cn = _call_name(node)
    if cn in ("nl.ndarray", "nl.zeros"):
        shape = node.args[0] if node.args else _kw(node, "shape")
        dt = node.args[1] if len(node.args) > 1 else _kw(node, "dtype")
        buf = node.args[2] if len(node.args) > 2 else _kw(node, "buffer")
        return shape, (_attr_name(dt) or "").split(".")[-1], (_attr_name(buf) or "sbuf").split(".")[-1], is_list
    if cn == "nl.shared_identity_matrix":
        n = node.args[0]
        dt = _kw(node, "dtype") if _kw(node, "dtype") is not None else (node.args[1] if len(node.args) > 1 else None)
        return ast.Tuple(elts=[n, n]), (_attr_name(dt) or "bfloat16").split(".")[-1], "sbuf", is_list
    return None


def _base(n):
    """Variable name at the root of a subscript chain (x[i][a:b] -> x; d["st"][..] -> 'key:st')."""
    while isinstance(n, ast.Subscript):
        if isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str):
            return "key:" + n.slice.value
        n = n.value
    return n.id if isinstance(n, ast.Name) else None


def _tensor_index(node, is_list_itself):
    """The index applied to the tile itself (outermost subscript), or None for the whole tile. is_list_itself: the
    operand's root name is the list of tiles (its first subscript selects an element)."""
    subs, n = [], node
    while isinstance(n, ast.Subscript):
        subs.append(n.slice)
        n = n.value
    if not subs or (isinstance(subs[0], ast.Constant) and isinstance(subs[0].value, str)):
        return None
    if is_list_itself and len(subs) == 1:
        return None
    return subs[0]


def _top_functions(tree):
    out = []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef):
            out.append(n)
    return out


def lint(path, bindings=None):
    """Static rules over a kernel file. bindings: values for kernel parameters (e.g. {"D": 32}). Returns a list of
    LintFinding (rule, line, func, msg, severity); severity info = relaxed or left to trace()."""
    src = open(path).read()
    tree = ast.parse(src, path)
    menv = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            menv[n.targets[0].id] = n.value
    out = []
    for fn in _top_functions(tree):
        env = dict(menv)
        env.update(bindings or {})
        allocs, alias, loops_of, calls = {}, {}, {}, []

        def visit(node, loops):
            for ch in ast.iter_child_nodes(node):
                lp = loops + ([ch] if isinstance(ch, (ast.For, ast.While)) else [])
                if isinstance(ch, ast.Assign):
                    tg = ch.targets[0]
                    a = _alloc(ch.value)
                    if isinstance(tg, ast.Name):
                        if a:
                            allocs[tg.id] = a
                            loops_of[tg.id] = loops
                        elif isinstance(ch.value, (ast.Subscript, ast.Name)) and _base(ch.value):
                            alias[tg.id] = _base(ch.value)
                        if tg.id not in (bindings or {}) and not a:
                            env.setdefault(tg.id, ch.value)
                    elif isinstance(tg, ast.Tuple) and isinstance(ch.value, ast.Tuple):
                        for t, v in zip(tg.elts, ch.value.elts):
                            if isinstance(t, ast.Name) and _base(v):
                                alias[t.id] = _base(v)
                if isinstance(ch, ast.Dict):
                    for k, v in zip(ch.keys, ch.values):
                        if isinstance(k, ast.Constant) and isinstance(k.value, str) and _base(v):
                            alias["key:" + k.value] = _base(v)
                if isinstance(ch, ast.Call):
                    calls.append((ch, loops))
                visit(ch, lp)

        visit(fn, [])
        ev = _Eval(env)

        def operand(node):
            """(alloc, tensor index) of an operand expression, or (None, None)."""
            b = _base(node) if node is not None else None
            if b is None:
                return None, None
            name, seen = b, set()
            while name in alias and name not in allocs and name not in seen:
                seen.add(name)
                name = alias[name]
            a = allocs.get(name)
            if a is None:
                return None, None
            return a, _tensor_index(node, b == name and a[3])

        def extent(idx_elt, dim_size):
            if isinstance(idx_elt, ast.Slice):
                lo = ev(idx_elt.lower) if idx_elt.lower is not None else 0
                hi = ev(idx_elt.upper) if idx_elt.upper is not None else ev(dim_size)
                return None if lo is None or hi is None else hi - lo
            return 1

        def partitions(a, idx):
            shape = a[0].elts if isinstance(a[0], ast.Tuple) else None
            if shape is None:
                return None
            if idx is None:
                return ev(shape[0])
            first = idx.elts[0] if isinstance(idx, ast.Tuple) else idx
            return extent(first, shape[0])

        def psum_offset_issue(a, idx):
            """R4 statically: does the destination's free-dim start fall off a 2 KiB boundary?"""
            shape = a[0].elts if isinstance(a[0], ast.Tuple) else None
            if shape is None or idx is None:
                return None
            elts = idx.elts if isinstance(idx, ast.Tuple) else [idx]
            nbytes = {"float32": 4, "bfloat16": 2, "float16": 2}.get(a[1], 4)
            for d in range(1, len(elts)):
                e = elts[d]
                start = e.lower if isinstance(e, ast.Slice) else e
                if start is None or ev(start) == 0:
                    continue
                stride = 1
                for s in shape[d + 1:]:
                    sv = ev(s)
                    if sv is None:
                        return None
                    stride *= sv
                sb = stride * nbytes
                v = ev(start)
                if (v * sb if v is not None else sb) % BANK:
                    what = f"{ast.unparse(start)} * {sb} B" if v is None else f"{v * sb} B"
                    return f"free-dim offset {what} (stride {sb} B, not a multiple of 2 KiB)"
            return None

        for c, loops in calls:
            cn = _call_name(c)
            if cn not in ("nisa.nc_matmul", "nisa.nc_transpose"):
                continue
            if cn == "nisa.nc_matmul":
                dst = c.args[0] if c.args else _kw(c, "dst")
                stat = c.args[1] if len(c.args) > 1 else _kw(c, "stationary")
                ist = _kw(c, "is_transpose")
                is_t = isinstance(ist, ast.Constant) and ist.value is True
                tin = stat if is_t else None
                if _kw(c, "accumulate") is None:
                    b = _base(dst)
                    name, seen = b, set()
                    while name in alias and name not in allocs and name not in seen:
                        seen.add(name)
                        name = alias[name]
                    fresh = name in loops_of and any(l in loops for l in loops_of[name])
                    why = ("dst allocated inside an enclosing loop: a fresh tile per iteration (R2c, allowed)" if fresh
                           else "dst allocated outside the enclosing loops: a reused / rotated PSUM tile (R2b)")
                    out.append(LintFinding("L1", c.lineno, fn.name, f"nc_matmul{'(is_transpose)' if is_t else ''} "
                                           f"without explicit accumulate=; {why}", "info" if fresh else "warn"))
            else:
                dst = c.args[0] if c.args else _kw(c, "dst")
                tin = c.args[1] if len(c.args) > 1 else _kw(c, "data")
            if tin is not None:
                a, idx = operand(tin)
                if a is None:
                    out.append(LintFinding("L2", c.lineno, fn.name, f"transpose input {ast.unparse(tin)}: dtype "
                                           "unresolved (left to trace)", "info"))
                else:
                    if a[1] not in TRANSPOSE_DT:
                        out.append(LintFinding("L2", c.lineno, fn.name, f"PE transpose of a {a[1]} input "
                                               f"{ast.unparse(tin)} (R3a)"))
                    p = partitions(a, idx)
                    if p is None:
                        out.append(LintFinding("L3", c.lineno, fn.name, f"transpose input {ast.unparse(tin)}: "
                                               "partition count is dynamic (left to trace)", "info"))
                    elif p not in TRANSPOSE_P:
                        out.append(LintFinding("L3", c.lineno, fn.name, f"PE transpose input {ast.unparse(tin)} has "
                                               f"{p} partitions (R3b)"))
            a, idx = operand(dst)
            if a is not None and a[2] == "psum":
                iss = psum_offset_issue(a, idx)
                if iss:
                    out.append(LintFinding("L4", c.lineno, fn.name, f"PSUM dst {ast.unparse(dst)}: {iss} (R4)"))
    return sorted(out, key=lambda f: (f.line, f.rule))


_HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- the rules inside nki.simulate (host with nki 0.8)

_SIM_SKIP = ("get_nc_version", "nc_version", "dge_mode", "engine", "oob_mode", "reduce_cmd")
_SIM_READS = ("data", "data1", "data2", "src", "stationary", "moving", "operand0", "operand1", "scale", "bias",
              "in_", "x", "y")


class SimStrict:
    """Context manager: wraps every nki.isa instruction for one nki.simulate run (plan step 3), so the rules hold on the
    real simulator's numerics, not only on trace()'s stand-in. Per instruction (operands by keyword; LNC cores are
    the simulator's threads, each with its own PSUM state):
      R1   an operand read from PSUM holds NaN (the simulator NaN-fills each allocation: a read of unwritten PSUM)
      R2   nc_matmul without an explicit accumulate=
      R3   nc_transpose / is_transpose input not bf16 / fp16 / fp8, or not 32 / 64 / 128 partitions
      R4   a PE destination not at a 2 KiB bank start, or crossing a bank (absolute bytes: explicit PSUM addresses)
      R5   tile_size not in {32, 64, 128}, tile_position not on its grid, operands outside the tile's PE rows
      R6   PSUM aliasing: a read, or accumulate=True, of a tile after another allocation wrote the same bank. The
           simulator gives each allocation its own storage; on the device tiles at one address share it.
      G1   a GpSimd instruction with a PSUM operand (GpSimd has no PSUM port)
      W1   an operand read from SBUF holds NaN (unwritten SBUF; a warning, as trace()'s W1)
    and the simulator's own UserWarnings (accumulate UB and the like) are raised as errors.
    findings: Counter of (rule, op, kernel line, message); errors() lists the non-W ones; ops counts instructions."""

    def __init__(self, kernel_file=None, nan_sbuf=True):
        import collections
        import threading
        self.kernel_file = os.path.abspath(kernel_file) if kernel_file else None
        self.nan_sbuf = nan_sbuf
        self.findings = collections.Counter()
        self.ops = collections.Counter()
        self._lock = threading.Lock()
        self._writer = {}
        self._saved = {}

    def errors(self):
        return {k: v for k, v in self.findings.items() if not k[0].startswith("W")}

    def _line(self):
        f = sys._getframe(2)
        while f is not None:
            fn = os.path.abspath(f.f_code.co_filename)
            if (self.kernel_file and fn == self.kernel_file) or (
                    not self.kernel_file and "/nki/" not in fn and fn != os.path.abspath(__file__)):
                return f.f_lineno
            f = f.f_back
        return 0

    def _add(self, rule, op, msg, line):
        with self._lock:
            self.findings[(rule, op, line, msg)] += 1

    @staticmethod
    def _bytes(t):
        """(partition start, partitions, byte lo, byte hi) of a view within its storage row (absolute when the tile
        has an explicit address)."""
        st = t._storage
        data = st.data
        es = data.dtype.itemsize
        pstride = int(np.prod(data.shape[1:])) if data.ndim > 1 else 1
        off = int(t.offset)
        p0, f0 = divmod(off, pstride)
        shape, strides = tuple(t.shape), tuple(t.strides)
        ext = sum((int(n) - 1) * abs(int(s_)) for n, s_ in zip(shape[1:], strides[1:]) if int(n) > 0)
        base = int(st.address[1]) if st.address is not None else 0
        return p0, int(shape[0]), base + f0 * es, base + (f0 + ext + 1) * es

    def _wrap(self, name, fn):
        import threading

        import nki.language as nl
        from nki._simulator import _tensor_to_numpy
        from nki.language.tensor import NkiTensor
        me = self

        def is_psum(t):
            return t.buffer == nl.psum or str(t.buffer) == "psum"

        def is_sbuf(t):
            return t.buffer == nl.sbuf or str(t.buffer) == "sbuf"

        def wrapped(*args, **kw):
            line = me._line()
            with me._lock:
                me.ops[name] += 1
            tid = threading.get_ident()
            writer = me._writer.setdefault(tid, {})
            dst = kw.get("dst", args[0] if args and isinstance(args[0], NkiTensor) else None)
            reads = [(k, v) for k, v in kw.items() if k in _SIM_READS and isinstance(v, NkiTensor)]
            reads += [(f"arg{i}", v) for i, v in enumerate(args[1:]) if isinstance(v, NkiTensor)]
            eng = str(kw.get("engine", ""))
            if "gpsimd" in eng or name == "tensor_partition_reduce":
                for k, v in reads + ([("dst", dst)] if dst is not None else []):
                    if is_psum(v):
                        me._add("G1", name, f"GpSimd {k} in PSUM", line)
            for k, v in reads:
                if not (is_psum(v) or is_sbuf(v)):
                    continue
                if is_psum(v):
                    _, _, lo, hi = me._bytes(v)
                    for b in range(lo // BANK, (hi - 1) // BANK + 1):
                        if writer.get(b) != v._storage.tensor_id:
                            me._add("R6", name, f"{k} reads PSUM bank {b} last written by another tile", line)
                a = _tensor_to_numpy(v)
                if a.dtype.kind == "f" or "float" in str(a.dtype):
                    bad = not np.isfinite(np.asarray(a, dtype=np.float32)).all() if a.size else False
                    if bad and np.isnan(np.asarray(a, dtype=np.float32)).any():
                        if is_psum(v):
                            me._add("R1", name, f"{k} reads NaN (unwritten) PSUM", line)
                        elif me.nan_sbuf:
                            me._add("W1", name, f"{k} reads NaN (unwritten) SBUF", line)
            pe = name in ("nc_matmul", "nc_transpose")
            if name == "nc_matmul" and kw.get("accumulate", None) is None:
                me._add("R2", name, "accumulate not explicit", line)
            if name == "nc_transpose" or (name == "nc_matmul" and kw.get("is_transpose")):
                x = kw.get("data", kw.get("stationary"))
                for rule, msg in check_transpose(str(x.dtype).split(".")[-1], int(x.shape[0])):
                    me._add(rule, name, msg, line)
            if pe and dst is not None and is_psum(dst):
                _, _, lo, hi = me._bytes(dst)
                for rule, msg in check_psum_dst(lo, hi):
                    me._add(rule, name, msg, line)
                if name == "nc_matmul" and kw.get("accumulate") is True:
                    for b in range(lo // BANK, (hi - 1) // BANK + 1):
                        if writer.get(b) != dst._storage.tensor_id:
                            me._add("R6", name, f"accumulate=True onto bank {b} last written by another tile", line)
            if name == "nc_matmul" and kw.get("tile_size") is not None:
                ts, tp = tuple(kw["tile_size"]), tuple(kw.get("tile_position") or (0, 0))
                if any(x not in TRANSPOSE_P for x in ts) or any(p_ % s_ for p_, s_ in zip(tp, ts)):
                    me._add("R5", name, f"tile_size {ts} / tile_position {tp} off the 32 / 64 / 128 grid", line)
                for k in ("stationary", "moving"):
                    p0, pn, _, _ = me._bytes(kw[k])
                    if p0 < tp[0] or p0 + pn > tp[0] + ts[0]:
                        me._add("R5", name, f"{k} partitions [{p0}, {p0 + pn}) outside PE rows {tp[0]} + {ts[0]}",
                                line)
                if int(kw["stationary"].shape[-1]) > ts[1]:
                    me._add("R5", name, f"stationary columns {kw['stationary'].shape[-1]} > tile_size {ts[1]}", line)
            res = fn(*args, **kw)
            if dst is not None and isinstance(dst, NkiTensor) and is_psum(dst):
                _, _, lo, hi = me._bytes(dst)
                for b in range(lo // BANK, (hi - 1) // BANK + 1):
                    writer[b] = dst._storage.tensor_id
            return res

        return wrapped

    def __enter__(self):
        import warnings

        import nki.isa as nisa
        self._cw = warnings.catch_warnings()
        self._cw.__enter__()
        warnings.simplefilter("error", UserWarning)        # process-wide: the LNC cores are threads
        for name in dir(nisa):
            f = getattr(nisa, name)
            if name.startswith("_") or name in _SIM_SKIP or not callable(f) or isinstance(f, type):
                continue
            self._saved[name] = f
            setattr(nisa, name, self._wrap(name, f))
        return self

    def __exit__(self, *exc):
        import nki.isa as nisa
        for name, f in self._saved.items():
            setattr(nisa, name, f)
        self._saved.clear()
        self._cw.__exit__(None, None, None)
        return False


def trace_k24v2(J, rows=2, H=4, D=32, grid=2, strict=False, **kw):
    """trace() of k24v2_kernel.k24v2_attention at J with B = H * rows batches (kernel kwargs in kw)."""
    B = H * rows
    args = [hbm((B, D, J)), hbm((B, D, J)), hbm((B, J, D)), hbm((B, 1, J)), hbm((H, J, J))]
    return trace(os.path.join(_HERE, "k24v2_kernel.py"), "k24v2_attention", args,
                 dict({"scale": D ** -0.5}, **kw), grid=grid, strict=strict)


def trace_k62(fn, J, rows=4, H=4, D=32, grid=2, strict=False, **kw):
    """trace() of a K-62 kernel (tri_attn_packed / tri_attn_packed_v2 / tri_attn_shift) at J."""
    B = H * rows
    args = [hbm((B, D, J)), hbm((B, D, J)), hbm((B, J, D)), hbm((H, J, J), "float32")]
    if fn == "tri_attn_shift":
        args.append(hbm((B, J), "float32"))
    return trace(os.path.join(_HERE, "k62_tri_attn_kernel.py"), fn, args, dict({"scale": D ** -0.5}, **kw),
                 grid=grid, strict=strict)


def format_trace(tr):
    out = [f"{tr.nins} instructions"]
    for x in tr.report():
        out.append(f"  {x.rule} line {'<-'.join(map(str, x.lines))} x{x.count} {x.op}: {x.msg} [{x.detail}]")
    return "\n".join(out)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="nki_strict: strict-semantics lint / trace of NKI kernels (CPU)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    li = sub.add_parser("lint")
    li.add_argument("files", nargs="+")
    li.add_argument("--bind", nargs="*", default=["D=32"], help="NAME=int bindings for kernel parameters")
    li.add_argument("--all", action="store_true", help="also show info-level findings")
    tr = sub.add_parser("trace", help="trace the v2 and K-62 kernels in their configurations")
    tr.add_argument("--j", type=int, nargs="+", default=[416, 960])
    tr.add_argument("--strict", action="store_true")
    ns = ap.parse_args(argv)
    if ns.cmd == "lint":
        b = {k: int(v) for k, v in (x.split("=") for x in ns.bind)}
        for f in ns.files:
            for x in lint(f, b):
                if ns.all or x.severity != "info":
                    print(f"{os.path.basename(f)}:{x.line} {x.rule} [{x.severity}] {x.func}: {x.msg}")
        return
    cfgs = [("k24v2 norm=pe (device: wrong)", lambda J: trace_k24v2(J, strict=ns.strict)),
            ("k24v2 norm=dve (device: correct)", lambda J: trace_k24v2(J, norm="dve", strict=ns.strict)),
            ("k24v2 norm=pe rowtile", lambda J: trace_k24v2(J, rowtile=True, strict=ns.strict)),
            ("k62 tri_attn_packed bias=pe pt=dman (device default)",
             lambda J: trace_k62("tri_attn_packed", J, pt="dman", strict=ns.strict)),
            ("k62 tri_attn_packed pt=pe", lambda J: trace_k62("tri_attn_packed", J, pt="pe", strict=ns.strict)),
            ("k62 tri_attn_packed pt=mix", lambda J: trace_k62("tri_attn_packed", J, pt="mix", strict=ns.strict)),
            ("k62 tri_attn_packed bias=evict pv=col",
             lambda J: trace_k62("tri_attn_packed", J, bias_mode="evict", pv="col", strict=ns.strict)),
            ("k62 tri_attn_packed_v2", lambda J: trace_k62("tri_attn_packed_v2", J, strict=ns.strict)),
            ("k62 tri_attn_shift (device: correct)", lambda J: trace_k62("tri_attn_shift", J, strict=ns.strict))]
    for J in ns.j:
        for lab, f in cfgs:
            print(f"== J={J} {lab}: {format_trace(f(J))}")


if __name__ == "__main__":
    main()
