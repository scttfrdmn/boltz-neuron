"""SP-TUNE(fused-step): the fused diffusion step reproduces the port's sampler bit for bit on CPU (tutorial #131).

The reference is the port's path run on the CPU: stock AtomDiffusion.sample with the port's bf16 `_pnw`, the
global `.float()` bypass (bf16 rounding of the align inputs), K-35's align math (its compiled graph only runs on
neuron, so its `_align` closure is called eagerly through the K-35 wrapper body) and the augmentation rotation as
a multiply-sum (the form the fused graphs use; the port's eager einsum is a device-side difference).
"""
import math
import types
from contextlib import contextmanager, nullcontext

import pytest
import torch

diffusionv2 = pytest.importorskip("boltz.model.modules.diffusionv2")

import boltz.model.loss.diffusionv2 as L  # noqa: E402
from torch._dynamo.testing import CompileCounterWithBackend  # noqa: E402

from boltz_neuron import sp_fused_step as F  # noqa: E402

D = diffusionv2
F32, BF16 = torch.float32, torch.bfloat16


# --------------------------------------------------------------------------------------------- fixtures / helpers


def _closure(fn):
    return dict(zip(fn.__code__.co_freevars, (c.cell_contents for c in fn.__closure__)))


@pytest.fixture
def port(monkeypatch):
    """K-35 device align installed (its CPU fallback untouched), the bf16 .float() bypass, CPU allowed, clean caches."""
    import boltz_neuron.patches as P

    saved = (L.weighted_rigid_align, D.weighted_rigid_align, D.AtomDiffusion.sample_schedule, torch.Tensor.float,
             torch.Tensor.chunk, D.AtomDiffusion.sample)
    had = hasattr(L, "_bn_device_align")
    try:
        assert P._apply_device_align_patch()
        P._apply_global_float_bypass(BF16)
        monkeypatch.setattr(F, "_DEVICE_TYPES", ("cpu",))
        monkeypatch.setattr(F, "_BACKEND", "aot_eager")
        F.reset()
        torch._dynamo.reset()
        yield types.SimpleNamespace(P=P, k35_align=_closure(D.weighted_rigid_align)["_align"], orig_float=saved[3])
    finally:
        (L.weighted_rigid_align, D.weighted_rigid_align, D.AtomDiffusion.sample_schedule, torch.Tensor.float,
         torch.Tensor.chunk, D.AtomDiffusion.sample) = saved
        if not had and hasattr(L, "_bn_device_align"):
            del L._bn_device_align
        F.reset()
        torch._dynamo.reset()


@contextmanager
def port_reference(port, parity=True):
    """Stock sampler -> the port's path on CPU (see the module docstring)."""
    w_d, flt, einsum = D.weighted_rigid_align, torch.Tensor.float, torch.einsum

    def k35_cpu(true_coords, pred_coords, weights, mask):  # the K-35 wrapper body, without torch.compile
        dt = true_coords.dtype
        return port.k35_align(true_coords.to(F32), pred_coords.to(F32), weights.to(F32), mask.to(F32)).to(dt)

    def es(eq, *ops):
        if eq == "bmd,bds->bms":
            x, R = ops
            return (x.unsqueeze(-1) * R.unsqueeze(-3)).sum(-2)
        return einsum(eq, *ops)

    D.weighted_rigid_align, torch.einsum = k35_cpu, es
    if not parity:  # a port without the bypass: .float() is fp32, the align neither rounds in nor out
        torch.Tensor.float = port.orig_float
        assert torch.empty(0).float().dtype == F32
    try:
        yield
    finally:
        D.weighted_rigid_align, torch.Tensor.float, torch.einsum = w_d, flt, einsum


@contextmanager
def cap_fix(mult, mps):
    """The port's max_parallel_samples cap fix (patches._make_fixed_sample's chunk patch)."""
    orig = torch.Tensor.chunk
    want, shipped = max(1, math.ceil(mult / mps)), mult % mps + 1

    def chunk(t, n, dim=0):
        return orig(t, want, dim) if n == shipped and t.numel() == mult else orig(t, n, dim)

    torch.Tensor.chunk = chunk
    try:
        yield
    finally:
        torch.Tensor.chunk = orig


def _bits(t):
    return t.view({F32: torch.int32, BF16: torch.int16}[t.dtype]) if t.dtype in (F32, BF16) else t


def _desc(v):
    if isinstance(v, torch.Tensor):
        return ("T", v.dtype, tuple(v.shape), v.stride(), v.requires_grad, _bits(v.detach()).clone())
    if isinstance(v, dict):
        return ("D", tuple(v), tuple(_desc(x) for x in v.values()))
    return ("V", v)


def _same(a, b):
    if a[0] != b[0]:
        return False
    if a[0] == "T":
        return a[1:5] == b[1:5] and torch.equal(a[5], b[5])
    if a[0] == "D":
        return a[1] == b[1] and all(_same(x, y) for x, y in zip(a[2], b[2]))
    return a == b


class Score(torch.nn.Module):
    """Stand-in for the compiled score model (bf16 in, bf16 out, no RNG); records every call."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor([0.75], dtype=BF16), requires_grad=False)
        self.calls = []

    def forward(self, r_noisy, times, s_trunk, s_inputs, feats, diffusion_conditioning, multiplicity):
        self.calls.append(_desc(dict(r_noisy=r_noisy, times=times, s_trunk=s_trunk, s_inputs=s_inputs, feats=feats,
                                     diffusion_conditioning=diffusion_conditioning, multiplicity=multiplicity)))
        bias = 0.01 * (s_trunk.mean() + s_inputs.mean() + feats["ref_pos"].mean() + diffusion_conditioning["q"].mean())
        return 0.6 * r_noisy + 3.0 * torch.tanh(r_noisy * self.w + times[:, None, None]) + bias


def _model():
    """AtomDiffusion with Boltz-2 predict defaults, the port's bf16 _pnw and the stand-in score model."""
    import boltz_neuron.patches as P

    AD = D.AtomDiffusion
    m = AD.__new__(AD)
    torch.nn.Module.__init__(m)
    m.score_model = Score()
    for k, v in dict(sigma_min=0.0004, sigma_max=160.0, sigma_data=16.0, rho=7, P_mean=-1.2, P_std=1.5,
                     num_sampling_steps=200, gamma_0=0.8, gamma_min=1.0, noise_scale=1.003, step_scale=1.5,
                     step_scale_random=None, coordinate_augmentation=True, coordinate_augmentation_inference=True,
                     alignment_reverse_diff=True, synchronize_sigmas=True, token_s=8).items():
        setattr(m, k, v)
    m.preconditioned_network_forward = types.MethodType(P._make_preconditioned_forward_dtype_safe(BF16), m)
    return m.eval()


def _steering(fk=False, physical=False, contact=False):
    return {"fk_steering": fk, "num_particles": 3, "fk_lambda": 4.0, "fk_resampling_interval": 3,
            "physical_guidance_update": physical, "contact_guidance_update": contact, "num_gd_steps": 20}


def _inputs(n_atoms, n_tok=8):
    g = torch.Generator().manual_seed(n_atoms)
    mask = torch.ones(1, n_atoms)
    mask[:, n_atoms - max(1, n_atoms // 10):] = 0  # padding atoms (the stock centring mean includes them)
    return dict(atom_mask=mask, s_trunk=torch.randn(1, n_tok, 8, generator=g),
                s_inputs=torch.randn(1, n_tok, 8, generator=g),
                feats={"ref_pos": torch.randn(1, n_atoms, 3, generator=g), "atom_pad_mask": mask.bool(),
                       "token_index": torch.arange(n_tok)},
                diffusion_conditioning={"q": torch.randn(1, n_atoms, 4, generator=g), "to_keys": None})


def _run(fn, m, inp, steps, mult=1, mps=None, steering=None, seed=7):
    """One sample() call under inference mode; records the random draws. -> (coords, rng state, draws)."""
    draws, randn = [], torch.randn

    def rec(*a, **kw):
        t = randn(*a, **kw)
        draws.append((tuple(t.shape), t.dtype, t.device.type))
        return t

    torch.manual_seed(seed)
    torch.randn = rec
    try:
        with torch.inference_mode():
            out = fn(m, num_sampling_steps=steps, multiplicity=mult, max_parallel_samples=mps,
                     steering_args=steering or _steering(), **inp)
    finally:
        torch.randn = randn
    return out["sample_atom_coords"], torch.get_rng_state(), draws


def _ab(port, n_atoms, steps, mult=1, mps=None, mode="parity", chunk=None):
    """Fused vs reference: bitwise coords, identical score-model calls, identical random draws and RNG state."""
    stock = D.AtomDiffusion.sample
    inp = _inputs(n_atoms)
    fused = F.make_fused_sample(stock, mode)
    m_f, m_r = _model(), _model()
    ctx = cap_fix(mult, mps) if chunk == "cap" else nullcontext()
    with ctx:
        x_f, rng_f, d_f = _run(fused, m_f, inp, steps, mult, mps)
        with port_reference(port, parity=mode == "parity"):
            x_r, rng_r, d_r = _run(stock, m_r, inp, steps, mult, mps)
    assert fused.fused == 1 and fused.fallback == 0
    assert torch.isfinite(x_r).all() and x_r.abs().max() > 1
    assert x_f.dtype == x_r.dtype == F32 and x_f.shape == x_r.shape == (mult, n_atoms, 3)
    assert torch.equal(_bits(x_f), _bits(x_r)), (x_f - x_r).abs().max()
    assert torch.equal(rng_f, rng_r)
    assert d_f == d_r and len(d_f) == 1 + 3 * steps
    a, b = m_f.score_model.calls, m_r.score_model.calls
    assert len(a) == len(b)
    assert all(_same(x, y) for x, y in zip(a, b))
    return x_f, a


# --------------------------------------------------------------------------------------------- bit-exact A/B


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
@pytest.mark.parametrize("n_atoms", [24, 6400])
def test_parity_bitwise_200_steps(port, monkeypatch, backend, n_atoms):
    monkeypatch.setattr(F, "_BACKEND", backend)
    _, calls = _ab(port, n_atoms, 200)
    assert len(calls) == 200


@pytest.mark.parametrize("mult,mps,chunk,sizes", [(3, 2, None, [2, 1]), (5, 2, "cap", [2, 2, 1])])
def test_parity_bitwise_chunked(port, mult, mps, chunk, sizes):
    _, calls = _ab(port, 24, 200, mult=mult, mps=mps, chunk=chunk)
    got = [c[2][-1][1] for c in calls[:len(sizes)]]  # the multiplicity kwarg of the first step's calls
    assert got == sizes and len(calls) == 200 * len(sizes)


@pytest.mark.parametrize("n_atoms", [24, 6400])
def test_fp32_mode_bitwise_and_differs_from_parity(port, n_atoms):
    x32, _ = _ab(port, n_atoms, 200, mode="fp32")
    F.reset()
    xp, _ = _ab(port, n_atoms, 200, mode="parity")
    assert not torch.equal(x32, xp)  # the bf16 roundings matter


# --------------------------------------------------------------------------------------------- structure


def test_compiles_and_launches_per_step(port, monkeypatch):
    """3 compiles for a shape, none again; per step 3 randn + 1 graph + the score model; new shape = first compile."""
    cnt = CompileCounterWithBackend("aot_eager")
    monkeypatch.setattr(F, "_BACKEND", cnt)
    calls = []
    graph = F._graph

    def counted(*a, **kw):
        g = graph(*a, **kw)

        def run(*x):
            calls.append(a[0])
            return g(*x)
        return run

    monkeypatch.setattr(F, "_graph", counted)
    fused = F.make_fused_sample(D.AtomDiffusion.sample, "parity")
    m = _model()
    with torch._dynamo.config.patch(error_on_recompile=True):
        _, _, draws = _run(fused, m, _inputs(24), 200)
        assert cnt.frame_count == 3
        assert calls == ["g0"] + ["step"] * 199 + ["last"]
        assert len(draws) == 1 + 3 * 200 and len(m.score_model.calls) == 200
        _run(fused, m, _inputs(24), 200)
        assert cnt.frame_count == 3  # cached: no recompile
        _run(fused, m, _inputs(40), 20)  # a new atom count compiles fresh code objects (not a recompile)
        assert cnt.frame_count == 6
    codes = {id(g._torchdynamo_orig_callable.__code__) for g in F._GRAPHS.values()}  # code objects compare by value
    assert len(codes) == len(F._GRAPHS) == 6


# --------------------------------------------------------------------------------------------- pure functions


def _f32(bits):
    return torch.tensor(bits, dtype=torch.int64).to(torch.int32).view(F32)


def test_round_bf16_matches_cast():
    specials = [0x3F808000, 0x3F818000, 0x3F807FFF, 0x3F808001, 0x3F80FFFF, 0x3F7F8000,  # ties / neighbours
                0x00000001, 0x00007FFF, 0x00008000, 0x00008001, 0x00018000, 0x007FFFFF, 0x007F8000,  # denormals
                0x00800000, 0x7F7FFFFF, 0x7F7F8000, 0x7F7F7FFF, 0x7F800000, 0x00000000, 0x3F800000]
    specials += [b | 0x80000000 for b in specials]
    nans = [0x7FC00000, 0x7F800001, 0x7FFFFFFF, 0xFFC00000, 0xFFFFFFFF, 0xFF800001, 0x7FBFFFFF]
    g = torch.Generator().manual_seed(0)
    rand_bits = torch.randint(-2 ** 31, 2 ** 31, (1_000_000,), generator=g, dtype=torch.int64).to(torch.int32)
    rand_vals = torch.randn(1_000_000, generator=g) * torch.exp(torch.randn(1_000_000, generator=g) * 30)
    for x in (_f32(specials), _f32(nans), rand_bits.view(F32), rand_vals):
        ref = x.to(BF16).to(F32)
        for fn in (F.round_bf16, torch.compile(F.round_bf16, backend="aot_eager", fullgraph=True, dynamic=False)):
            y = fn(x)
            nan = torch.isnan(x)
            assert torch.equal(torch.isnan(y), nan) and torch.equal(torch.isnan(ref), nan)
            assert torch.equal(_bits(y)[~nan], _bits(ref)[~nan])
            assert (_bits(y)[nan] == 0x7FC00000).all()
    assert torch.isnan(rand_bits.view(F32)).any()  # random bit patterns include NaNs


def test_align_and_horn_match_k35(port):
    g = torch.Generator().manual_seed(1)
    for b, n in ((1, 24), (3, 517)):
        t, p = torch.randn(b, n, 3, generator=g) * 9, torch.randn(b, n, 3, generator=g) * 9
        mask = (torch.rand(b, n, generator=g) > 0.1).to(F32)
        assert torch.equal(_bits(F._align(t, p, mask, mask)), _bits(port.k35_align(t, p, mask, mask)))
        H = torch.randn(b, 3, 3, generator=g)
        assert torch.equal(_bits(F._horn_rotation(H)), _bits(port.P._horn_rotation(H)))


# --------------------------------------------------------------------------------------------- guards / fallback


def test_fallback_routes_to_stock(port, monkeypatch):
    seen = []

    def fake(self, atom_mask, **kw):
        seen.append((self, atom_mask, kw))
        return "stock"

    inp = _inputs(24)
    base = dict(num_sampling_steps=20, multiplicity=1, max_parallel_samples=None, steering_args=_steering(), **inp)
    w = F.make_fused_sample(fake, "parity")
    cases = [
        ("training", lambda m: m.train(), {}),
        ("alignment_reverse_diff", lambda m: setattr(m, "alignment_reverse_diff", False), {}),
        ("fk", None, {"steering_args": _steering(fk=True)}),
        ("physical", None, {"steering_args": _steering(physical=True)}),
        ("contact", None, {"steering_args": _steering(contact=True)}),
        ("no steering args", None, {"steering_args": None}),
        ("one step", None, {"num_sampling_steps": 1}),
        ("stock pnw", lambda m: delattr(m, "preconditioned_network_forward"), {}),
        ("fp32 pnw", lambda m: setattr(m, "preconditioned_network_forward", types.MethodType(
            port.P._make_preconditioned_forward_dtype_safe(F32), m)), {}),
    ]
    for name, mutate, over in cases:
        m = _model()
        if mutate:
            mutate(m)
        kw = {**base, **over}
        assert w(m, **kw) == "stock", name
        self_, mask, got = seen[-1]
        assert self_ is m and mask is inp["atom_mask"] and got == {k: v for k, v in kw.items() if k != "atom_mask"}
    assert w.fused == 0 and w.fallback == len(cases)

    m = _model()
    monkeypatch.setattr(F, "_DEVICE_TYPES", ("neuron",))  # the default: CPU tensors -> stock
    assert w(m, **base) == "stock"
    monkeypatch.setattr(F, "_DEVICE_TYPES", ("cpu",))
    aug = D.compute_random_augmentation
    D.compute_random_augmentation = lambda *a, **k: None  # e.g. K-30's CPU-drawn augmentation
    try:
        assert w(m, **base) == "stock"
    finally:
        D.compute_random_augmentation = aug
    torch.set_default_dtype(torch.float64)
    try:
        assert w(m, **base) == "stock"
    finally:
        torch.set_default_dtype(F32)
    D.weighted_rigid_align = L.weighted_rigid_align = _closure(D.weighted_rigid_align)["_orig_align"]  # K-35 off
    assert w(m, **base) == "stock"
    assert w.fused == 0 and w.fallback == len(cases) + 4
    assert len(w.logged) == w.fallback - 1  # one log line per reason (stock and fp32 _pnw share one)


def test_fallback_output_equals_stock(port):
    """Guards fail (default _DEVICE_TYPES on CPU): the wrapped sampler is the stock one, bit for bit."""
    F._DEVICE_TYPES = ("neuron",)
    stock = D.AtomDiffusion.sample
    w = F.make_fused_sample(stock, "parity")
    inp = _inputs(24)
    a = _run(w, _model(), inp, 20)
    b = _run(stock, _model(), inp, 20)
    assert w.fallback == 1 and w.fused == 0
    assert torch.equal(_bits(a[0]), _bits(b[0])) and torch.equal(a[1], b[1]) and a[2] == b[2]


def test_mode_values(monkeypatch):
    with pytest.raises(ValueError):
        F.make_fused_sample(lambda *a, **k: None, "bf16")
    sample = D.AtomDiffusion.sample
    try:
        for v, mode in (("1", "parity"), ("parity", "parity"), ("fp32", "fp32"), ("FP32", "fp32")):
            D.AtomDiffusion.sample = sample
            F._install(v)
            assert D.AtomDiffusion.sample.mode == mode and D.AtomDiffusion.sample.__wrapped__ is sample
        with pytest.raises(ValueError):
            F._install("2")
    finally:
        D.AtomDiffusion.sample = sample


def test_launch_counter_over_fused_step(port, monkeypatch):
    """Integration (#130/#131): the counter, outermost, sees the fused glue graph every step and changes nothing."""
    import boltz_neuron.sp_launch_counter as C

    monkeypatch.setattr(C, "_DEVICE_TYPES", ("cpu",))
    stock = D.AtomDiffusion.sample
    inp = _inputs(24)
    x0, _, _ = _run(F.make_fused_sample(stock, "parity"), _model(), inp, 20)
    F.reset()
    torch._dynamo.reset()
    C.install_backend_hook()
    try:
        counted = C.make_counting_sample(F.make_fused_sample(stock, "parity"))
        x1, _, _ = _run(counted, _model(), inp, 20)
    finally:
        C.uninstall_backend_hook()
    assert torch.equal(_bits(x0), _bits(x1))
    r = counted.reports[-1]
    assert r["steps"] == 20 and r["compiled"] >= 20, r  # G0 + 19 G + Glast at least
