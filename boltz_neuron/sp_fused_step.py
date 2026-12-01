"""SP-TUNE(fused-step), opt-in BOLTZ_NEURON_FUSED_STEP=1 (parity) or =fp32. Tracking: tutorial #131.

On trn2 (LNC=2) a diffusion step of the port costs ~136 device launches: the 5 score-model graphs and ~130 tiny
eager ops (random augmentation, noise, c_in/c_skip/c_out, the K-35 align's casts and graph, the update), each
~26-33 us of runtime submit plus Python dispatch while the device waits. With the flag, AtomDiffusion.sample runs
each step as 3 eager `torch.randn` + 1 compiled glue graph + the score model (~9 launches at ds=1):

* G0     initial scale `sigma_0 * randn` and the augmentation of step 0;
* G      align + update of step i fused with the augmentation (centre, rotate, translate, noise, c_in scaling)
         of step i+1;
* Glast  align + update of the last step.

Each graph is `torch.compile(fn, backend=_BACKEND, fullgraph=True, dynamic=False)`, cached in `_GRAPHS` keyed by
(kind, chunk layout, samples, atoms, mode, dtype) and given its own code object, so Dynamo's per-code-object
recompile limit (8) is never shared between shapes (a new target is a first compile, not a recompile).

Exactness (what is kept from the port path):
* the per-step scalars are computed on the host once per sample() call with stock's arithmetic (fp32 sigma
  schedule from `self.sample_schedule`, Python-double t_hat / noise_var / sqrt / step factor, fp32 c_in / c_noise
  / c_skip / c_out from the module's own methods) and uploaded once as device tensors. Per step only tensors
  reach a graph: under dynamic=False Dynamo guards on Python float values (a recompile every step);
* the 3 random draws stay eager, in stock order and shapes (quaternion (m,4), translation (m,1,3), eps (m,n,3);
  plus the initial noise), and are scaled in the graphs, so the random stream is unchanged;
* the score model is called exactly as the port's `_pnw` calls it (r_noisy = (c_in * x).to(target), times =
  c_noise(sigma).to(target), the kwargs cast by the port's own `_cast_kwargs_to_target`): same dtypes, shapes
  and strides, so its graphs do not recompile. The kwargs are cast once per sample() call (as with
  BOLTZ_NEURON_CAST_ONCE: a cast of an unchanged tensor is deterministic) and the dicts are shallow-copied per
  step. The chunk layout is `arange(m).chunk(m % mps + 1)` evaluated on the host, i.e. through the port's
  max_parallel_samples cap fix when it is installed; with one chunk there is no zeros_like / gather / index_put;
* the K-35 align math (`_align`, `_horn_rotation`) is duplicated here (it is a closure in
  patches._apply_device_align_patch); tests/test_fused_step.py checks both against the port's bitwise;
* rotations are broadcast multiply-sum (no einsum/bmm in the graphs); the stock sampler's rotation of
  `atom_coords_denoised` is dropped (dead: overwritten by zeros_like before any use);
* parity mode reproduces the port's bf16 roundings around the align: the global `.float()` bypass rounds the
  noisy and denoised coordinates (and the mask) to bf16 on the way in, and K-35 rounds its output back to the
  input dtype. neuronx-cc deletes fp32->bf16->fp32 round trips inside a graph (k24_tri_attn), so the rounding is
  emulated with int32 bit operations (round to nearest even; NaN -> 0x7FC00000, the c10 scalar value). Whether
  the port rounds is read from the installed `Tensor.float` once per call (bf16 bypass: round; none: no round).
* fp32 mode drops these roundings (a numerics change; hypothesis tracked in #132).

Fast path only when all hold, otherwise the original sample() runs unchanged (logged once per reason): device
type in `_DEVICE_TYPES`; the K-35 device align installed; fk_steering, physical and contact guidance all off;
alignment_reverse_diff; not training; the port's bf16 `_pnw` installed on the module (so a wrapper on the
instance, e.g. the harness's --dump-steps, routes to stock); stock compute_random_augmentation; default dtype
fp32; >= 2 steps; contiguous sample chunks. Boltz-2 predict turns contact guidance on, so set
BOLTZ_NEURON_SKIP_NULL_GUIDANCE=1 too: it turns guidance off for inputs where it adds exactly zero (deliberately
not folded in here, so each flag stays one change).

Bit-exact on CPU (tests/test_fused_step.py, 200 steps, 24 and 6,400 atoms, eager and aot_eager backends) against
the port path reproduced with the stock sampler, the port's _pnw, the .float() bypass, K-35's align math and
multiply-sum rotations. NOT expected to be bit-identical to the port on the device, for three reasons that do not
exist on CPU or were designed in: (1) the port rotates the augmentation with an eager einsum (a bmm); on CPU the
einsum already differs from the multiply-sum in the last bit, and the sampler amplifies one-ulp differences over
200 steps; (2) c_in / c_noise / c_skip / c_out are computed on the host here, on the device in the port;
(3) neuronx-cc compiles one graph instead of op-by-op launches and may reorder reductions or contract
multiply-adds (e.g. a division by t_hat as a reciprocal multiply). Validate on the device with a tolerance and
the accuracy gate, not bit identity.
"""

import math
import types

import torch

from boltz_neuron.sp_tuning import register

_DEVICE_TYPES = ("neuron",)  # tests: ("cpu",)
_BACKEND = "neuron"          # tests: "eager" / "aot_eager" / a CompileCounter
_GRAPHS = {}
_MODES = {"1": "parity", "parity": "parity", "fp32": "fp32"}
_F32 = torch.float32
_PNW_QUALNAME = "_make_preconditioned_forward_dtype_safe.<locals>._pnw"
_K35_QUALNAME = "_apply_device_align_patch.<locals>.weighted_rigid_align"


def reset():
    """Drop the compiled graphs (tests switch backends)."""
    _GRAPHS.clear()


# ---------------------------------------------------------------------------------------------------------------
# Pure functions traced into the graphs (no .float(), no einsum/bmm, no os.environ).


def round_bf16(x):
    """fp32 -> nearest-even bf16 -> fp32 with int32 bit operations (a cast round trip is folded by neuronx-cc).

    Equals x.to(torch.bfloat16).to(torch.float32) bitwise for every non-NaN input (ties, denormals, +-inf, overflow
    to inf); NaN -> 0x7FC00000 (PyTorch's own NaN pattern is platform-dependent)."""
    b = x.view(torch.int32)
    nan = (b & 0x7FFFFFFF) > 0x7F800000
    b = torch.where(nan, 0, b)  # no int32 overflow below
    lsb = ((b & 0x10000) != 0).to(torch.int32)
    r = (b + (lsb + 0x7FFF)) & -65536
    return torch.where(nan, 0x7FC00000, r).view(torch.float32)


def _horn_rotation(H, nsq: int = 32):
    """Copy of patches._horn_rotation (K-35): optimal proper rotation for covariance H by Horn's quaternion method."""
    Sxx, Sxy, Sxz = H[:, 0, 0], H[:, 1, 0], H[:, 2, 0]
    Syx, Syy, Syz = H[:, 0, 1], H[:, 1, 1], H[:, 2, 1]
    Szx, Szy, Szz = H[:, 0, 2], H[:, 1, 2], H[:, 2, 2]
    N = torch.stack([
        torch.stack([Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx], -1),
        torch.stack([Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz], -1),
        torch.stack([Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy], -1),
        torch.stack([Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz], -1)], -2)
    eye = torch.eye(4, dtype=H.dtype, device=H.device)
    diag = torch.diagonal(N, dim1=-2, dim2=-1)
    c = (N.abs().sum(-1) - 2 * diag).amax(-1).clamp_min(0)
    A = N + c[:, None, None] * eye
    for _ in range(nsq):
        A = A / (torch.diagonal(A, dim1=-2, dim2=-1).sum(-1)[:, None, None] + 1e-30)
        A = (A.unsqueeze(-1) * A.unsqueeze(-3)).sum(-2)
    d = torch.diagonal(A, dim1=-2, dim2=-1)
    first = torch.cumsum((d >= d.amax(-1, keepdim=True)).to(A.dtype), -1)
    onehot = ((first == 1) & (d >= d.amax(-1, keepdim=True))).to(A.dtype)
    v = (A * onehot[:, None, :]).sum(-1)
    q = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    r, i, j, k = q.unbind(-1)
    return torch.stack([1 - 2 * (j * j + k * k), 2 * (i * j - k * r), 2 * (i * k + j * r),
                        2 * (i * j + k * r), 1 - 2 * (i * i + k * k), 2 * (j * k - i * r),
                        2 * (i * k - j * r), 2 * (j * k + i * r), 1 - 2 * (i * i + j * j)], -1).view(-1, 3, 3)


def _align(true_coords, pred_coords, weights, mask):
    """Copy of the K-35 `_align` closure (patches._apply_device_align_patch): weighted rigid alignment, fp32."""
    w = (mask * weights).unsqueeze(-1)
    ws = w.sum(dim=-2, keepdim=True)
    tc = (true_coords * w).sum(dim=-2, keepdim=True) / ws
    pc = (pred_coords * w).sum(dim=-2, keepdim=True) / ws
    t0 = true_coords - tc
    p0 = pred_coords - pc
    H = ((w * p0).unsqueeze(-1) * t0.unsqueeze(-2)).sum(-3)
    R = _horn_rotation(H)
    return (t0.unsqueeze(-2) * R.unsqueeze(-3)).sum(-1) + pc


def _rotate(x, R):
    """einsum("bmd,bds->bms", x, R) as a broadcast multiply-sum."""
    return (x.unsqueeze(-1) * R.unsqueeze(-3)).sum(-2)


def _augment(x, q, tr, eps, snv, cin, bounds, out_dtype, U):
    """Stock step head: centre, random rotation (random_quaternions after its randn) + translation, noise; then the
    port's r_noisy = (c_in * x_noisy).to(target) per chunk."""
    x = x - x.mean(dim=-2, keepdim=True)
    o = q / U._copysign(torch.sqrt((q * q).sum(1)), q[:, 0])[:, None]
    x = _rotate(x, U.quaternion_to_matrix(o)) + tr * 1.0
    noisy = x + snv * eps
    if len(bounds) == 1:
        return noisy, ((cin * noisy).to(out_dtype),)
    return noisy, tuple((cin * noisy[a:b]).to(out_dtype) for a, b in bounds)


def _update(noisy, rs, mask, cs, co, th, k, parity):
    """The port's step tail: denoised = c_skip x + c_out r, K-35 align (bf16 in/out in parity mode), update."""
    r = rs[0].to(_F32) if len(rs) == 1 else torch.cat([t.to(_F32) for t in rs], 0)
    den = cs * noisy + co * r
    if parity:
        a = round_bf16(_align(round_bf16(noisy), round_bf16(den), mask, mask))
    else:
        a = _align(noisy, den, mask, mask)
    dos = (a - den) / th
    return a + k * dos


def _fresh(fn):
    """fn with its own code object: Dynamo keeps cache entries and the recompile limit per code object."""
    return types.FunctionType(fn.__code__.replace(), fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__)


def _graph(kind, bounds, m, n, parity, out_dtype):
    key = (kind, bounds, m, n, parity, out_dtype)
    g = _GRAPHS.get(key)
    if g is not None:
        return g
    import boltz.model.modules.utils as U

    if kind == "g0":
        def fn(init, sc, q, tr, eps):
            return _augment(sc[0] * init, q, tr, eps, sc[1], sc[2], bounds, out_dtype, U)
    elif kind == "step":
        def fn(noisy, mask, sc, q, tr, eps, rs):
            x = _update(noisy, rs, mask, sc[0], sc[1], sc[2], sc[3], parity)
            return _augment(x, q, tr, eps, sc[4], sc[5], bounds, out_dtype, U)
    else:
        def fn(noisy, mask, sc, rs):
            return _update(noisy, rs, mask, sc[0], sc[1], sc[2], sc[3], parity)
    g = _GRAPHS[key] = torch.compile(_fresh(fn), backend=_BACKEND, fullgraph=True, dynamic=False)
    return g


# ---------------------------------------------------------------------------------------------------------------
# Host side.


def _pnw_closure(self):
    """(target_dtype, cast_kwargs) of the port's installed preconditioned_network_forward, or None."""
    fn = getattr(getattr(self, "preconditioned_network_forward", None), "__func__", None)
    if fn is None or getattr(fn, "__qualname__", "") != _PNW_QUALNAME or not fn.__closure__:
        return None
    cells = dict(zip(fn.__code__.co_freevars, (c.cell_contents for c in fn.__closure__)))
    if "target_dtype" not in cells or "_cast_kwargs_to_target" not in cells:
        return None
    return cells["target_dtype"], cells["_cast_kwargs_to_target"]


def _guard(self, atom_mask, num_sampling_steps, multiplicity, max_parallel_samples, steering_args):
    """None if the fast path applies, else the reason."""
    import boltz.model.modules.diffusionv2 as D
    import boltz.model.modules.utils as U

    if self.training:
        return "training"
    if not self.alignment_reverse_diff:
        return "alignment_reverse_diff off"
    if not isinstance(steering_args, dict):
        return "no steering_args"
    if steering_args.get("fk_steering"):
        return "fk_steering on"
    if steering_args.get("physical_guidance_update"):
        return "physical guidance on"
    if steering_args.get("contact_guidance_update"):
        return "contact guidance on (BOLTZ_NEURON_SKIP_NULL_GUIDANCE=1 turns it off where it adds zero)"
    if self.device.type not in _DEVICE_TYPES:
        return f"device {self.device.type}"
    if getattr(D.weighted_rigid_align, "__qualname__", "") != _K35_QUALNAME:
        return "K-35 device align off (BOLTZ_NEURON_DEVICE_ALIGN=1)"
    aug = D.compute_random_augmentation
    stock_aug = (U.__name__, "compute_random_augmentation")
    if (getattr(aug, "__module__", ""), getattr(aug, "__qualname__", "")) != stock_aug:
        return "compute_random_augmentation patched (e.g. BOLTZ_NEURON_FAST_SAMPLER_AUG)"
    pnw = _pnw_closure(self)
    if pnw is None or pnw[0] != torch.bfloat16:
        return "preconditioned_network_forward is not the port's bf16 _pnw"
    if torch.get_default_dtype() != _F32:
        return "default dtype is not fp32"
    if torch.empty(0).float().dtype not in (torch.bfloat16, _F32):
        return "Tensor.float maps to an unsupported dtype"
    if not isinstance(atom_mask, torch.Tensor) or atom_mask.dim() != 2:
        return "atom_mask is not [batch, atoms]"
    n = num_sampling_steps if num_sampling_steps is not None else self.num_sampling_steps
    if n < 2:
        return "fewer than 2 sampling steps"
    if not isinstance(multiplicity, int) or multiplicity < 1:
        return "multiplicity"
    return None


def _chunks(multiplicity, max_parallel_samples):
    """Stock chunk layout (through the port's max_parallel_samples cap fix when installed) as (start, end)."""
    mps = multiplicity if max_parallel_samples is None else max_parallel_samples
    bounds = []
    for c in torch.arange(multiplicity).chunk(multiplicity % mps + 1):
        a, b = (int(c[0]), int(c[-1]) + 1) if c.numel() else (0, 0)
        if c.numel() == 0 or not torch.equal(c, torch.arange(a, b)) or (bounds and bounds[-1][1] != a):
            return None
        bounds.append((a, b))
    if not bounds or bounds[0][0] != 0 or bounds[-1][1] != multiplicity:
        return None
    return tuple(bounds)


def _schedule(self, S, bounds, target_dtype, dev):
    """Per-step scalars with stock's arithmetic, uploaded once: sc0, [sc_i], [[t_in per chunk]]."""
    sig = self.sample_schedule(S).detach().cpu()
    gam = torch.where(sig > self.gamma_min, self.gamma_0, 0.0)
    step_scale = self.step_scale  # not training
    sizes = sorted({b - a for a, b in bounds})

    def full(t_hat, b):
        return torch.full((b,), t_hat)  # stock _pnw: torch.full((batch,), sigma) (default dtype fp32)

    rows, t_in = [], []
    for i in range(S):
        sigma_tm, sigma_t, gamma = sig[i].item(), sig[i + 1].item(), gam[i + 1].item()
        t_hat = sigma_tm * (1 + gamma)
        noise_var = self.noise_scale ** 2 * (t_hat ** 2 - sigma_tm ** 2)
        s1 = full(t_hat, 1)
        rows.append(dict(snv=math.sqrt(noise_var), cin=self.c_in(s1).item(), cs=self.c_skip(s1).item(),
                         co=self.c_out(s1).item(), th=t_hat, k=step_scale * (sigma_t - t_hat)))
        tn = {b: self.c_noise(full(t_hat, b)).to(target_dtype).to(dev) for b in sizes}
        t_in.append(tuple(tn[b - a] for a, b in bounds))

    def up(vals):
        return torch.tensor(vals, dtype=_F32).to(dev)  # double -> fp32 rounds as stock's scalar operands do

    sc0 = up([sig[0].item(), rows[0]["snv"], rows[0]["cin"]])
    sc = []
    for i in range(S):
        r = rows[i]
        tail = [rows[i + 1]["snv"], rows[i + 1]["cin"]] if i + 1 < S else []
        sc.append(up([r["cs"], r["co"], r["th"], r["k"]] + tail))
    return sc0, sc, t_in


def _kw_step(kw):
    """Fresh dicts per call, as the port's cast builds them (no tensor work)."""
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in kw.items()}


def _fused(self, mode, atom_mask, S, m, bounds, nck):
    target_dtype, cast_kwargs = _pnw_closure(self)
    dev = self.device
    atom_mask = atom_mask.repeat_interleave(m, 0)
    shape = (*atom_mask.shape, 3)
    n = shape[1]
    parity = mode == "parity" and torch.empty(0).float().dtype == torch.bfloat16
    # the port: weighted_rigid_align(..., atom_mask.float(), atom_mask.float()) and K-35's .to(fp32)
    mask = (atom_mask.float() if parity else atom_mask).to(_F32)
    sc0, sc, t_in = _schedule(self, S, bounds, target_dtype, dev)
    base = cast_kwargs(nck)  # the port's own kwargs cast, once per call (deterministic: same values every step)
    kws = [{"multiplicity": b - a, **base} for a, b in bounds]

    g0 = _graph("g0", bounds, m, n, parity, target_dtype)
    gs = _graph("step", bounds, m, n, parity, target_dtype)
    gl = _graph("last", bounds, m, n, parity, target_dtype)

    def draws():  # stock order: random_quaternions, translation, eps
        return (torch.randn((m, 4), dtype=_F32, device=dev), torch.randn((m, 1, 3), dtype=_F32, device=dev),
                torch.randn(shape, device=dev))

    with torch.no_grad():
        init = torch.randn(shape, device=dev)
        noisy, r_in = g0(init, sc0, *draws())
        for i in range(S):
            rs = tuple(self.score_model(r_noisy=r_in[c], times=t_in[i][c], **_kw_step(kws[c]))
                       for c in range(len(bounds)))
            if i + 1 < S:
                noisy, r_in = gs(noisy, mask, sc[i], *draws(), rs)
            else:
                coords = gl(noisy, mask, sc[i], rs)
    return dict(sample_atom_coords=coords, diff_token_repr=None)


def make_fused_sample(orig_sample, mode):
    """Wrap AtomDiffusion.sample: the fused step when the guards hold, else the original unchanged."""
    if mode not in ("parity", "fp32"):
        raise ValueError(f"fused step mode {mode!r}")

    def _sample(self, atom_mask, num_sampling_steps=None, multiplicity=1, max_parallel_samples=None,
                steering_args=None, **network_condition_kwargs):
        why = _guard(self, atom_mask, num_sampling_steps, multiplicity, max_parallel_samples, steering_args)
        bounds = None
        if why is None:
            bounds = _chunks(multiplicity, max_parallel_samples)
            if bounds is None:
                why = "sample chunks are not contiguous ranges"
        if why is not None:
            _sample.fallback += 1
            if why not in _sample.logged:
                _sample.logged.add(why)
                print(f"[boltz-neuron] fused diffusion step: stock sampler ({why})", flush=True)
            return orig_sample(self, atom_mask, num_sampling_steps=num_sampling_steps, multiplicity=multiplicity,
                               max_parallel_samples=max_parallel_samples, steering_args=steering_args,
                               **network_condition_kwargs)
        S = num_sampling_steps if num_sampling_steps is not None else self.num_sampling_steps
        tag = (mode, bounds, atom_mask.shape[1])
        if tag not in _sample.logged:
            _sample.logged.add(tag)
            print(f"[boltz-neuron] fused diffusion step: mode={mode} chunks={[b - a for a, b in bounds]} "
                  f"atoms={atom_mask.shape[1]} (BOLTZ_NEURON_FUSED_STEP)", flush=True)
        _sample.fused += 1
        return _fused(self, mode, atom_mask, S, multiplicity, bounds, network_condition_kwargs)

    _sample.fused = 0
    _sample.fallback = 0
    _sample.logged = set()
    _sample.mode = mode
    _sample.__wrapped__ = orig_sample
    return _sample


@register("BOLTZ_NEURON_FUSED_STEP", "sampler-inner",
          "diffusion step as 3 randn + 1 compiled glue graph + score model (=1 parity, =fp32 no bf16 rounding)")
def _install(value: str) -> str:
    mode = _MODES.get(value.lower())
    if mode is None:
        raise ValueError(f"BOLTZ_NEURON_FUSED_STEP={value!r}: use 1 (parity) or fp32")
    from boltz.model.modules.diffusionv2 import AtomDiffusion

    AtomDiffusion.sample = make_fused_sample(AtomDiffusion.sample, mode)
    return f"AtomDiffusion.sample -> fused diffusion step ({mode}; 3 randn + 1 glue graph + score model per step)"
