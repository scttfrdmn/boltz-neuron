"""SP-TUNE(launch-counter), DIAGNOSTIC ONLY, opt-in BOLTZ_NEURON_COUNT_LAUNCHES=1 (tutorial #130).

Counts device launches per AtomDiffusion.sample() call and prints, once per call,

    [boltz-neuron] launches per diffusion step: 136.0 (eager 131.0, compiled 5.0; 200 steps)

plus a breakdown line (eager = compute + host copies + host syncs, views excluded, top eager ops, compiled graphs).
It wraps sample() at the "sampler-outer" hook, outside every other sampler wrapper, so it sees everything that
runs inside sample(). It slows every eager op (a Python callback per op): never use it for timing.
BOLTZ_NEURON_COUNT_LAUNCHES=compiled counts compiled graphs only (no per-op callback, still diagnostic).

(a) Eager ops: a TorchDispatchMode active for the duration of sample() sees every aten op after autograd and
    composite decomposition. An op counts when one of its tensor inputs or outputs is on a device type in
    `_DEVICE_TYPES` (default ("neuron",); tests use ("cpu",)). View/metadata-only ops (alias annotations, plus
    `_NO_LAUNCH`) are reported separately and not counted. Cross-device copies (H2D/D2H) and device->host
    syncs (.item(), is_nonzero, equal) are counted as eager launches and broken out. One dispatched op is
    taken as one launch; the backend may split or fuse ops below the dispatcher.
(b) Compiled graphs: backends resolved by torch.compile (torch._dynamo.backends.registry.lookup_backend, which
    torch.compile calls for every string or callable backend except "inductor") are wrapped once, so every graph
    they return (each graph-break piece separately, every fullgraph=True function as one) counts one launch per
    call, whatever the graph's device. Ops dispatched while a compiled graph runs (its runtime wrappers) are part
    of that launch, not eager. Cost outside sample(): one extra Python call per graph call.
    The mode declares ignore_compile_internals(), so Dynamo keeps compiling and caching while it is active and
    tracing/compiling dispatches nothing that is counted (first call == warm call).

Limits: only graphs compiled after the hook is installed (apply_patches, before any model compile) are seen;
torch.compile(backend="inductor"), torch._dynamo.optimize(...) called directly and graphs loaded from a dynamo
precompile package (BOLTZ_NEURON_PRECOMPILE=1, the hook is then not installed) are not; a compiled graph counts
as one launch however many kernels it holds; only the thread calling sample() is counted (dispatch modes are
thread-local); on a torch without TorchDispatchMode.ignore_compile_internals the eager mode is not pushed (it
would make Dynamo fall back to eager for every compiled graph) and only compiled graphs are counted.
"""

import collections
import functools
import os

import torch
import torch.utils._python_dispatch as _pd
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from boltz_neuron.sp_tuning import register

_DEVICE_TYPES = ("neuron",)
_NO_LAUNCH = frozenset({
    "aten.detach.default", "aten.alias.default", "aten._unsafe_view.default", "aten.lift_fresh.default",
    "aten.empty.memory_format", "aten.empty_strided.default", "aten.empty_like.default", "aten.set_.source_Storage",
    "aten.set_.source_Storage_storage_offset", "aten._reshape_alias.default", "aten.is_same_size.default",
})
_SYNC = frozenset({"aten._local_scalar_dense.default", "aten.item.default", "aten.is_nonzero.default",
                   "aten.equal.default"})
_COPY = frozenset({"aten._to_copy.default", "aten.copy_.default", "aten._copy_from.default",
                   "aten._copy_from_and_resize.default"})
# Dynamo keeps compiling under a mode only if it honours ignore_compile_internals (torch >= 2.8-ish); otherwise a
# pushed mode would send every compiled graph back to eager, so the eager count is then skipped.
_EAGER_OK = (hasattr(TorchDispatchMode, "ignore_compile_internals")
             and hasattr(_pd, "is_in_any_mode_without_ignore_compile_internals"))
_COUNT_EAGER = [True]  # BOLTZ_NEURON_COUNT_LAUNCHES=compiled: compiled graphs only (no per-op callback)


class _State:
    def __init__(self):
        self.active = False
        self.reset()

    def reset(self):
        self.depth = 0          # > 0 while a compiled graph runs (or is being compiled)
        self.ops = collections.Counter()      # eager launches by op
        self.compute = self.copies = self.syncs = self.views = self.compiled = 0
        self.graphs = collections.Counter()   # compiled launches by graph


STATE = _State()


def _is_view(func):
    try:
        return bool(func.is_view)
    except Exception:
        return False


def _record(func, args, kwargs, out):
    types = {t.device.type for t in tree_leaves((args, kwargs, out)) if isinstance(t, torch.Tensor)}
    if not types.intersection(_DEVICE_TYPES):
        return
    name = str(func)
    if name in _NO_LAUNCH or _is_view(func):
        STATE.views += 1
        return
    if name in _SYNC:
        STATE.syncs += 1
    elif name in _COPY and types - set(_DEVICE_TYPES):
        STATE.copies += 1
    else:
        STATE.compute += 1
    STATE.ops[name] += 1


class LaunchCountMode(TorchDispatchMode):
    """Counts eager ops on `_DEVICE_TYPES` tensors outside compiled graphs."""

    @classmethod
    def ignore_compile_internals(cls) -> bool:
        return True

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if STATE.active and STATE.depth == 0:
            _record(func, args, kwargs, out)
        return out


def _counted_graph(fn, key):
    """A backend's compiled callable; one call = one compiled launch while a sample() call is counted. A plain
    function on purpose: Dynamo inspects the callable it gets back (e.g. __self__ / __name__ of a lazy GraphModule
    forward) and must not see through to the inner one."""

    def counted_graph(*args, **kwargs):
        st = STATE
        if not st.active:
            return fn(*args, **kwargs)
        st.compiled += 1
        st.graphs[key] += 1
        st.depth += 1
        try:
            return fn(*args, **kwargs)
        finally:
            st.depth -= 1

    counted_graph._sp_counted_graph = True
    return counted_graph


_N_GRAPHS = [0]


def _graph_key(gm):
    _N_GRAPHS[0] += 1
    try:
        cid = torch._guards.CompileContext.current_compile_id()
    except Exception:
        cid = None
    try:
        n = sum(1 for nd in gm.graph.nodes if nd.op == "call_function")
    except Exception:
        n = "?"
    return f"graph{_N_GRAPHS[0]}[{cid or '-'}; {n} ops]"


def _wrap_backend(fn):
    if getattr(fn, "_sp_counted", False):
        return fn

    @functools.wraps(fn)
    def counting_backend(gm, example_inputs, *a, **kw):
        STATE.depth += 1  # nothing the backend dispatches while compiling is an eager launch
        try:
            compiled = fn(gm, example_inputs, *a, **kw)
        finally:
            STATE.depth -= 1
        if getattr(compiled, "_sp_counted_graph", False):
            return compiled
        return _counted_graph(compiled, _graph_key(gm))

    counting_backend._sp_counted = True
    return counting_backend


_HOOK = {}


def install_backend_hook():
    """Wrap every backend torch.compile resolves from now on (string or callable backend). Idempotent.

    torch.compile resolves its backend through torch._dynamo.backends.registry.lookup_backend when it is called
    (torch/__init__.py _TorchCompileWrapper), so patching that module attribute covers every torch.compile call
    made later, whatever module makes it. Only the registry is patched: eval_frame's own import of the name
    receives the _TorchCompileWrapper, which must stay the object Dynamo expects."""
    if _HOOK:
        return
    from torch._dynamo.backends import registry
    orig = registry.lookup_backend
    memo = {}

    def lookup_backend(compiler_fn):
        fn = orig(compiler_fn)
        w = memo.get(id(fn))
        if w is None or w[0] is not fn:
            w = memo[id(fn)] = (fn, _wrap_backend(fn))
        return w[1]

    lookup_backend.__wrapped__ = orig
    registry.lookup_backend = lookup_backend
    _HOOK["registry"] = (registry, orig)


def uninstall_backend_hook():
    for mod, orig in _HOOK.values():
        mod.lookup_backend = orig
    _HOOK.clear()


def _steps(self, a, kw):
    n = kw.get("num_sampling_steps", a[1] if len(a) > 1 else None)
    return int(n if n is not None else getattr(self, "num_sampling_steps", 0) or 0)


def report(steps):
    eager = STATE.compute + STATE.copies + STATE.syncs
    return {"steps": steps, "eager": eager, "compute": STATE.compute, "copies": STATE.copies, "syncs": STATE.syncs,
            "views": STATE.views, "compiled": STATE.compiled, "total": eager + STATE.compiled,
            "eager_counted": _EAGER_OK and _COUNT_EAGER[0], "ops": dict(STATE.ops.most_common()), "graphs": dict(STATE.graphs)}


def format_report(r, top=8):
    per = max(r["steps"], 1)
    unit = f"{r['steps']} steps" if r["steps"] else "per sample() call, steps unknown"
    eager = f"eager {r['eager'] / per:.1f}" if r["eager_counted"] else "eager not counted"
    head = (f"[boltz-neuron] launches per diffusion step: {r['total'] / per:.1f} "
            f"({eager}, compiled {r['compiled'] / per:.1f}; {unit})")
    ops = ", ".join(f"{k} {v}" for k, v in list(r["ops"].items())[:top])
    detail = (f"[boltz-neuron] launch totals per sample() call: eager {r['eager']} = compute {r['compute']} + "
              f"host copies {r['copies']} + host syncs {r['syncs']} (views, not counted: {r['views']}); compiled "
              f"{r['compiled']} over {len(r['graphs'])} graphs; top eager ops: {ops or '-'} "
              "(BOLTZ_NEURON_COUNT_LAUNCHES=1 is diagnostic only: it slows every op)")
    return head + "\n" + detail


def make_counting_sample(orig_sample):
    """Wrap AtomDiffusion.sample: count launches over the whole call, print once per call."""

    def _sample(self, *a, **kw):
        if STATE.active:  # nested sample() (not in Boltz): the outer call counts it
            return orig_sample(self, *a, **kw)
        steps = _steps(self, a, kw)
        STATE.reset()
        STATE.active = True
        try:
            if _EAGER_OK and _COUNT_EAGER[0]:
                with LaunchCountMode():
                    out = orig_sample(self, *a, **kw)
            else:
                out = orig_sample(self, *a, **kw)
        finally:
            STATE.active = False
            r = report(steps)
            STATE.reset()
            _sample.reports.append(r)
        print(format_report(r), flush=True)
        return out

    _sample.reports = []
    _sample.__wrapped__ = orig_sample
    return _sample


@register("BOLTZ_NEURON_COUNT_LAUNCHES", "sampler-outer",
          "diagnostic: count eager + compiled device launches per diffusion step (slows every op)", order=100)
def _install(value: str) -> str:
    from boltz.model.modules.diffusionv2 import AtomDiffusion

    _COUNT_EAGER[0] = value.lower() != "compiled"

    hook = os.environ.get("TORCH_CACHING_PRECOMPILE", "0") not in ("1", "true")
    if hook:
        install_backend_hook()
    AtomDiffusion.sample = make_counting_sample(AtomDiffusion.sample)
    if _COUNT_EAGER[0] and not _EAGER_OK:
        print("[boltz-neuron] launch counter: this torch has no TorchDispatchMode.ignore_compile_internals; "
              "counting compiled graphs only", flush=True)
    return ("AtomDiffusion.sample -> launch counter, DIAGNOSTIC (slows every op; compiled graphs "
            + ("counted" if hook else "not counted under precompile") + ")")
