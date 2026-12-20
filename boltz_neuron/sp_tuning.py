"""Opt-in port tuning of the scttfrdmn/boltz-neuron fork (branch sp-integration).

Every feature here is OFF unless its environment variable is set. With every flag off, `apply()`
changes nothing, so the port runs exactly as upstream publishes it ("port as published"); a
flag set is "port tuned". Each feature lives in its own module, registers itself with
`register()`, and is installed at one of the hook points in `patches.apply_patches`:

* "sampler-inner": before the max_parallel_samples wrapper (innermost AtomDiffusion.sample); also where
  features that swap a module-level graph function of patches.py install (first hook, trunk patches in place);
* "sampler-outer": after it (outermost);
* "info": no install step here; the feature is implemented inline elsewhere (listed so that
  `enabled()` reports it).

Tracking: scttfrdmn/aws-trainium-tutorial-for-research#130.
"""

import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

STAGES = ("sampler-inner", "sampler-outer", "info")
OFF = ("", "0", "false", "no", "off")


@dataclass(frozen=True)
class Feature:
    env: str
    stage: str
    description: str
    install: Optional[Callable[[str], str]]  # value of the flag -> summary for installed["patches"]
    order: int = 0  # install order within a stage (stable); higher = later = outer wrapper


FEATURES: Dict[str, Feature] = {}


def flag(env: str) -> str:
    """The flag's value, or "" when unset/off."""
    v = os.environ.get(env, "").strip()
    return "" if v.lower() in OFF else v


def register(env: str, stage: str, description: str, order: int = 0):
    """Decorator: register an installer for an opt-in feature. Within a stage, features install by `order`,
    then registration order (a sampler wrapper installed later wraps the earlier ones)."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}")

    def deco(fn):
        if env in FEATURES:
            raise ValueError(f"{env} registered twice")
        FEATURES[env] = Feature(env, stage, description, fn, order)
        return fn

    return deco


def register_info(env: str, description: str) -> None:
    """Register a feature implemented inline elsewhere (no install step)."""
    if env in FEATURES:
        raise ValueError(f"{env} registered twice")
    FEATURES[env] = Feature(env, "info", description, None)


def enabled() -> List[str]:
    """Flags that are set, in registration order."""
    _load()
    return [e for e in FEATURES if flag(e)]


def apply(installed: dict, stage: str) -> List[str]:
    """Install every enabled feature of `stage`; return their flags. No flag set: no change."""
    _load()
    done = []
    for f in sorted(FEATURES.values(), key=lambda f: f.order):
        if f.stage != stage or not flag(f.env):
            continue
        try:
            summary = f.install(flag(f.env)) if f.install else f.description
            installed["patches"].append(f"{summary} ({f.env}={flag(f.env)})")
            done.append(f.env)
        except (ImportError, AttributeError) as e:
            installed["patches"].append(f"{f.env} SKIPPED: {e}")
    return done


_LOADED = False


def _load() -> None:
    """Import the feature modules (they register on import)."""
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    from boltz_neuron import sp_null_guidance  # noqa: F401
    from boltz_neuron import sp_fused_step  # noqa: F401
    from boltz_neuron import sp_trimul_layout  # noqa: F401
    from boltz_neuron import sp_trimul_nki  # noqa: F401  (order=1: after trimul-layout, wraps its prologue)
    from boltz_neuron import sp_transition_nki  # noqa: F401  (order=2: layer tail / MSA pair transition kernel)
    from boltz_neuron import sp_launch_counter  # noqa: F401  (order=100: the outermost sample() wrapper)

    register_info(
        "BOLTZ_NEURON_CAST_ONCE",
        "preconditioned forward kwargs casts cached per sample() call (patches.py, exact)",
    )
    register_info(
        "BOLTZ_NEURON_K24_IMPL",
        "K-24 tri-attn softmax core: v2 = keys-on-partitions NKI kernel (no P^T transpose) where supported, "
        "v3 = shifted-softmax kernel with the gate fused (N > K62_MAX_N, N <= 1,024), "
        "current kernel otherwise (k24_tri_attn.py, with BOLTZ_NEURON_TRI_ATTN=k24; tutorial #79)",
    )
