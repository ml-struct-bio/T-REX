"""Recorded non-scientific runtime settings of native method processes.

A runtime setting changes how a native process uses the machine, never what it computes:
no sampled parameter, search width, step count, reward, filter or seed. It applies to every
Complexa launch; ``COMPLEXA_RUNTIME_BASIS`` is recorded with the launch as data.

Complexa (all four variants): ``XLA_PYTHON_CLIENT_PREALLOCATE=false``. Evidence (memory
tests at the OFFICIAL Beam settings on a three-chain target: batch 16, nsamples 4,
beam_width 4 x n_branch 4, 400 steps): with preallocation off the peak device memory was
44.8 / 55.1 / 60.0 GiB at binder length 50 / 120 / 150 (52 / 61 / 75 min per launch); with
JAX's default preallocation the L150 launch ran out of memory at 76.6 GiB. The official
batch therefore needs no budget-forced reduction; only the allocator policy is set.
"""
from __future__ import annotations

COMPLEXA_PREFIX = "complexa_"
COMPLEXA_RUNTIME_ENVIRONMENT = {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
COMPLEXA_RUNTIME_BASIS = {
    "decision": "jax_preallocation_off",
    "kind": "non_scientific_runtime_setting",
    "scope": "campaign path (af2_refold AF2 protocol or a campaign goal profile)",
    "basis": "official Beam settings on a homotrimer target fit an 80 GiB H100 only with JAX preallocation off "
             "(peak 44.8/55.1/60.0 GiB at L50/120/150; default preallocation OOM at 76.6 GiB at L150)",
    "expected_launch_wall_min_official_beam": {"L50": 52, "L120": 61, "L150": 75},
}


def runtime_environment(family: str) -> dict[str, str]:
    """Process environment a ``family`` launch sets ({} for non-Complexa families)."""
    if not family.startswith(COMPLEXA_PREFIX):
        return {}
    from ..af2_protocol import selected_protocol
    from ..campaign_profiles import goal_profile
    # Validate TREX_AF2_PROTOCOL always, and the goal profile when the protocol is not
    # af2_refold (each raises on an invalid value).
    if selected_protocol() != "af2_refold":
        goal_profile()
    return dict(COMPLEXA_RUNTIME_ENVIRONMENT)


def runtime_record(family: str) -> dict | None:
    """Launch-receipt / resolved-method record of the runtime settings (None when none apply)."""
    environment = runtime_environment(family)
    if not environment:
        return None
    return {"environment": environment, **COMPLEXA_RUNTIME_BASIS}


__all__ = ["COMPLEXA_RUNTIME_BASIS", "COMPLEXA_RUNTIME_ENVIRONMENT", "runtime_environment", "runtime_record"]
