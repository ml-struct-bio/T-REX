"""XLA memory allocation T-REX sets for JAX workers (the BindCraft2 plugin worker).

The setting keeps its BindCraft names: ``TREX_BINDCRAFT_MEMORY_FRACTION`` and
``execution.bindcraft_memory_fraction`` set BindCraft2's XLA memory fraction.
"""

from __future__ import annotations

import os
from typing import Mapping


#: jaxlib (``xla_client``) raises when the current alias ``XLA_CLIENT_MEM_FRACTION`` and the
#: deprecated ``XLA_PYTHON_CLIENT_MEM_FRACTION`` are both set, so an inherited current alias
#: must not survive next to the fraction T-REX sets.
XLA_MEMORY_KEYS = ("XLA_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_MEM_FRACTION",
                   "XLA_PYTHON_CLIENT_PREALLOCATE")


def bindcraft_memory_environment() -> dict[str, str]:
    """XLA allocation T-REX sets for a BindCraft2 worker.

    A bounded on-demand allocation (default fraction 0.90, no preallocation).
    """
    from ..campaign_profiles import goal_profile
    raw_fraction = os.environ.get("TREX_BINDCRAFT_MEMORY_FRACTION", "").strip()
    goal_profile()  # profile validation: raises on ``legacy`` or an unknown value
    fraction = float(raw_fraction or "0.90")
    if not 0.1 <= fraction <= 0.95:
        raise ValueError("TREX_BINDCRAFT_MEMORY_FRACTION must be in [0.1, 0.95]")
    return {"XLA_PYTHON_CLIENT_MEM_FRACTION": str(fraction),
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}


def extension_memory_environment(family: str) -> dict[str, str]:
    """Structural profile: the BindCraft2 plugin worker gets the campaign's BindCraft allocation.

    BindCraft2 runs a JAX AF2 hallucination engine, but its adapter
    sets only ``XLA_PYTHON_CLIENT_PREALLOCATE=false``, so without this it silently
    inherits the submitting shell's cap (e.g. a cluster default ``XLA_PYTHON_CLIENT_MEM_FRACTION=.50``).
    Other families and profiles: ``{}`` (environment unchanged).
    """
    from ..campaign_profiles import modern_reasoning
    if family != "bindcraft2" or not modern_reasoning():
        return {}
    return bindcraft_memory_environment()


def apply_worker_memory_environment(worker_environment: dict, allocation: Mapping[str, str]) -> dict:
    """Make T-REX's explicit XLA allocation authoritative over the inherited environment.

    ``worker_environment`` is the worker's full environment (a copy of the controller's,
    which may carry a cluster default such as ``XLA_PYTHON_CLIENT_MEM_FRACTION=.50`` from
    the submitting shell). Without an allocation nothing changes. Returns the receipt
    (inherited and worker values of the XLA memory keys only; no other variables).
    """
    if not allocation:
        return {}
    inherited = {key: worker_environment.get(key) for key in XLA_MEMORY_KEYS}
    if "XLA_PYTHON_CLIENT_MEM_FRACTION" in allocation:
        worker_environment.pop("XLA_CLIENT_MEM_FRACTION", None)
    worker_environment.update(allocation)
    return {"schema": "trex.worker-memory-environment.v1", "inherited": inherited,
            "worker": {key: worker_environment.get(key) for key in XLA_MEMORY_KEYS}}


__all__ = ["XLA_MEMORY_KEYS", "apply_worker_memory_environment",
           "bindcraft_memory_environment", "extension_memory_environment"]
