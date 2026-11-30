"""Test-only fake de novo generator plugin (family ``fake_generator``).

Registered through the documented plugin mechanism (``TREX_BACKEND_PLUGINS``), never installed.
It reproduces only the generic properties of a diagnostic-only de novo generator that controller,
evidence and selector tests exercise:

* role ``generator``, no parent structure, ``outputs_diagnostic_only`` (so its finals auto-chain to
  canonical ``structure_refilter`` scoring) and the ``diagnostic`` cost class;
* a native length range: no exact binder length, so a launch receives the (min, max) range;
* one budget parameter (``max_trajectories``, default 4, cap 64), a 5 h hard ceiling and
  incremental parsing every 600 s while the worker runs.

It launches nothing real (``/bin/true``). Its parser is the module attribute ``parse_records``, looked
up at call time, so a test replaces it with ``monkeypatch.setattr(fake_generator_plugin,
"parse_records", ...)``. Use the ``fake_generator`` fixture (``register``) to enable it.
"""
from __future__ import annotations

import sys

import pytest

from trex.backend_extensions import BackendAdapter, BackendCommand, clear_backend_adapter_cache
from trex.capability_registry import Capability

FAMILY = "fake_generator"
SPEC = f"{__name__}:create_adapter"
HARD_CEILING_S = 18000
INCREMENTAL_PARSE_INTERVAL_S = 600.0
ALLOWED_PARAMS = {
    "max_trajectories": (2.0, 64.0),
    "target_length_min": (40.0, 120.0),
    "target_length_max": (60.0, 200.0),
    "weights_plddt": (0.05, 0.4),
    "weights_pae_inter": (0.05, 0.4),
    "weights_iptm": (0.02, 0.2),
    "soft_iterations": (20.0, 200.0),
    "num_seqs": (4.0, 64.0),
}
INTEGER_PARAMS = frozenset({"max_trajectories", "target_length_min", "target_length_max",
                            "soft_iterations", "num_seqs"})


def parse_records(output_dir, context):
    """Default parser: no records. Tests replace this attribute."""
    return []


def _parse(output_dir, context):
    return sys.modules[__name__].parse_records(output_dir, context)


def _build_command(context):
    return BackendCommand(argv=("/bin/true",), output_dir=context.output_root / "designs")


def create_adapter() -> BackendAdapter:
    capability = Capability(
        family=FAMILY, default_operator_id=f"{FAMILY}_default", default_lane_id=FAMILY,
        default_cost_class="diagnostic", runtime_bucket_id="rb_default", availability="available",
        allowed_params=dict(ALLOWED_PARAMS), integer_params=INTEGER_PARAMS, role="generator",
        requires_parent_pdb=False, outputs_diagnostic_only=True,
        notes="Test fixture generator; not a scientific method.")
    return BackendAdapter(
        capability=capability, build_command=_build_command, parse_output=_parse,
        budget_parameters=("max_trajectories",), budget_defaults={"max_trajectories": 4}, eval_budget_cap=64,
        hard_ceiling_seconds=HARD_CEILING_S, incremental_parse_interval_seconds=INCREMENTAL_PARSE_INTERVAL_S,
        target_support={"min_chains": 1, "max_chains": 3, "conditioning": "structure",
                        "hotspots": "optional", "forbidden_surfaces": False})


def register(monkeypatch) -> None:
    """Enable the fake generator next to any plugin specs the test already set."""
    import os
    current = [item for item in os.environ.get("TREX_BACKEND_PLUGINS", "").split(",") if item.strip()]
    if SPEC not in current:
        current.append(SPEC)
    monkeypatch.setenv("TREX_BACKEND_PLUGINS", ",".join(current))
    clear_backend_adapter_cache()


@pytest.fixture
def fake_generator(monkeypatch):
    """The fake generator registered for one test; yields this module (patch ``parse_records`` on it)."""
    register(monkeypatch)
    yield sys.modules[__name__]
    clear_backend_adapter_cache()
