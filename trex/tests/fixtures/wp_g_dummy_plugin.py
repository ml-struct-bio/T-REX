"""Fixture-only ``trex.backends`` providers for the MethodSpec tests.

Registered through ``TREX_BACKEND_PLUGINS=trex.tests.fixtures.wp_g_dummy_plugin:<factory>``.
They never launch a real method and qualify nothing.
"""
from trex.backend_extensions import BackendAdapter, BackendCommand
from trex.capability_registry import Capability


def _adapter(family, *, role="generator", parent=False):
    capability = Capability(
        family=family, default_operator_id=f"{family}_operator", default_lane_id=family,
        default_cost_class="diagnostic", runtime_bucket_id="rb_wp_g_fixture", availability="available",
        allowed_params={"num_designs": (1, 8), "mode": ["fast", "careful"]},
        integer_params=frozenset({"num_designs"}), role=role, requires_parent_pdb=parent,
        outputs_diagnostic_only=True, notes="Fixture method; not a scientific method.")
    return BackendAdapter(
        capability=capability,
        build_command=lambda ctx: BackendCommand(argv=("/bin/true",), output_dir=ctx.output_root / "results"),
        parse_output=lambda output_dir, ctx: [],
        budget_parameters=("num_designs",), budget_defaults={"num_designs": 2}, eval_budget_cap=8,
        hard_ceiling_seconds=3600, target_support={"min_chains": 1, "max_chains": 3,
                                                   "conditioning": "structure", "hotspots": "optional",
                                                   "forbidden_surfaces": False})


def create_adapter():
    return _adapter("dummy_designer")


def colliding_adapter():
    return _adapter("complexa_beam")


def alias_conflict_adapter():
    return _adapter("esmfold2_full", role="refilter", parent=True)
