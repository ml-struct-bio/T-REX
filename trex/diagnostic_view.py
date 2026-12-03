"""Overlapping navigation facets over the facts actually transmitted.

This renderer neither classifies scientific outcomes nor supplies new evidence.
Values, thresholds, protocol scope and missingness stay at the referenced source.
Rebuilding after each packing step prevents references to removed presentation.
"""
from .context_profiles import uses_goal_context, uses_evidence_links

PROFILE = "diagnostic_facets"
SOURCES = {
    "operations_output": (
        "evidence.execution_realization", "evidence.execution_failure_summary",
        "evidence.invalid_final_health", "task_context.leases", "task_context.utilization"),
    "evaluation_coverage": (
        "task_context.evaluation_state", "evidence.advisory_observation_summary",
        "task_context.advisory_observations"),
    "structural_confidence": (
        "task_context.input_rows", "task_context.input_row_index"),
    "pose_interface": (
        "task_context.geometry_reviews",
        "evidence.advisory_prediction_designs", "task_context.input_rows"),
    "novelty_lineage": (
        "evidence.novelty_credit", "evidence.novelty_designs", "evidence.duplicate_fraction",
        "evidence.strict_count", "evidence.run_su_count", "task_context.input_rows"),
    "conditional_goals": (
        "evidence.advisory_mouse_designs", "task_context.ph_tau"),
    "strategy_cost_progress": (
        "evidence.route_ledger", "evidence.route_values",
        "evidence.remaining_wall_h", "task_context.allocation_remaining_wall_s"),
    "information_consistency": (
        "evidence.structural_label_conflicts", "task_context.previous_rejections",
        "task_context.parent_history_coverage", "task_context.active_question_memory"),
}
SCOPE_PATHS = (
    "evidence.presentation.statistics_scope", "evidence.statistics_scope",
    "task_context.input_row_coverage", "task_context.active_question_coverage",
    "task_context.parent_history_coverage",
)


def resolve(body, path):
    """Only fixed dictionary paths; no evaluation, filesystem lookup or alias parsing."""
    value = body
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def refresh(body):
    """Restate the bounded index; leave source data and views without evidence links untouched."""
    if not uses_evidence_links(body.get("task_context") or {}):
        return
    if uses_goal_context(body.get("task_context") or {}):
        # This derived table repeats field paths, not measurements or coverage.
        # Keep every underlying fact and its exact archive ref.
        # Pop also clears this table from a saved view that is repacked here.
        body.pop("diagnostics", None)
        return
    def shown(path):
        value = resolve(body, path)
        # Zero and False are information, unlike an absent/empty block.
        return value is not None and value != {} and value != []
    facets = []
    for facet, paths in SOURCES.items():
        refs = ["input:" + path for path in paths if shown(path)]
        # Do not invent enabled goals from target names or prose. Existing objective
        # summaries carry enabled-but-unmeasured goals; inactive empty blocks vanish.
        if facet == "conditional_goals" and not refs:
            continue
        facets.append({"facet": facet, "signal": "sources_shown" if refs else "not_in_view",
                       "fact_refs": refs})
    body["diagnostics"] = {
        "profile": PROFILE,
        "legend": "Overlapping source index, not failure labels. sources_shown includes unknown/partial; "
                  "not_in_view is not negative evidence. Read source status, units and scope. "
                  "Rows may serve several facets; proxies are not phenotype or causal evidence.",
        "scope_refs": ["input:" + path for path in SCOPE_PATHS if shown(path)],
        "facets": facets,
    }
