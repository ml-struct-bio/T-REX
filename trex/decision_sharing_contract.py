"""Shared display marker without controller or LLM runtime dependencies."""

LEGEND = (
    "Exact values shared within this input. semantics_ref, configuration_ref and row_ref "
    "name input: paths; they are not archive references. failure_facts_ref names the same-result "
    "work-record failure: inherit category, recorded execution.configuration as config and the "
    "first 300 excerpt characters as reason. parent_facts_ref names a key in "
    "evidence.execution_realization.work_records.parents with the same exact ref; inherit its family and metrics. Route references into "
    "evidence.route_ledger use its columns to decode the row, omitting an absent "
    "operator_id compatibility field. Status, source identity and missing/null stay separate."
)
