"""Shared display marker without controller or LLM runtime dependencies."""

LEGEND = (
    "Exact values shared within this input. semantics_ref, configuration_ref and row_ref "
    "name input: paths; they are not archive references. Route references into "
    "evidence.route_ledger use its columns to decode the row, omitting an absent "
    "operator_id compatibility field. Status, source identity and missing/null stay separate."
)
