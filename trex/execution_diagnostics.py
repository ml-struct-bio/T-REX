"""Operational observations owned by the existing execution summary."""
from copy import deepcopy

from .execution.failure_evidence import summarize_failures


def with_failure_counts(execution, results):
    """Count the same raw-family failure population once, retaining other facts."""
    out = deepcopy(execution or {})
    by_family = {}
    for record in results:
        by_family.setdefault(record.method_family, []).append(record)
    if by_family:
        entries = out.setdefault("by_family", {})
        for family, records in by_family.items():
            counts, _ = summarize_failures(records)
            entries.setdefault(family, {})["failure_categories"] = counts
    return out


def with_runtime_diagnostics(execution, diagnostics, *, clear_families=()):
    """Preserve absence/null/empty values; refresh only authored runtime families."""
    out = deepcopy(execution or {})
    entries = out.setdefault("by_family", {})
    for family in set(clear_families) | set(diagnostics):
        value = deepcopy(diagnostics.get(family))
        if value is None:
            if family in entries:
                entries[family].pop("runtime_diagnostics", None)
        else:
            entries.setdefault(family, {})["runtime_diagnostics"] = value
    if not entries and "by_family" not in (execution or {}):
        out.pop("by_family", None)
    return out
