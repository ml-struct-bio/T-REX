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


#: Failed or stopped launches the compact failure summary lists (round-robin over families).
FAILURE_LINES = 8
FAILURE_REASON_CHARS = 160
FAILURE_COLUMNS = ("family", "outcome", "reason", "route_id", "native_gpu_h", "outputs", "strict", "ref")
NO_RESULT_STATES = frozenset({"failed", "dispatch_deferred", "started_completion_unknown", "dispatch_record_unavailable"})
FAILURE_SUMMARY_MEANING = (
    "Compact view of execution_realization (archived in summary_ref). families: whole-run failure_categories "
    "(result-record counts; resource_limit and scientific_stop are controller stops), dispatch_failures "
    "(dispatch_failed + parse_failed records) and dispatch_deferred counts, and lease_floor_gpu_h = [initial "
    "default setting, same if refined; null = not computed] (advisory, never enforced). recent: up to the newest failed, stopped or "
    "no-result launches among the selected work records, taken in turn from each family (its result-record examples, "
    "then its dispatch failures); outcome = failure category "
    "or no-result dispatch state (running or queued work excluded); reason = first line of the recorded excerpt or system reason (clipped); route_id = "
    "route_ledger route (a launch that is not a design method, such as a structure refilter or an observation, "
    "may have a route_id with no route_ledger row); native_gpu_h = that launch's recorded native GPU-h; outputs / strict = "
    "that launch's output and strict records (null if not recorded; a launch with outputs can still list a failed "
    "record); ref = its result or receipt ref.")


def _reason(text):
    if not isinstance(text, str) or not text:
        return None
    return text.strip().splitlines()[0][:FAILURE_REASON_CHARS] if text.strip() else None


def _failure_line(row):
    if row.get("current_status") in {"running", "queued"}:
        return None  # Current work is not a failed or no-result launch.
    failure = row.get("failure") if isinstance(row.get("failure"), dict) else None
    events = row.get("dispatch_failures") if isinstance(row.get("dispatch_failures"), list) else []
    if failure is not None:
        outcome, reason = failure.get("category"), _reason(failure.get("excerpt"))
        ref = failure.get("detail_ref") or row.get("detail_ref")
    elif events:
        outcome, reason, ref = "failed", _reason((events[-1] or {}).get("system_reason")), row.get("detail_ref")
    elif row.get("state") in NO_RESULT_STATES:
        outcome, reason, ref = row["state"], _reason(row.get("system_reason")), row.get("detail_ref")
    else:
        return None
    costs = row.get("costs") if isinstance(row.get("costs"), dict) else {}
    outcomes = row.get("outcomes") if isinstance(row.get("outcomes"), dict) else {}
    return [row.get("family"), outcome, reason, row.get("route_id"), costs.get("recorded_native_gpu_h"),
            outcomes.get("output_records"), outcomes.get("strict_records"), deepcopy(ref) if isinstance(ref, dict) else None]


def failure_summary_refs(summary):
    """The exact refs the shown failure-summary lines name (``ref`` column; null lines name none)."""
    recent = summary.get("recent") if isinstance(summary, dict) else None
    columns = recent.get("columns") if isinstance(recent, dict) else None
    if not isinstance(columns, list) or "ref" not in columns:
        return []
    at = columns.index("ref")
    return [row[at] for row in recent.get("rows") or []
            if isinstance(row, list) and len(row) == len(columns) and isinstance(row[at], dict)]


def failure_summary(execution, *, lines=FAILURE_LINES):
    """Compact failure view of the execution summary; reads the same data, adds no statistic."""
    execution = execution if isinstance(execution, dict) else {}
    records = execution.get("work_records") if isinstance(execution.get("work_records"), dict) else {}
    selection = records.get("selection_by_family") if isinstance(records.get("selection_by_family"), dict) else {}
    families = {}
    by_family = execution.get("by_family") if isinstance(execution.get("by_family"), dict) else {}
    for family in dict.fromkeys([*by_family, *selection]):
        row = by_family.get(family) if isinstance(by_family.get(family), dict) else {}
        entry = {}
        if row.get("failure_categories"):
            entry["failure_categories"] = deepcopy(row["failure_categories"])
        dispatch = (selection.get(family) or {}).get("dispatch_failure") or {}
        if dispatch.get("available"):
            entry["dispatch_failures"] = dispatch["available"]
        if row.get("dispatch_deferred"):
            entry["dispatch_deferred"] = row["dispatch_deferred"]
        defaults = ((row.get("runtime_diagnostics") or {}).get("initial_defaults") or {})
        if defaults.get("lease_floor_gpu_h") is not None:
            entry["lease_floor_gpu_h"] = [defaults["lease_floor_gpu_h"], defaults.get("lease_floor_gpu_h_if_refined")]
        if entry:
            families[family] = entry
    per_family = {}
    for row in records.get("entries") or []:
        line = _failure_line(row) if isinstance(row, dict) else None
        if line is not None:
            per_family.setdefault(line[0], []).append(line)
    available = sum(len(v) for v in per_family.values())
    recent, depth = [], 0
    while len(recent) < min(lines, available):
        for family_lines in per_family.values():
            if depth < len(family_lines) and len(recent) < lines:
                recent.append(family_lines[depth])
        depth += 1
    if not families and not recent:
        return None
    return {"families": families,
            "recent": {"columns": list(FAILURE_COLUMNS), "rows": recent, "shown": len(recent), "available": available},
            "meaning": FAILURE_SUMMARY_MEANING}
