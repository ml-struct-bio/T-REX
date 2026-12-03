"""Lossless final-view sharing through the existing common_bins representation."""
import json

from .context_profiles import uses_evidence_links

PROFILE = "exact_common_bins"
SCOPE = ("common_bins applies to every task_context.input_rows row in this view only; "
         "not to input_row_index, dependency evidence rows or the whole archive. Per-row bins override it.")


def _encoded(value):
    # JSON equality is stricter than Python's True == 1 == 1.0. Nonfinite or
    # non-JSON values stay inline; presentation does not acquire a new veto.
    try:
        return json.dumps(value, sort_keys=True, allow_nan=False)
    except (ValueError, TypeError):
        return None


def compact(body):
    """Share only keys explicitly present, identical on EVERY surviving row.

    Called after packing. This does not alter row selection, raw rows, numeric
    metrics, archive hashes or dependency evidence. Consumers already reconstruct
    scoped row bins from input_row_coverage.common_bins plus the row's bins.
    """
    context = body.get("task_context") or {}
    if not uses_evidence_links(context):
        return None
    rows, coverage = context.get("input_rows"), context.get("input_row_coverage")
    if (not isinstance(rows, list) or len(rows) < 2 or not isinstance(coverage, dict)
            or any(not isinstance(row, dict) or not isinstance(row.get("bins"), dict) for row in rows)):
        return None
    common = coverage.get("common_bins", {})
    if not isinstance(common, dict):
        return None
    keys = set.intersection(*(set(row["bins"]) for row in rows))
    shared = {}
    for key in sorted(keys):
        first = rows[0]["bins"][key]
        signature = _encoded(first)
        if signature is None or any(_encoded(row["bins"][key]) != signature for row in rows[1:]):
            continue
        # Preserve even redundant-looking conflicts with an existing header.
        if key in common and _encoded(common[key]) != signature:
            continue
        shared[key] = first
    if not shared:
        return None
    coverage["common_bins"] = {**common, **shared}
    coverage["common_bins_scope"] = SCOPE
    for row in rows:
        for key in shared:
            del row["bins"][key]
    return {"keys": list(shared), "row_count": len(rows),
            "source": "input:task_context.input_row_coverage.common_bins"}
