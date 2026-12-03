"""Current selected-design views; one source row may have several ranked roles."""
from __future__ import annotations
from .schemas import DesignExample

RECENT_PATTERN = "recent_pattern"
LIFETIME_BEST = "lifetime_best"
LIFETIME_NEAR_MISS = "lifetime_near_miss"


def selected_designs(rows: list[DesignExample], role: str) -> list[DesignExample]:
    def membership(row):
        return row.get("selected_as", {}) if isinstance(row, dict) else row.selected_as
    return sorted((row for row in rows if role in membership(row)),
                  key=lambda row: membership(row)[role])


def lifetime_designs(rows: list[DesignExample]) -> list[DesignExample]:
    return selected_designs(rows, LIFETIME_BEST) + selected_designs(rows, LIFETIME_NEAR_MISS)


def design_evidence_ids(rows: list[DesignExample]) -> set[str]:
    """Retain citation-source addresses without treating them as execution parents."""
    refs = {row.result_id for row in rows}
    for row in lifetime_designs(rows):
        source = (row.generating_result_id if row.generating_result_id != row.result_id else
                  row.execution_parent_result_id or (row.record_parent_ids[0] if row.record_parent_ids else None))
        if source:
            refs.add(source)
    return refs


#: Group order of ``design_example_index``: lifetime roles first, then the recent window.
INDEX_GROUPS = (LIFETIME_BEST, LIFETIME_NEAR_MISS, RECENT_PATTERN)
#: One line's columns. Its exact result ref is ``{legend archive_id, legend kind, local_id, row_sha256}``
#: (the ``input_row_index`` form); ``row_sha256`` null = the design has no archived ref (local_id is its result_id).
INDEX_COLUMNS = ("local_id", "row_sha256", "family", "selected_as", "pLDDT", "iPAE", "binder_scRMSD",
                 "dominant_deficit_axis")
_INDEX_METRICS = ("pLDDT", "iPAE", "binder_scRMSD")
_REF_FIELDS = ("archive_id", "kind", "local_id", "row_sha256")


def index_view(rows) -> dict | None:
    """One line per selected design with its exact result ref, in the fixed-column index form.

    A design is listed once, under its first role in ``INDEX_GROUPS``; ``selected_as`` keeps
    every role and rank. Metric values are the recorded ones, unrounded; ``null`` = not recorded.
    ``archive_id``/``kind`` are stated once in the legend; a ref from another archive or kind
    (never produced by one campaign archive) keeps its whole ref object in the ``local_id`` column.
    """
    def field(row, name, default=None):
        return row.get(name, default) if isinstance(row, dict) else getattr(row, name, default)

    def ref_of(row):
        ref = field(row, "result_ref")
        return None if ref is None else (ref if isinstance(ref, dict) else ref.to_dict())

    selected, listed = [], set()
    for group in INDEX_GROUPS:
        for row in selected_designs(list(rows or ()), group):
            if id(row) not in listed:
                listed.add(id(row))
                selected.append((group, row))
    if not selected:
        return None
    refs = [ref_of(row) for _, row in selected if ref_of(row) is not None]
    legend = {"archive_id": refs[0]["archive_id"] if refs else None, "kind": refs[0]["kind"] if refs else "result",
              "columns": list(INDEX_COLUMNS)}
    groups = {}
    for group, row in selected:
        ref, metrics = ref_of(row), field(row, "metrics") or {}
        if ref is None:
            identity = [field(row, "result_id"), None]
        elif (ref["archive_id"], ref["kind"]) == (legend["archive_id"], legend["kind"]):
            identity = [ref["local_id"], ref["row_sha256"]]
        else:
            identity = [dict(ref), None]
        groups.setdefault(group, []).append(
            [*identity, field(row, "family"), dict(field(row, "selected_as") or {}),
             *[metrics.get(axis) for axis in _INDEX_METRICS], field(row, "dominant_deficit_axis")])
    return {"legend": legend, "groups": groups}


def index_lines(index):
    """Each line of a ``design_example_index``: ``(group, position, exact ref or None, line)``.

    The ref is the line's own ref object, or the legend's archive_id/kind with the line's
    local_id/row_sha256; None when the line names no archived ref."""
    if not isinstance(index, dict):
        return
    legend = index.get("legend") or {}
    columns = legend.get("columns") or []
    for group, lines in (index.get("groups") or {}).items():
        for position, values in enumerate(lines if isinstance(lines, list) else ()):
            if not isinstance(values, list) or not values:
                continue
            if isinstance(values[0], dict):
                ref = values[0] if set(values[0]) == set(_REF_FIELDS) else None
            elif len(values) == len(columns):
                entry = dict(zip(columns, values))
                ref = {k: entry.get(k, legend.get(k)) for k in _REF_FIELDS}
                ref = ref if all(isinstance(v, str) and v for v in ref.values()) else None
            else:
                ref = None
            yield group, position, ref, values
