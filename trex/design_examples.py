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
