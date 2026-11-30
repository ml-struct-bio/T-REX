"""Selected comparison identity, with a read-only local ID projection.

The caller owns archive scope. No source-card inference, latest-row lookup or
archive traversal belongs to this leaf reader.
"""
from __future__ import annotations

from .identity import RecordRef, digest
from .schemas import to_jsonable


def comparison_ref(candidate) -> RecordRef | None:
    """Read the existing exact candidate comparator, never the execution parent."""
    contract = (candidate.get("intent_contract") if isinstance(candidate, dict)
                else candidate.intent_contract)
    if not isinstance(contract, dict):
        return None
    raw = contract.get("primary_comparison_ref")
    if raw is None:
        return None
    ref = raw if isinstance(raw, RecordRef) else RecordRef.from_json(raw, "primary_comparison_ref")
    if ref.kind != "result":
        raise ValueError("Candidate primary comparison must reference a result")
    return ref


def local_baseline_id(candidate, *, archive_id=None):
    """Project an exact comparator only within the caller's known archive scope."""
    ref = comparison_ref(candidate)
    if ref is None or archive_id is None or ref.archive_id != archive_id:
        return None
    return ref.local_id


def result_ref(record, *, archive_id) -> RecordRef:
    """Bind an actual result row already held by the caller; no fake row hash."""
    row = record if isinstance(record, dict) else to_jsonable(record)
    if not isinstance(row, dict) or not isinstance(row.get("result_id"), str):
        raise ValueError("An actual result record is required to bind a comparator")
    return RecordRef(archive_id=archive_id, kind="result", local_id=row["result_id"], row_sha256=digest(row))
