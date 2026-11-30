"""Planner-owned advisory state assessments; scientific observations stay immutable."""
from __future__ import annotations
from typing import get_args
from .schemas import StateLabel, to_jsonable
from .identity import RecordRef, digest
from .llm.response_objects import outer_objects

STATE_LABELS = frozenset(get_args(StateLabel))


def parse_assessment(text):
    """Read a single outer Planner response; a bad label does not reject cards."""
    try:
        rows = [row for row in outer_objects(text) if isinstance(row, dict)
                and "cards" in row and "abstain" in row]
    except (TypeError, ValueError):
        return None, "unreadable_planner_response"
    if len(rows) != 1:
        return None, "ambiguous_or_missing_planner_response"
    row = rows[0]
    value = row.get("state_label")
    if not isinstance(value, str) or value not in STATE_LABELS:
        return None, "missing_or_invalid_state_label"
    rationale = row.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        return None, "missing_state_rationale"
    return {"state_label": value, "rationale": rationale}, None


def for_call(record, archive_id):
    """Projection of one exact recorded call, never the latest call for a tick."""
    if record.role != "planner" or record.parse_status != "ok":
        return None
    assessment, _ = parse_assessment(record.response_text)
    if assessment is None:
        return None
    raw_ref = (record.prompt_audit or {}).get("evidence_ref")
    try:
        ref = RecordRef.from_json(raw_ref)
    except (TypeError, ValueError):
        return None
    if ref.kind != "evidence" or ref.archive_id != archive_id:
        return None
    return {**assessment, "input_ref": ref.to_dict(),
            "source_call": {"archive_id": archive_id, "call_id": record.call_id,
                            "row_sha256": digest(to_jsonable(record))}}


def resolve(archive, source_call):
    """Resolve an exact Planner call and its original assessment after reopening."""
    if not isinstance(source_call, dict):
        return None
    from .schemas import LLMCallRecord
    # A read must not invent or replace an archive origin.
    from .identity import archive_uuid
    try:
        identity = archive_uuid(archive.root, create=False)
    except (ValueError, OSError):
        return None
    if not identity or source_call.get("archive_id") != identity:
        return None
    matches = [row for row in archive.iter_records(LLMCallRecord)
               if row.call_id == source_call.get("call_id")]
    if len(matches) != 1 or digest(to_jsonable(matches[0])) != source_call.get("row_sha256"):
        return None
    assessment = for_call(matches[0], identity)
    if assessment is None:
        return None
    from .schemas import EvidenceSummary
    snapshot_id = (matches[0].prompt_audit or {}).get("snapshot_id")
    if snapshot_id:
        from types import SimpleNamespace
        from .execution.campaign_runtime import load_snapshot
        try:
            load_snapshot(SimpleNamespace(archive=archive), snapshot_id).resolve(
                RecordRef.from_json(assessment["input_ref"]))
        except (ValueError, TypeError, KeyError, OSError):
            return None
    else:
        ref = assessment["input_ref"]
        inputs = [row for row in archive.iter_records(EvidenceSummary) if row.tick_id == ref["local_id"]]
        if len(inputs) != 1 or digest(to_jsonable(inputs[0])) != ref["row_sha256"]:
            return None
    return assessment


def index_calls_by_evidence(records):
    """Group call headers by their full evidence revision, keeping every retry."""
    by_ref = {}
    for row in records:
        if row.role not in {"planner", "supervisor"}:
            continue
        try:
            ref = RecordRef.from_json((row.prompt_audit or {}).get("evidence_ref"))
        except (TypeError, ValueError):
            continue
        by_ref.setdefault(ref, []).append(row)
    return by_ref


def for_evidence(evidence, archive_id, records=(), *, calls_by_ref=None):
    """Find an exact assessment; ambiguity never becomes latest-by-tick guessing."""
    expected = (getattr(evidence, "task_context", None) or {}).get("summary_ref") or {
        "archive_id": archive_id, "kind": "evidence", "local_id": evidence.tick_id,
        "row_sha256": digest(to_jsonable(evidence))}
    if calls_by_ref is not None:
        try:
            ref = RecordRef.from_json(expected)
        except (TypeError, ValueError):
            return None
        records = calls_by_ref.get(ref, ())
    candidates = {}
    used = set()
    for row in records:
        if row.role == "planner":
            value = for_call(row, archive_id)
            if value and value["input_ref"] == expected:
                source = value["source_call"]
                candidates[(source["call_id"], source["row_sha256"])] = value
        elif row.role == "supervisor" and (row.prompt_audit or {}).get("evidence_ref") == expected:
            source = (row.prompt_audit or {}).get("planner_assessment_source")
            if isinstance(source, dict) and source.get("archive_id") == archive_id:
                used.add((source.get("call_id"), source.get("row_sha256")))
    if used:
        return candidates.get(next(iter(used))) if len(used) == 1 else None
    return next(iter(candidates.values())) if len(candidates) == 1 else None
