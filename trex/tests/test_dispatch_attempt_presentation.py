"""Nullable dispatch ordinals stay distinct from zero and raw audit records."""
from copy import deepcopy
import json

import pytest

from trex.reporting import view
from trex.schemas import DispatchRecord, LaunchDecision, to_jsonable
from trex.tests.fixtures.live_campaign_view import archive, rows  # noqa: F401


@pytest.mark.parametrize("status,attempt,label", [
    ("dispatch_deferred", None, "not applicable"),
    ("parse_failed", None, "unknown"),
    ("started", None, "unknown"),
    ("dispatch_failed", None, "unknown"),
    ("started", 3, "3"),
    ("parse_failed", 3, "3"),
    ("dispatch_failed", 2, "2"),
    ("dispatch_deferred", 1, "1"),  # Historical explicit value is not rewritten.
])
def test_render_attempt_without_changing_archive_or_report_json(archive, tmp_path, status, attempt, label):
    launch = to_jsonable(LaunchDecision("L1", "T1", "C1", "selected", "explore", None))
    dispatch = to_jsonable(DispatchRecord("D1", "T2", "C1", status, launch_id="L1", attempt=attempt))
    call = {"call_id": "call1", "tick_id": "T1", "role": "supervisor",
            "response_text": json.dumps({"candidate_decisions": [
                {"candidate_id": "C1", "reasoning_trace": "Try this candidate."}]})}
    rows(archive, "launch_decisions.jsonl", [launch])
    rows(archive, "dispatch_records.jsonl", [dispatch])
    rows(archive, "llm_call_records.jsonl", [call])
    before = view.read_files(archive)
    output = tmp_path / "report"
    report = view.write_view(archive, output, "T1")
    proposal = report["decision_explanations"][0]["proposals"][0]
    assert proposal["dispatch_records"] == [dispatch]
    assert view._execution_label(proposal) == status
    assert view._dispatch_attempt_label(proposal) == f"D1: {label}"
    assert "Dispatch attempt" in (output / "index.html").read_text()
    assert f"D1: {label}" in (output / "index.html").read_text()
    raw_report = json.loads((output / "report.json").read_text())
    assert raw_report["decision_explanations"][0]["proposals"][0]["dispatch_records"] == [dispatch]
    assert view.read_files(archive) == before


def test_multiple_events_keep_separate_ordinals_and_unresolved_events_are_not_attributed():
    row = {"dispatch_records": [
        {"dispatch_id": "D1", "status": "dispatch_deferred", "attempt": None},
        {"dispatch_id": "D2", "status": "started", "attempt": 3},
        {"dispatch_id": "D3", "status": "parse_failed", "attempt": 3}],
        "unresolved_dispatch_records": [{"dispatch_id": "unresolved", "attempt": 9}]}
    before = deepcopy(row)
    assert view._dispatch_attempt_label(row) == "D1: not applicable; D2: 3; D3: 3"
    assert row == before
    assert view._dispatch_attempt_label({"unresolved_dispatch_records": row["unresolved_dispatch_records"]}) == "no linked dispatch record"


@pytest.mark.parametrize("attempt", [True, False, 0, -1, "3", 3.0, [], {}])
def test_invalid_raw_attempt_is_not_displayed_as_a_valid_ordinal(attempt):
    row = {"dispatch_records": [{"dispatch_id": "D1", "status": "started", "attempt": attempt}]}
    before = deepcopy(row)
    assert view._dispatch_attempt_label(row) == "D1: unknown"
    assert row == before


def test_missing_historical_value_is_not_fabricated_in_raw_report():
    row = {"dispatch_records": [{"dispatch_id": "D1", "status": "parse_failed"}]}
    assert view._dispatch_attempt_label(row) == "D1: unknown"
    assert "attempt" not in row["dispatch_records"][0]
