"""Report joins use the complete captured launch history without rewriting it."""
from copy import deepcopy
import json

import pytest

from trex.reporting.decisions import decision_view
from trex.reporting import view
from trex.tests.fixtures.live_campaign_view import archive, rows  # noqa: F401


def _case():
    launch = {"launch_id": "L1", "tick_id": "T1", "candidate_id": "C1",
              "status": "selected", "mode": "explore", "system_reason": None}
    dispatch = {"dispatch_id": "D1", "tick_id": "T3", "candidate_id": "C1",
                "launch_id": "L1", "status": "started", "method_family": "rfd4_proteina"}
    call = {"call_id": "review-T1", "tick_id": "T1", "role": "supervisor",
            "response_text": json.dumps({"candidate_decisions": [{
                "candidate_id": "C1", "reasoning_trace": "Observe this candidate."}]})}
    return launch, dispatch, call


@pytest.mark.parametrize("status", ["selected"])
def test_unique_selected_source_links_later_dispatch_without_borrowing_other_selection(status):
    launch, dispatch, call = _case()
    launch["status"] = status
    other = {**launch, "launch_id": "L2", "tick_id": "T2"}
    other_dispatch = {**dispatch, "dispatch_id": "D2", "launch_id": "L2"}
    launches, dispatches = [launch, other], [dispatch, other_dispatch]
    before = deepcopy((launches, dispatches, call))
    row = decision_view(call, {"launch_decisions.jsonl": launches}, [],
                        dispatch_records=dispatches)["proposals"][0]
    assert row["launch_records"] == [launch]
    assert row["dispatch_records"] == [dispatch]
    assert row["unresolved_dispatch_records"] == []
    assert (launches, dispatches, call) == before


@pytest.mark.parametrize("damage,reason", [
    ("duplicate_cross_tick", "ambiguous_launch_id"),
    ("duplicate_foreign_candidate", "ambiguous_launch_id"),
    ("duplicate_same_row", "ambiguous_launch_id"),
    ("rejected", "launch_not_selected"),
    ("retired_launched", "launch_not_selected"),
    ("missing_status", "launch_not_selected"),
    ("invalid_status", "launch_not_selected"),
    ("missing_dispatch_id", "missing_launch_id"),
    ("empty_dispatch_id", "missing_launch_id"),
    ("unknown_dispatch_id", "unknown_launch_id"),
    ("foreign_source_candidate", "candidate_mismatch"),
    ("foreign_dispatch_candidate", "candidate_mismatch"),
    ("absent_launches", "unknown_launch_id"),
])
def test_unresolved_launch_sources_keep_raw_dispatch_and_never_claim_execution(damage, reason):
    launch, dispatch, call = _case()
    launches = [launch]
    if damage == "duplicate_cross_tick":
        launches.append({**launch, "tick_id": "T2", "mode": "rescue"})
    elif damage == "duplicate_foreign_candidate":
        launches.append({**launch, "tick_id": "T2", "candidate_id": "C2"})
    elif damage == "duplicate_same_row":
        launches.append(deepcopy(launch))
    elif damage == "rejected":
        launch["status"] = "rejected"
    elif damage == "retired_launched":
        launch["status"] = "launched"
    elif damage == "missing_status":
        launch.pop("status")
    elif damage == "invalid_status":
        launch["status"] = True
    elif damage == "missing_dispatch_id":
        dispatch["launch_id"] = None
    elif damage == "empty_dispatch_id":
        dispatch["launch_id"] = ""
    elif damage == "unknown_dispatch_id":
        dispatch["launch_id"] = "missing-L"
    elif damage == "foreign_source_candidate":
        launch["candidate_id"] = "C2"
    elif damage == "foreign_dispatch_candidate":
        dispatch["candidate_id"] = "C2"
    elif damage == "absent_launches":
        launches = []
    before = deepcopy((launches, dispatch, call))
    row = decision_view(call, {"launch_decisions.jsonl": launches}, [],
                        dispatch_records=[dispatch])["proposals"][0]
    assert row["dispatch_records"] == []
    assert row["unresolved_dispatch_records"] == [{"dispatch_record": dispatch, "reason": reason}]
    assert "without attributing execution to this proposal" in row["join_scope"]
    assert (launches, dispatch, call) == before


def test_explicit_full_history_is_authoritative_even_when_display_rows_differ_or_are_empty():
    launch, dispatch, call = _case()
    stale_display = {**launch, "status": "selected"}
    actual = {**launch, "status": "rejected"}
    row = decision_view(call, {"launch_decisions.jsonl": [stale_display]}, [],
                        full_launch_records=[actual], dispatch_records=[dispatch])["proposals"][0]
    assert row["launch_records"] == [actual]
    assert row["dispatch_records"] == []
    assert row["unresolved_dispatch_records"][0]["reason"] == "launch_not_selected"
    row = decision_view(call, {"launch_decisions.jsonl": [launch]}, [],
                        full_launch_records=[], dispatch_records=[dispatch])["proposals"][0]
    assert row["launch_records"] == []
    assert row["dispatch_records"] == []
    assert row["unresolved_dispatch_records"][0]["reason"] == "unknown_launch_id"


@pytest.mark.parametrize("requested_tick", ["T1", None])
def test_real_view_checks_conflicts_outside_display_ticks_and_renders_unresolved(archive, tmp_path, requested_tick):
    launch, dispatch, call = _case()
    conflict = {**launch, "tick_id": "T2", "mode": "rescue"}
    # T2 is outside both the explicit T1 view and the default last-five-call view.
    calls = [{"tick_id": tick, "role": "supervisor", "call_id": "call-" + tick,
              "response_text": json.dumps({"actions": []})}
             for tick in ["T2", "filler-1", "filler-2", "filler-3", "filler-4"]]
    calls.append(call)
    rows(archive, "llm_call_records.jsonl", calls)
    rows(archive, "launch_decisions.jsonl", [launch, conflict])
    rows(archive, "dispatch_records.jsonl", [dispatch])
    before = view.read_files(archive)
    output = tmp_path / "report"
    result = view.write_view(archive, output, requested_tick)
    decision = next(d for d in result["decision_explanations"] if d["tick_id"] == "T1")
    row = decision["proposals"][0]
    assert result["exact_action_records"]["launch_decisions.jsonl"] == [launch]
    assert result["exact_action_records"]["dispatch_records.jsonl"] == []
    assert row["launch_records"] == [launch]
    assert row["dispatch_records"] == []
    assert row["unresolved_dispatch_records"] == [
        {"dispatch_record": dispatch, "reason": "ambiguous_launch_id"}]
    assert result["summary"]["started_by_family"] == {"rfd4_proteina": 1}
    html = (output / "index.html").read_text()
    assert "1 recorded dispatch record(s); launch link unresolved" in html
    assert "ambiguous_launch_id" in html
    saved = json.loads((output / "report.json").read_text())
    saved_decision = next(d for d in saved["decision_explanations"] if d["tick_id"] == "T1")
    assert saved_decision["proposals"][0]["unresolved_dispatch_records"][0]["dispatch_record"] == dispatch
    assert view.read_files(archive) == before


def test_render_does_not_hide_unresolved_facts_beside_a_valid_dispatch(archive, tmp_path):
    launch, dispatch, call = _case()
    unresolved = {**dispatch, "dispatch_id": "D-unknown", "launch_id": "missing-L"}
    rows(archive, "llm_call_records.jsonl", [call])
    rows(archive, "launch_decisions.jsonl", [launch])
    rows(archive, "dispatch_records.jsonl", [dispatch, unresolved])
    before = view.read_files(archive)
    result = view.write_view(archive, tmp_path / "mixed-report", "T1")
    row = result["decision_explanations"][0]["proposals"][0]
    assert row["dispatch_records"] == [dispatch]
    assert row["unresolved_dispatch_records"] == [
        {"dispatch_record": unresolved, "reason": "unknown_launch_id"}]
    assert "started; 1 recorded dispatch record(s); launch link unresolved" in view.render(result)
    assert view.read_files(archive) == before
