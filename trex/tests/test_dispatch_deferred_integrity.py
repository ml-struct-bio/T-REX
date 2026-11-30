"""Deferral preserves recovery, exact links, raw history and execution boundaries."""
from dataclasses import replace
from copy import deepcopy
import json

import pytest

from trex.archive import Archive
from trex.controller import _recover_undispatched_launch_ids
from trex.schemas import ActionCandidate, DispatchRecord, LaunchDecision, to_jsonable
from trex.reporting import view
from trex.execution.active_work import project as active_work
from trex.tests.fixtures.launch_validation_integrity import _validate, _launch, _dispatch
from trex.tests.fixtures.live_campaign_view import archive, rows  # noqa: F401
from trex.tests.fixtures.campaign_control import campaign, bridge  # noqa: F401


@pytest.mark.parametrize("status", ["started", "dispatch_deferred", "dispatch_failed", "parse_failed"])
def test_declared_dispatch_states_validate_without_rewriting(tmp_path, status):
    result = _validate(tmp_path, [_launch()], [_dispatch(status=status)])
    assert result["ok"], result["errors"]
    assert result["typed_record_counts"]["dispatch_records.jsonl"] == 1


@pytest.mark.parametrize("status", [True, 1, None, "", "deferred_typo", [], {}])
def test_invalid_dispatch_status_is_reported_without_rewriting(tmp_path, status):
    result = _validate(tmp_path, [_launch()], [_dispatch(status=status)])
    assert not result["ok"]
    assert any("dispatch_records.jsonl:record 1" in error and "'status'" in error
               for error in result["errors"])


@pytest.mark.parametrize("link", ["L1", None, "missing"])
def test_deferred_link_validation_preserves_partial_history_rules(tmp_path, link):
    result = _validate(tmp_path, [_launch()], [_dispatch(status="dispatch_deferred", launch_id=link)])
    assert result["ok"], result["errors"]
    assert any("unknown launch_id" in warning for warning in result["warnings"]) == (link == "missing")


def test_deferred_candidate_mismatch_is_still_a_contradiction(tmp_path):
    result = _validate(tmp_path, [_launch()], [_dispatch(candidate="C2", status="dispatch_deferred")])
    assert not result["ok"]
    assert any("disagrees with launch" in error for error in result["errors"])


@pytest.mark.parametrize("record_id,status,why,expected", [
    ("new", "dispatch_deferred", "tranche:evaluator_unavailable_new_generation_blocked", ["C1"]),
    ("dispatch_deferred_old", "dispatch_failed", "observation:af2_evaluator_unavailable", []),
    ("old-cap", "dispatch_failed", "high_cost_inflight_cap: wait", []),
    ("deep_stall_throttle_old", "dispatch_failed", "", []),
    ("old-stall", "dispatch_failed", "current tick state=deep_stall", []),
    ("failure", "dispatch_failed", "OSError: executable missing", []),
    ("unknown", "dispatch_failed", "unrecognized reason", []),
    ("parse", "parse_failed", "output unreadable", []),
])
def test_real_archive_restart_keeps_deferred_candidates_without_mutation(
        tmp_path, record_id, status, why, expected):
    arc = Archive(tmp_path)
    candidate = ActionCandidate("C1", [], None, "rfd4_proteina", {})
    arc.append(candidate)
    arc.append(LaunchDecision("L1", "T1", "C1", "selected", "explore", None))
    arc.append(DispatchRecord(record_id, "T2", "C1", status, launch_id="L1", system_reason=why))
    before = {p.name: p.read_bytes() for p in tmp_path.glob("*.jsonl")}
    assert _recover_undispatched_launch_ids(arc) == expected
    assert _recover_undispatched_launch_ids(arc) == expected
    assert {p.name: p.read_bytes() for p in tmp_path.glob("*.jsonl")} == before


def test_real_report_displays_deferral_and_retains_exact_raw_link(archive, tmp_path):
    launch = to_jsonable(LaunchDecision("L1", "T1", "C1", "selected", "explore", None))
    dispatch = to_jsonable(DispatchRecord(
        "D1", "T2", "C1", "dispatch_deferred",
        launch_id="L1", method_family="rfd4_proteina", system_reason="observation:af2_evaluator_unavailable"))
    call = {"call_id": "call1", "tick_id": "T1", "role": "supervisor",
            "response_text": json.dumps({"candidate_decisions": [
                {"candidate_id": "C1", "reasoning_trace": "Test this candidate."}]})}
    rows(archive, "launch_decisions.jsonl", [launch])
    rows(archive, "dispatch_records.jsonl", [dispatch])
    rows(archive, "llm_call_records.jsonl", [call])
    before = view.read_files(archive)
    output = tmp_path / "report"
    report = view.write_view(archive, output, "T1")
    proposal = report["decision_explanations"][0]["proposals"][0]
    assert proposal["dispatch_records"] == [dispatch]
    assert proposal["unresolved_dispatch_records"] == []
    assert view._execution_label(proposal) == "dispatch_deferred"
    assert report["summary"]["dispatch_outcome"] == {"dispatch_deferred": 1}
    assert report["summary"]["dispatch_status"] == {dispatch["status"]: 1}
    assert report["summary"]["started_by_family"] == {}
    assert "dispatch_deferred" in (output / "index.html").read_text()
    assert view.read_files(archive) == before


@pytest.mark.parametrize("status", ["dispatch_deferred", "dispatch_failed"])
def test_deferred_event_never_establishes_a_started_worker(status):
    dispatch = {"candidate_id": "C1", "dispatch_id": "dispatch_deferred_C1",
                "status": status, "worker_started_at": 100., "method_family": "rfd4_proteina"}
    batches = {"C1": {"dispatch_state": "claimed", "cap_gpu_h": 1., "lease_expires_at": 4000.}}
    before = deepcopy((dispatch, batches))
    result = active_work(batches, [dispatch], now=200.)["items"]["C1"]
    assert result["started_at"] is None
    assert result["elapsed_s"] is None and result["elapsed_worker_gpu_h"] is None
    assert result["native_progress"]["reason"] == "no_matching_started_dispatch"
    assert (dispatch, batches) == before


def test_current_default_prompt_does_not_relabel_approved_work_as_executed(campaign):
    from trex.planner import build_evidence_for_prompt
    from trex.supervisor import build_user_prompt
    _, evidence = campaign
    evidence = replace(evidence,
        execution_realization={"work_records": {"entries": [{"state": "dispatch_deferred"}]}})
    payload = json.loads(build_user_prompt(evidence, [], []))
    assert payload["evidence"] == build_evidence_for_prompt(evidence)
    assert payload["evidence"]["execution_realization"]["work_records"] == evidence.execution_realization["work_records"]
    row, = payload["evidence"]["execution_realization"]["work_records"]["entries"]
    assert row["state"] == "dispatch_deferred"
    assert "started_by_family" not in payload["evidence"]["execution_realization"]
    assert "dispatch_realization" not in payload["evidence"]
    assert "task_context" in payload
