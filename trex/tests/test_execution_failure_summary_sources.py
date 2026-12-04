"""Failure-summary lines come from real work-record rows: route identity, current work, order and refs."""
import json
import time
from types import SimpleNamespace

import pytest
from trex.execution import campaign_runtime as runtime
from trex.evidence.route_ledger import candidate_route_id
from trex.execution_diagnostics import FAILURE_COLUMNS, failure_summary
from trex.identity import RecordRef, digest
from trex.schemas import ActionCandidate, DispatchRecord
from trex.tick.archive_snapshot import build_work_records
from trex.work_records import capture
from trex.tests.fixtures.current_role_record_delivery import ready_current_campaign  # noqa: F401


def _lines(execution, family=None):
    summary = failure_summary(execution) or {"recent": {"rows": []}}
    lines = [dict(zip(FAILURE_COLUMNS, row)) for row in summary["recent"]["rows"]]
    return [line for line in lines if family is None or line["family"] == family]


@pytest.mark.parametrize("spawning_known", [True, False], ids=["spawning-action", "no-action"])
def test_recorded_execution_failure_row_takes_its_route_id_from_the_spawning_action(
        ready_current_campaign, tmp_path, spawning_known):
    from trex.tests.test_failure_execution_binding import terminal_failure, worker
    adapter, evidence, _, candidate = ready_current_campaign
    _, result = terminal_failure(adapter, worker(candidate, tmp_path / "worker"))
    # No action list and no dispatch list: the row is built only from the selected execution example.
    observed = runtime.project_evidence(adapter, evidence, actions=[], classified_results=[result],
        spawning_actions={result.result_id: candidate} if spawning_known else {}, dispatch_records=[],
        current_work=capture([], [], {}))
    row, = [r for r in observed.execution_realization["work_records"]["entries"]
            if (r.get("failure") or {}).get("category") == "parser"]
    assert row["state"] == "recorded_execution" and "route_id" in row
    expected = candidate_route_id(candidate) if spawning_known else None
    assert row["route_id"] == expected
    line, = _lines(observed.execution_realization, candidate.method_family)
    assert line["outcome"] == "parser" and line["route_id"] == expected


def _started(tmp_path, observed_at):
    candidate = ActionCandidate("C-running", [], None, "complexa_beam", {"beam_width": 4})
    dispatch = DispatchRecord("D-running", "T", candidate.candidate_id, "started", output_dir=str(tmp_path),
                              worker_started_at=100., method_family=candidate.method_family)
    (tmp_path / "trex_worker_state.json").write_text(json.dumps({
        "candidate_id": candidate.candidate_id, "dispatch_record": {"dispatch_id": dispatch.dispatch_id},
        "started_at": 100., "observed_at": observed_at}))
    return candidate, dispatch


def test_running_work_with_a_stale_receipt_is_never_a_failure_line(tmp_path):
    now = 10_000.
    candidate, dispatch = _started(tmp_path, observed_at=now - 200)  # older than 120 s
    current = {"observed_at": now, "items": {candidate.candidate_id: {
        "status": "running", "family": candidate.method_family, "dispatch_id": dispatch.dispatch_id}}}
    records = build_work_records([candidate], [dispatch], current_work=current, now=now)
    row, = records["entries"]
    assert row["state"] == "started_completion_unknown" and row["current_status"] == "running"
    assert _lines({"work_records": records}) == []
    queued = build_work_records([candidate], [dispatch], now=now, current_work={"observed_at": now, "items": {
        candidate.candidate_id: {"status": "queued", "family": candidate.method_family}}})
    assert queued["entries"][0]["current_status"] == "queued" and _lines({"work_records": queued}) == []
    # Control: the same stale start without current work is a no-result line.
    past = build_work_records([candidate], [dispatch], now=now)
    assert "current_status" not in past["entries"][0]
    line, = _lines({"work_records": past})
    assert line["outcome"] == "started_completion_unknown"


def test_dispatch_failures_of_one_family_are_listed_newest_first(ready_current_campaign):
    adapter, evidence, _, first = ready_current_campaign
    from dataclasses import replace
    actions, dispatches = [], []
    for i in range(4):
        candidate = replace(first, candidate_id=f"start-fail-{i}")
        adapter.archive.append(candidate)
        actions.append(candidate)
        event = DispatchRecord(f"D-failed-{i}", "T", candidate.candidate_id, "dispatch_failed",
                               method_family=candidate.method_family, system_reason=f"missing executable {i}")
        adapter.archive.append(event)
        dispatches.append(event)
    observed = runtime.project_evidence(adapter, evidence, actions=actions, classified_results=[],
        spawning_actions={}, dispatch_records=dispatches, current_work=capture([], [], {}))
    rows = [r["dispatch_id"] for r in observed.execution_realization["work_records"]["entries"]
            if (r.get("dispatch_id") or "").startswith("D-failed-")]
    assert rows == [f"D-failed-{i}" for i in (3, 2, 1, 0)]
    lines = _lines(observed.execution_realization, first.method_family)
    assert [line["reason"] for line in lines] == [f"missing executable {i}" for i in (3, 2, 1, 0)]


def _ref(local, kind="result"):
    return {"archive_id": "11111111-2222-4333-8444-555555555555", "kind": kind, "local_id": local,
            "row_sha256": digest(local)}


@pytest.mark.parametrize("shown", [True, False])
def test_a_failure_summary_ref_resolves_as_a_typed_citation(shown):
    from trex.evidence_refs import normalize_input_references
    ref = _ref("worker_completion_complexa_beam_0")
    rows = [["complexa_beam", "oom", "CUDA out of memory", "route::beam", .5, 0, 0, ref if shown else None]]
    payload = {"task_context": {"profile": "structural_campaign", "detail_refs": []},
               "evidence": {"execution_failure_summary": {
                   "families": {}, "recent": {"columns": list(FAILURE_COLUMNS), "rows": rows,
                                              "shown": 1, "available": 1}}}}
    key = RecordRef(**ref).key
    fixed, _, invalid = normalize_input_references({"evidence_refs": [ref]}, json.dumps(payload), {key})
    if shown:
        assert not invalid and fixed["evidence_refs"] == [key]
    else:
        assert invalid == ["unresolved_typed_evidence_ref:" + key]


def test_the_operations_facet_lists_the_failure_summary():
    from trex import diagnostic_view
    from trex.context_profiles import SHARED_EVIDENCE
    body = {"task_context": {"context_efficiency_profile": SHARED_EVIDENCE},
            "evidence": {"execution_failure_summary": {"families": {"complexa_beam": {"dispatch_failures": 1}}}}}
    diagnostic_view.refresh(body)
    facet, = [f for f in body["diagnostics"]["facets"] if f["facet"] == "operations_output"]
    assert "input:evidence.execution_failure_summary" in facet["fact_refs"]
