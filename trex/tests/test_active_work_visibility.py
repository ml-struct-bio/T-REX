"""Operational presentation and read-only trace, not model-quality qualification."""
import copy
import hashlib
import json
import os
from types import SimpleNamespace

import pytest

from trex.execution.active_work import native_progress, project, TAIL_BYTES
from trex.execution.resource_watch import kill_slack_s
from trex.reporting.active_work import input_work, review_view, completion_capture
from trex.tests.fixtures.campaign_control import campaign, bridge  # noqa: F401


def dispatch(root=None, **kwargs):
    return dict(candidate_id="p", status="started", worker_started_at=1000.,
                method_family="pxdesign", output_dir=str(root) if root else None, **kwargs)


def batches(**kwargs):
    return {"p": dict(dispatch_state="claimed", cap_gpu_h=1., lease_expires_at=9000., **kwargs)}


@pytest.mark.parametrize("expiry,allocation,deadline", [(9000., 10000., 4600.), (4000., 10000., 4000.), (9000., 3000., 3000.)])
def test_time_matches_watcher_minimum_and_slack(expiry, allocation, deadline):
    state = batches(); state["p"]["lease_expires_at"] = expiry
    before = copy.deepcopy(state)
    result = project(state, [dispatch()], review_batch_ids=["p"], now=2000., allocation_deadline=allocation)
    assert result["items"]["p"]["termination_starts_in_s"] == pytest.approx(deadline-kill_slack_s(3600)-2000)
    row = result["items"]["p"]
    assert row["elapsed_s"] == 1000.
    assert row["elapsed_worker_gpu_h"] == pytest.approx(1000 / 3600)
    assert row["cap_gpu_h"] == 1.
    assert row["termination_starts_at"] == pytest.approx(deadline-kill_slack_s(3600))
    assert result["review_due_batch_ids"] == ["p"]
    assert state == before  # does not extend, stop, charge or change review cadence


def test_running_repeat_identifies_its_source_in_the_existing_work_view():
    origin = {"source_candidate_id": "generator-1", "receipt_ref": {"local_id": "founder-1"}}
    projected = project(batches(su_repeat_origin=origin), [dispatch()], now=2000.)
    assert projected["items"]["p"]["su_repeat_of"] == {"candidate_id": "generator-1", "su_result_id": "founder-1"}
    assert "su_repeat_of" not in project(batches(), [dispatch()], now=2000.)["items"]["p"]


def test_unstarted_closed_history_and_requested_stop():
    state = batches(stop_requested=True)
    state["queued"] = {"dispatch_state": "reserved", "cap_gpu_h": 3, "lease_expires_at": 9000}
    state.update({str(i): {"dispatch_state": "complete"} for i in range(500)})
    result = project(state, [dispatch()], review_batch_ids=["queued"], now=2000.)
    assert set(result["items"]) == {"p", "queued"}
    assert result["items"]["queued"]["termination_starts_in_s"] is None
    assert result["items"]["queued"]["elapsed_s"] is None
    assert result["items"]["queued"]["elapsed_worker_gpu_h"] is None
    assert result["items"]["queued"]["termination_starts_at"] is None
    assert result["items"]["queued"]["cap_gpu_h"] == 3
    assert result["items"]["p"]["termination_starts_in_s"] == 0
    assert result["items"]["p"]["termination_starts_at"] == 2000.
    assert project(batches(), [], now=2000.)["items"]["p"]["started_at"] is None


@pytest.fixture
def native(tmp_path):
    (tmp_path/"launch.json").write_text(json.dumps({"candidate_id": "p", "family": "pxdesign"}))
    path = tmp_path/"native_pipeline.log"
    path.write_bytes(b"[Rank (118/500)]\nworking\n[Rank (119/500)]")  # partial event not trusted
    os.utime(path, (1800, 1800))
    return tmp_path, dispatch(tmp_path)


def test_native_started_is_not_completed_or_eta(native):
    root, row = native
    result = native_progress(row, now=2000.)
    assert result["last_started_item"] == 118 and result["total_items"] == 500
    assert result["eta_s"] is None and result["log_age_s"] == 200.
    assert "completed" not in result and len(result["tail_sha256"]) == 64
    assert "working" not in json.dumps(result)


@pytest.mark.parametrize("mode", ["missing", "foreign", "list", "old", "future", "oversize", "invalid_rank"])
def test_bad_native_artifacts_are_local_unknown(native, mode):
    root, row = native
    if mode == "missing": (root/"native_pipeline.log").unlink()
    if mode == "foreign": (root/"launch.json").write_text('{"candidate_id":"other","family":"pxdesign"}')
    if mode == "list": (root/"launch.json").write_text('[]')
    if mode == "old": os.utime(root/"native_pipeline.log", (500, 500))
    if mode == "future": os.utime(root/"native_pipeline.log", (3000, 3000))
    if mode == "oversize": (root/"launch.json").write_bytes(b" "*(TAIL_BYTES+1))
    if mode == "invalid_rank":
        (root/"native_pipeline.log").write_bytes(b"[Rank (501/500)]\n")
        os.utime(root/"native_pipeline.log", (1800, 1800))
    result = project(batches(), [row], now=2000.)["items"]["p"]
    assert result["native_progress"]["status"] == "unavailable"
    assert result["termination_starts_in_s"] > 0


def test_bounded_tail_and_unsupported_method(native):
    root, row = native
    (root/"native_pipeline.log").write_bytes(b"z"*(TAIL_BYTES*2)+b"\n[Rank (412/500)]\n")
    os.utime(root/"native_pipeline.log", (1800, 1800))
    assert native_progress(row, now=2000.)["last_started_item"] == 412
    assert native_progress({**row, "method_family":"proteinmpnn_redesign"}, now=2000.)["reason"] == "native_progress_not_supported"


@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("secondary", [False, True])
def test_active_view_survives_compact_core_and_packing(monkeypatch, role, secondary):
    from trex.tests.fixtures.retention_policy import role_body, PRODUCTION
    from trex.decision_context import core_view
    from trex.llm.context_packing import pack
    from trex.llm.retention_policy import classify
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    _, body, system = role_body(role, PRODUCTION)
    body["task_context"]["goal"]["secondary_goals"] = [
        {"id": "ph", "description": "Compare the same binder across pH conditions."},
        {"id": "mouse", "description": "Compare the same binder across human and mouse targets."},
    ] if secondary else []
    active = project(batches(), [dispatch()], now=2000., review_batch_ids=["p"])
    body["task_context"]["active_work"] = active
    core = core_view(body["task_context"], supervisor=role == "supervisor")
    assert core["active_work"] == active
    packed, _ = pack(body, system)
    assert json.loads(packed)["task_context"]["active_work"] == active
    assert classify("task_context.active_work") is not None


def test_review_attempt_adds_identity_without_changing_timer(tmp_path, monkeypatch):
    from trex.execution import campaign_runtime as runtime
    from trex.tests.fixtures.sequence_tranches import make_ledger, reserve
    ledger = make_ledger(tmp_path); reserve(ledger, "g")
    before = ledger.read()["batches"]["g"].copy()
    monkeypatch.setattr(runtime.time, "time", lambda: 2000.)
    runtime.mark_review_attempt(SimpleNamespace(ledger=ledger), ["g"], outcome="valid", tick_id="t_control")
    after = ledger.read()["batches"]["g"]
    assert after == {**before, "last_review_at": 2000.}
    events = [json.loads(x) for x in (tmp_path/"sequence_tranches.events.jsonl").read_text().splitlines()]
    assert events[-1]["payload"]["tick_id"] == "t_control"


def test_original_input_and_exact_review_subject_joins(tmp_path):
    from trex.llm.input_audit import read_call_inputs
    path = tmp_path/"input.json"
    active = project(batches(), [dispatch()], now=2000., review_batch_ids=["p"])
    path.write_text(json.dumps({"messages":[{"role":"user", "content":json.dumps({"task_context":{"archive_id":"origin", "active_work":active}})}]}))
    usage = {"context_calls": [{"input_artifact": {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}]}
    action = {"action":"extend", "subject_ref":{"kind":"batch", "local_id":"other"}}
    call = {"tick_id":"t", "active_work_inputs":input_work(*read_call_inputs(usage)), "response_text":json.dumps({"actions":[action]})}
    events = [{"event":"scientific_review_attempt", "payload":{"batch_ids":["p"]}},
              {"event":"scientific_review_attempt", "payload":{"batch_ids":["p"], "tick_id":"t"}}]
    completion = {"candidate_id":"p", "started_at":1000., "ended_at":4600., "termination_reason":"resource_lease_expired"}
    result = review_view(call, events, [dispatch()], [completion])
    assert len(result["review_attempt_events"]) == 1  # never nearest-time join legacy events
    subject = result["subjects"][0]
    assert subject["returned_subject_actions"] == []  # action for another batch is not an extension
    assert subject["eventual_completion"] == completion
    assert subject["work_seen_by_role"]["native_progress"]["status"] == "unavailable"
    assert review_view(call, [], [dispatch()], [{**completion, "started_at":999.}])["subjects"][0]["eventual_completion"] is None
    assert review_view(call, [], [dispatch(),dispatch()], [completion])["subjects"][0]["eventual_completion"] is None
    action["subject_ref"] = {"kind":"batch", "local_id":"p", "archive_id":"foreign"}
    call["response_text"] = json.dumps({"actions":[action]})
    assert review_view(call, [], [dispatch()], [completion])["subjects"][0]["returned_subject_actions"] == []
    action["subject_ref"]["archive_id"] = "origin"
    call["response_text"] = json.dumps({"actions":[action]})
    assert review_view(call, [], [dispatch()], [completion])["subjects"][0]["returned_subject_actions"] == [action]
    from trex.identity import digest
    call["response_text"] = '```json\n'+json.dumps({"actions":[action]})+'\n```'
    call["provider_usage"] = {"output_adapter_attempts":[{"raw_parsed_sha256":digest({"actions":[action]})}]}
    assert review_view(call, [], [dispatch()], [completion])["subjects"][0]["returned_subject_actions"] == [action]
    call["provider_usage"] = {}
    assert review_view(call, [], [dispatch()], [completion])["subjects"][0]["returned_subject_actions"] == []
    path.write_text('{}')
    assert input_work(*read_call_inputs(usage))[0]["status"] == "unavailable"


def test_completion_markers_readonly_missing_and_malformed(tmp_path):
    folder = tmp_path/"runtime_processes"; folder.mkdir()
    (folder/"partial.json").write_text('{')
    row = {"schema":"trex.process-completion.v1", "candidate_id":"p", "started_at":1000, "ended_at":2000}
    (folder/"valid.json").write_text(json.dumps(row))
    result = completion_capture(tmp_path)
    assert len(result) == 1 and result[0]["candidate_id"] == "p"
    assert len(result[0]["report_source_sha256"]) == 64


def test_context_projection_refresh_preserves_review_subject_without_action(campaign, monkeypatch):
    from dataclasses import replace
    from trex.execution import campaign_runtime as runtime
    from trex.execution.control_actions import refreshed_context
    from trex.schemas import DispatchRecord
    adapter, evidence = campaign
    adapter.ledger._mutate("fixture", {}, lambda state: state["batches"]["g"].update(
        dispatch_state="claimed", cap_gpu_h=1., lease_expires_at=9000.))
    adapter.archive.append(DispatchRecord("d", "original", "g", "started", method_family="pxdesign",
                                         worker_started_at=1000.))
    monkeypatch.setattr(runtime.time, "time", lambda: 2000.)
    monkeypatch.setenv("TREX_ALLOCATION_DEADLINE_EPOCH", "3000")
    before = adapter.ledger.read()
    context = runtime.project(adapter, evidence, control_only=True, slots=0, review_batch_ids=("g",))
    assert context["active_work"]["review_due_batch_ids"] == ["g"]
    assert context["active_work"]["items"]["g"]["termination_starts_in_s"] == pytest.approx(1000-kill_slack_s(3600))
    refreshed = refreshed_context(adapter, replace(evidence, task_context=context))
    assert refreshed.task_context["active_work"] == context["active_work"]
    assert adapter.ledger.read() == before
