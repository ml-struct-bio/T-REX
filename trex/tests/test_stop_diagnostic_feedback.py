"""Stopped-worker diagnostics survive archive reread and current role inputs.

Providers/processes are fakes. Controller result writing, archive, summary and
role request construction are real; no native/model behavior is qualified here.
"""
import hashlib
import json
import socket
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from trex import controller, planner, supervisor
from trex.archive import Archive
from trex.evidence_reducer import _family_signals
from trex.execution import campaign_runtime as runtime
from trex.execution.failure_evidence import classify_worker_failure, summarize_failures
from trex.execution_diagnostics import with_failure_counts
from trex.schemas import EvidenceSummary, ResultRecord
from trex.tests.fixtures.campaign_control import campaign, bridge
from trex.tests.fixtures.target_neutral_campaign import target_campaign
from trex.tests.fixtures.role_dialogue import reply
from trex.tests.fixtures.controller_integration_failure_reproductions import record, slot_at
from trex.tests.fixtures.event_driven_controller import _record_frozen_runtime
from trex.tests.fixtures.failure_evidence_native_launch_errors import event
from trex.tests.fixtures.planner_reply import planner_reply


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("This diagnostic must not call the network")
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)


@pytest.mark.parametrize("reason,category", [
    ("resource_lease_expired:fixture", "resource_limit"),
    ("resource_watch_unavailable:fixture", "resource_limit"),
    ("scientific_stop:fixture", "scientific_stop"),
    ("operator_shutdown", "operator_interrupt"),
])
def test_stop_without_parser_error_does_not_infer_log_cause(tmp_path, monkeypatch, reason, category):
    slot = slot_at(tmp_path)
    slot.interruption_reason = reason
    log = tmp_path / "selected.log"
    log.write_text("CUDA out of memory: not the controller stop cause\n")
    slot.proc._trex_worker_log_path = log
    monkeypatch.setattr("trex.execution.failure_evidence._native_error_event",
                        lambda *args: pytest.fail("Intentional stop reclassified from a native event"))
    bins, artifacts = classify_worker_failure(slot, return_code=-15)
    assert bins["failure_category"] == category and bins["failure_excerpt"] == reason
    assert "secondary_parser_error" not in bins
    assert artifacts["worker_log"] == str(log)
    assert artifacts["failure_log_tail_sha256"] == hashlib.sha256(log.read_bytes()).hexdigest()


@pytest.mark.parametrize("state", ["missing", "unreadable", "empty"])
def test_unavailable_explicit_log_does_not_borrow_another_file(tmp_path, monkeypatch, state):
    slot = slot_at(tmp_path)
    slot.interruption_reason = "resource_lease_expired:fixture"
    explicit = tmp_path / "explicit.log"
    (tmp_path / "worker.log").write_text("CUDA out of memory: unrelated alternate\n")
    if state != "missing":
        explicit.write_text("" if state == "empty" else "selected log")
    slot.proc._trex_worker_log_path = explicit
    original = Path.open

    def open_selected(path, *args, **kwargs):
        if path == explicit and state == "unreadable":
            raise PermissionError("fixture: selected log unreadable")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_selected)
    bins, artifacts = classify_worker_failure(slot, return_code=-15, parser_error="ValueError: output row")
    assert bins["failure_category"] == "resource_limit"
    assert bins["secondary_parser_error"] == "ValueError: output row"
    assert "worker_log" not in artifacts and "failure_log_tail_sha256" not in artifacts
    if state == "empty":
        assert "failure_diagnostic_read_error" not in bins
    else:
        assert ("FileNotFoundError" if state == "missing" else "PermissionError") in bins["failure_diagnostic_read_error"]


def test_native_primary_and_secondary_parser_remain_distinct_in_summary(tmp_path):
    slot = slot_at(tmp_path)
    events = tmp_path / "events.jsonl"
    slot.proc._trex_progress_path = events
    slot.proc._trex_progress_protocol_id = "protocol"
    events.write_text(json.dumps(event(candidate_id=slot.cand.candidate_id)) + "\n")
    bins, artifacts = classify_worker_failure(slot, return_code=1, parser_error="ValueError: rewards CSV")
    original = replace(record(slot), exit_status="nonzero_exit", bins=bins, artifacts=artifacts)
    before = deepcopy(original)
    counts, [recent] = summarize_failures([original])
    assert counts == {"runtime_cuda": 1}
    assert bins["failure_certainty"] == "native_error_event" and bins["failure_phase"] == "af2_score"
    assert recent["excerpt"] == (
        f"Primary diagnostic: {bins['failure_excerpt']}\nSecondary parser error: ValueError: rewards CSV")
    assert original == before


def test_primary_parser_error_is_not_repeated_as_secondary(tmp_path):
    slot = slot_at(tmp_path)
    bins, artifacts = classify_worker_failure(slot, return_code=1, parser_error="ValueError: only error")
    row = replace(record(slot), exit_status="nonzero_exit", bins=bins, artifacts=artifacts)
    counts, [recent] = summarize_failures([row])
    assert counts == {"parser": 1}
    assert "secondary_parser_error" not in bins
    assert recent["excerpt"] == "ValueError: only error"


@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("reason,category", [
    ("resource_lease_expired:fixture", "resource_limit"),
    ("scientific_stop:fixture", "scientific_stop"),
])
@pytest.mark.parametrize("long_error", [False, True])
def test_archived_stop_diagnostic_reaches_current_provider(
        campaign, target_campaign, monkeypatch, tmp_path, role, reason, category, long_error):
    adapter, evidence = campaign
    target_campaign(adapter.target.target_id)
    slot = slot_at(tmp_path)
    slot.cand = replace(slot.cand, method_family="proteinmpnn_redesign")
    _record_frozen_runtime(slot.out_dir,slot.cand)
    slot.proc.returncode = -15
    slot.interruption_reason = reason
    log = tmp_path / "exact-worker.log"
    log.write_text("CUDA out of memory: log alone must not change the stop classification\n")
    slot.proc._trex_worker_log_path = log
    parser_error = "ValueError: " + ("detail " * 60 if long_error else "") + "PARSER_END"
    with monkeypatch.context() as patch:
        patch.setattr(controller.time, "time", lambda: 136.)
        for _ in range(2):
            controller._append_parse_failed_dispatch_record(
                adapter.archive, slot, parser_error, target_id=adapter.target.target_id)

    # Reopen raw records rather than building prompts from in-memory bins.
    adapter.archive = Archive(adapter.archive.root)
    rows = list(adapter.archive.iter_records(ResultRecord))
    failures = [row for row in rows if row.exit_status == "interrupted"]
    assert len(failures) == 1
    failure = failures[0]
    assert failure.gpu_h == pytest.approx(.01)
    assert failure.bins["failure_category"] == category
    assert failure.bins["secondary_parser_error"] == parser_error
    assert failure.artifacts["worker_log"] == str(log)
    evidence = replace(evidence, tick_id="failure_feedback_tick", task_context={},
                       execution_realization=with_failure_counts(evidence.execution_realization, rows),
                       )
    adapter.archive.append(evidence)
    evidence = next(row for row in Archive(adapter.archive.root).iter_records(EvidenceSummary)
                    if row.tick_id == "failure_feedback_tick")
    evidence = runtime.project_evidence(adapter, evidence, slots=2)

    client = Mock()
    monkeypatch.setenv("TREX_LLM_AUDIT_DIR", str(tmp_path / "inputs"))
    if role == "planner":
        client.chat.return_value = reply(planner_reply(rationale="Offline fixture"))
        monkeypatch.setattr(planner, "create_client", lambda *args, **kwargs: client)
        output = planner.call_planner(evidence, [], [], tick_id_int=2)
    else:
        client.chat.return_value = reply(
            {"abstain": True, "confidence": .7, "mode_mixture": {"exploit": 0, "rescue": 0, "explore": 1},
             "candidate_decisions": [], "actions": [], "rationale": "Offline fixture"})
        monkeypatch.setattr(supervisor, "create_client", lambda *args, **kwargs: client)
        output = supervisor.call_supervisor(evidence, [], [])
    assert output.valid, output.fail_reason
    assert client.chat.call_count == 1
    audit = output.usage["input_artifact"]
    exact = Path(audit["path"]).read_bytes()
    assert hashlib.sha256(exact).hexdigest() == audit["sha256"]
    sent = json.loads(json.loads(exact)["messages"][0]["content"])
    from trex.llm.decision_sharing import expand
    from trex.execution_diagnostics import FAILURE_COLUMNS
    from trex.tests.test_dispatch_feedback_delivery import _frozen
    shown = expand(sent)["evidence"]
    # execution_realization is report-only: the provider sees its failure summary line,
    # and the frozen summary row keeps the whole stop diagnostic.
    assert "execution_realization" not in shown
    summary = shown["execution_failure_summary"]
    assert summary["families"]["proteinmpnn_redesign"]["failure_categories"] == {category: 1}
    [line] = [dict(zip(FAILURE_COLUMNS, row)) for row in summary["recent"]["rows"]
              if row[0] == "proteinmpnn_redesign"]
    assert line["outcome"] == category and line["reason"] == f"Controller stop reason: {reason}"
    assert line["ref"]["local_id"] == failure.result_id
    [source] = _frozen(adapter, evidence.task_context)
    execution = source["row"]["execution_realization"]
    health = execution["by_family"]["proteinmpnn_redesign"]
    assert health["failure_categories"] == {category: 1}
    [recent] = [example["failure"] for example in execution["work_records"]["entries"]
                if example.get("family") == "proteinmpnn_redesign" and example.get("failure") is not None]
    assert "recent_failures" not in health
    assert recent["detail_ref"]["local_id"] == failure.result_id and recent["category"] == category
    assert recent["phase"] == failure.bins["failure_phase"]
    assert recent["certainty"] == failure.bins["failure_certainty"]
    assert recent["excerpt"] == f"Controller stop reason: {reason}\nSecondary parser error: {parser_error}"
    assert recent["worker_log"] == str(log)
    assert recent["log_tail_sha256"] == hashlib.sha256(log.read_bytes()).hexdigest()
    assert "CUDA out of memory" not in recent["excerpt"]
    if long_error:
        assert len(recent["excerpt"]) > 400 and recent["excerpt"].endswith("PARSER_END")
