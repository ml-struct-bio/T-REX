"""Exact worker failures and settings survive storage and ordinary role inputs.

Workers and providers are synthetic. Archive writing, summary reduction, frozen
snapshot rows and role-input construction are real. These tests do not qualify a native
method, target, model reasoning or the compact retention policy (tested separately).
"""
import time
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
from trex.execution_diagnostics import with_failure_counts
from trex.execution.failure_evidence import summarize_failures
from trex.execution import campaign_runtime as runtime
from trex.execution.worker_accounting import append_charged_result
from trex.identity import digest
from trex.llm.context_limits import context_limits
from trex.llm.decision_sharing import expand as expand_decision_values
from trex.llm.context_packing import request_bytes
from trex.output_parsers.native_ledger import LEDGER_FILENAME, LEDGER_SCHEMA
from trex.schemas import DispatchRecord, EvidenceSummary, ResultRecord, to_jsonable
from trex.tests.fixtures.controller_integration_failure_reproductions import record, slot_at
from trex.tests.fixtures.event_driven_controller import _record_frozen_runtime
from trex.tests.fixtures.role_dialogue import reply
from trex.tests.fixtures.campaign_control import campaign, bridge
from trex.tests.fixtures.target_neutral_campaign import target_campaign
from trex.tests.fixtures.planner_reply import planner_reply


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("This feedback test must not call the network")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)


def _slot(directory, name, metadata):
    directory.mkdir()
    slot = slot_at(directory)
    slot.cand = replace(slot.cand, candidate_id=name, method_family="proteinmpnn_redesign")
    _record_frozen_runtime(slot.out_dir,slot.cand)
    if metadata is not None:
        from trex.execution.worker_accounting import launch_key
        (directory / "launch_configuration.json").write_text(json.dumps({**metadata,
            "candidate_id":slot.cand.candidate_id,"worker_launch_key":launch_key(slot)}))
    slot.proc._trex_worker_log_path = directory / "selected-worker.log"
    return slot


def _metadata(requested, effective):
    return {
        "requested_config": {"num_sequences": requested},
        "effective_config": {"num_sequences": effective},
        "effective_config_scope": "synthetic recorded native overrides",
        "effective_memory_environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"},
    }


from trex.tests.fixtures.failure_execution_feedback import _call_role  # noqa: F401


@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("last_config", ["recorded", "missing"])
def test_stored_execution_scoped_failures_reach_both_roles(
        campaign, target_campaign, monkeypatch, tmp_path, role, last_config):
    adapter, evidence = campaign
    target_campaign(adapter.target.target_id)
    initial_rows = list(adapter.archive.iter_records(ResultRecord))
    initial_cost = sum(row.gpu_h for row in initial_rows)

    a_config, b_config, c_config = _metadata(8, 4), _metadata(3, 2), _metadata(5, 1)
    a = _slot(tmp_path / "failed-a", "failure-config-a", a_config)
    a.proc.returncode = 1
    a.proc._trex_worker_log_path.write_text("CUDA out of memory: recorded setup A\n")
    native = {
        "schema": LEDGER_SCHEMA,
        "summary": {
            "diagnosis": {
                "classification": "zero_finals_native_rejection_and_unfinished",
                "reasons": ["native_filter_rejection", "unfinished_trajectory"]},
            "finals": {"total": 0, "by_eligibility": {}},
            "trajectories": {"completed": 2, "unfinished": 1},
        },
    }
    (a.out_dir / LEDGER_FILENAME).write_text(json.dumps(native))
    with monkeypatch.context() as patch:
        patch.setattr(controller.time, "time", lambda: 136.)
        for _ in range(2):
            controller._append_parse_failed_dispatch_record(
                adapter.archive, a, "ValueError: A reward output unavailable",
                target_id=adapter.target.target_id)

    # A successful, different configuration between failures must never be paired
    # with the next error merely because the independent lists have different orders.
    b = _slot(tmp_path / "success-b", "successful-config-b", b_config)
    success = replace(
        record(b, rid="successful-intervening-result", cost=.004),
        target_id=adapter.target.target_id, method_family="proteinmpnn_redesign")
    assert append_charged_result(adapter.archive, b, success, observed_at=time.time())
    assert not append_charged_result(adapter.archive, b, success, observed_at=time.time())

    c = _slot(
        tmp_path / "failed-c", "failure-config-c",
        c_config if last_config == "recorded" else None)
    c.proc.returncode = 0
    c.proc._trex_worker_log_path.write_text("Worker completed without a parseable row\n")
    with monkeypatch.context() as patch:
        patch.setattr(controller.time, "time", lambda: 136.)
        for _ in range(2):
            controller._append_parse_failed_dispatch_record(
                adapter.archive, c, "ValueError: C invalid output schema",
                target_id=adapter.target.target_id)

    adapter.archive = Archive(adapter.archive.root)
    rows = list(adapter.archive.iter_records(ResultRecord))
    assert len(rows) == len(initial_rows) + 3
    assert sum(row.gpu_h for row in rows) == pytest.approx(initial_cost + .024)
    assert len([row for row in adapter.archive.iter_records(DispatchRecord)
                if row.status == "parse_failed"]) == 2
    failures = {row.parent_ids[0]: row for row in rows if row.bins.get("failure_category")}
    assert set(failures) == {a.cand.candidate_id, c.cand.candidate_id}
    assert failures[a.cand.candidate_id].bins["failure_category"] == "oom"
    assert failures[c.cand.candidate_id].bins["failure_category"] == "parser"
    assert all("failure_interpretation" not in row.bins for row in failures.values())
    assert failures[a.cand.candidate_id].bins["secondary_parser_error"] == (
        "ValueError: A reward output unavailable")
    archived_before = [to_jsonable(row) for row in rows]

    # Files may change after a run; feedback must use the recorded configuration,
    # never reopen the path and silently reinterpret old failures as a new setup.
    for slot in (a, b, c):
        (slot.out_dir / "launch_configuration.json").write_text(
            json.dumps(_metadata(99, 98)))

    evidence = replace(
        evidence, tick_id="execution_failure_feedback", task_context={},
        execution_realization=with_failure_counts(evidence.execution_realization, rows),
        )
    adapter.archive.append(evidence)
    restored = next(row for row in Archive(adapter.archive.root).iter_records(EvidenceSummary)
                    if row.tick_id == evidence.tick_id)
    _, stored_failures = summarize_failures([row for row in rows if row.method_family == "proteinmpnn_redesign"])
    assert restored.execution_realization["by_family"]["proteinmpnn_redesign"]["failure_categories"] == {"oom": 1, "parser": 1}
    assert [row["result_id"] for row in stored_failures] == [
        failures[a.cand.candidate_id].result_id, failures[c.cand.candidate_id].result_id]
    for summary, failed in zip(stored_failures, (failures[a.cand.candidate_id],
                                               failures[c.cand.candidate_id])):
        assert summary["result_sha256"] == digest(to_jsonable(failed))
        assert summary["execution"]["launch_key"] == failed.bins["worker_launch_key"]
    stored_before = deepcopy(restored)
    evidence = runtime.project_evidence(adapter, restored, slots=2)
    assert evidence.task_context["profile"] == "structural_campaign"
    sent, audit, output = _call_role(role, evidence, monkeypatch, tmp_path)

    # execution_realization is report-only: the role sees each failure's category, first
    # reason line and result ref in the failure summary; the frozen summary row keeps the rest.
    from trex.execution_diagnostics import FAILURE_COLUMNS, FAILURE_REASON_CHARS
    from trex.tests.test_dispatch_feedback_delivery import _frozen
    view = expand_decision_values(sent)["evidence"]
    assert "execution_realization" not in view
    summary = view["execution_failure_summary"]
    assert summary["families"]["proteinmpnn_redesign"]["failure_categories"] == {"oom": 1, "parser": 1}
    lines = {line["ref"]["local_id"]: line for line in
             (dict(zip(FAILURE_COLUMNS, row)) for row in summary["recent"]["rows"])
             if line["family"] == "proteinmpnn_redesign"}
    assert set(lines) == {row["result_id"] for row in stored_failures}
    for row in stored_failures:
        assert lines[row["result_id"]]["outcome"] == row["category"]
        assert lines[row["result_id"]]["reason"] == row["excerpt"].strip().splitlines()[0][:FAILURE_REASON_CHARS]
    [frozen] = _frozen(adapter, evidence.task_context)
    execution = frozen["row"]["execution_realization"]
    health = execution["by_family"]["proteinmpnn_redesign"]
    assert health["failure_categories"] == {"oom": 1, "parser": 1}
    assert "recent_failures" not in health
    assert "effective_configurations" not in health
    selected = [row for row in execution["work_records"]["entries"] if row.get("family")=="proteinmpnn_redesign"]
    by_result = {item["failure"]["detail_ref"]["local_id"]: item["failure"]
                 for item in selected if item.get("failure") is not None}
    assert set(by_result) == {row["result_id"] for row in stored_failures}
    # Presentation is newest execution first; source equality is independent of order.
    shown = [by_result[row["result_id"]] for row in stored_failures]
    expected_configs = [a_config, c_config if last_config == "recorded" else None]
    expected_status = ["recorded", last_config]
    for item, source, config, status in zip(shown, stored_failures, expected_configs, expected_status):
        assert item["execution"]["configuration_status"] == status
        assert item["execution"]["configuration"] == config
        assert item["execution"]["launch_key"] == source["execution"]["launch_key"]
        assert item["excerpt"] == source["excerpt"]
        assert item["phase"] == source["phase"] and item["certainty"] == source["certainty"]
        assert "result_sha256" not in item and "source_unavailable" not in item
        ref = item["detail_ref"]
        assert ref["archive_id"] == adapter.origin and ref["kind"] == "result"
        assert ref["local_id"] == source["result_id"] and ref["row_sha256"] == source["result_sha256"]
        resolved = {"ref": ref, "row": runtime.load_snapshot(adapter, evidence.task_context["snapshot_id"]).resolve(
            runtime.RecordRef(**ref))}
        assert resolved["ref"] == ref
        assert digest(resolved["row"]) == ref["row_sha256"]
        recorded_config = resolved["row"]["bins"].get("effective_launch_config")
        assert (json.loads(recorded_config) if recorded_config is not None else None) == config
        assert resolved["row"]["bins"]["failure_category"] == item["category"]
    assert shown[0]["native_diagnostics"] == {
        "classification": native["summary"]["diagnosis"]["classification"],
        "reasons": "native_filter_rejection,unfinished_trajectory",
        "finals": native["summary"]["finals"],
        "trajectories": native["summary"]["trajectories"],
    }
    assert "native_diagnostics" not in shown[1]
    assert "CUDA out of memory: recorded setup A" in shown[0]["excerpt"]
    assert "A reward output unavailable" in shown[0]["excerpt"]
    assert "C invalid output schema" in shown[1]["excerpt"]
    assert all(row["execution"]["configuration"] != b_config for row in shown)
    assert restored == stored_before
    assert [to_jsonable(row) for row in Archive(adapter.archive.root).iter_records(ResultRecord)] == archived_before

    # Record observed presentation overhead without changing or bypassing the limit.
    sent_bytes = request_bytes(audit["system"], audit["messages"][0]["content"])
    ceiling = context_limits(evidence.task_context["profile"])["max_request_bytes"]
    assert sent_bytes <= ceiling
    (tmp_path / "failure-feedback-input-size.json").write_text(json.dumps({
        "role": role, "config_case": last_config,
        "sent_request_bytes": sent_bytes, "max_request_bytes": ceiling,
        "packing_changed": output.usage["context_packing"].get("changed"),
        "scope": "Synthetic ordinary role input; not a retention-policy or throughput claim",
    }, indent=2))
