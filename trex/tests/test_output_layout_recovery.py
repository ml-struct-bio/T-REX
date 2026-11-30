"""Worker-local and historical external Complexa paths retain restart identity.

CPU fixtures exercise actual receipt, parser, archival and cost-recovery code;
no backend process, predictor, provider or GPU is launched.
"""
import time
import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from trex import controller
from trex.archive import Archive
from trex.dispatch_outcomes import dispatch_mode, unambiguous_launch_index
from trex.execution.worker_accounting import append_charged_result, launch_key, terminal_result_id
from trex.execution.worker_receipts import observe_worker, receipt_path, restore_dispatch_records, valid_receipt
from trex.schemas import DispatchRecord, LaunchDecision, ResultRecord
from trex.tests.fixtures.worker_supervision import FakeProcess, _worker_slot


@pytest.fixture(autouse=True)
def isolated_profiles(monkeypatch):
    monkeypatch.setenv("TREX_AF2_PROTOCOL", "af2_legacy_refold")
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", "canonical_af2_binder_aligned")
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.setenv("TREX_POLICY_MODE", "legacy_su")
    monkeypatch.setenv("TREX_REQUIRE_ESMFOLD2", "0")
    monkeypatch.delenv("TREX_TARGET_CONTEXT", raising=False)
    monkeypatch.setattr(controller, "TARGET_PDB_PATH", None)


@pytest.fixture(params=["historical_external", "worker_local"])
def layout(tmp_path, request):
    archive = Archive(tmp_path / "run" / "archive")
    worker = archive.root / "worker_outputs" / "tick001_complexa_fixture"
    worker.mkdir(parents=True)
    if request.param == "historical_external":
        backend = tmp_path / "backend_checkout"
        backend.mkdir()
        # Preserve a recorded symlink spelling, not its newly resolved target:
        # the literal output path participates in the worker accounting key.
        alias = tmp_path / "backend_alias"
        alias.symlink_to(backend, target_is_directory=True)
        native = alias / "inference" / "search_binder_local_pipeline_fixture_run1"
    else:
        native = worker / "inference" / "search_binder_local_pipeline_fixture_run1"
    native.mkdir(parents=True)
    progress = worker / "trex_progress.jsonl"
    progress.write_text("")
    log = worker / "worker.log"
    log.write_text("fixture worker output\n")
    slot = _worker_slot("complexa_beam", FakeProcess(return_code=0), launched_at=100.0)
    (native / "launch.json").write_text(json.dumps({"candidate_id":slot.cand.candidate_id,"family":slot.cand.method_family,"method_definition":{"family":slot.cand.method_family,"runtime_bucket_id":"fixture"}}))
    slot.out_dir = native
    slot.tick_id = "tick001"
    slot.proc._trex_progress_path = progress
    slot.proc._trex_worker_log_path = log
    slot.proc._trex_progress_protocol_id = "fixture-protocol"
    started = DispatchRecord(
        "dispatch-original", slot.tick_id, slot.cand.candidate_id, "started",
        launch_id="launch-original", worker_slot=str(slot.slot_id), gpu_id=slot.gpu_id,
        output_dir=str(native), worker_started_at=slot.launched_at, attempt=2,
        progress_path=str(progress), worker_log_path=str(log),
        progress_protocol_id="fixture-protocol", method_family=slot.cand.method_family,
    )
    slot.dispatch_record = started
    archive.append(slot.cand)
    return archive, worker, slot, started


def _target():
    return SimpleNamespace(target_id="fixture", chain_ids=["A"], hotspots=[])


def _assert_second_recovery_unchanged(archive):
    names = ("dispatch_records.jsonl", "result_records.jsonl", controller.RECOVERED_DISPATCHES_FILE)
    before = {name: (archive.root / name).read_bytes() for name in names}
    controller._recover_worker_outputs(archive, _target(), [0])
    assert {name: (archive.root / name).read_bytes() for name in names} == before


@pytest.mark.parametrize("return_code", [0, None], ids=["completed", "interrupted"])
def test_recovery_keeps_native_path_worker_receipt_result_id_and_cost(layout, monkeypatch, return_code):
    archive, worker, slot, started = layout
    archive.append(started)
    csv = slot.out_dir / "rewards_search_binder_local_pipeline_0.csv"
    # A final observation lacking structure/metrics stays incomplete; it is
    # sufficient to verify parsing and accounting without scientific fixtures.
    csv.write_text("pdb_path,sample_type\n,final\n")
    observe_worker(slot, now=136.0, return_code=return_code)
    receipt = worker / "trex_worker_state.json"
    recorded = json.loads(receipt.read_text())
    assert receipt_path(slot) == receipt
    assert not (slot.out_dir / "trex_worker_state.json").exists()
    assert recorded["output_dir"] == started.output_dir
    assert recorded["worker_launch_key"] == launch_key(slot)
    assert valid_receipt(recorded, slot)
    originals = {path: path.read_bytes() for path in (receipt, csv, worker / "worker.log")}
    parse = Mock(wraps=controller.parse_complexa_output)
    monkeypatch.setattr(controller, "parse_complexa_output", parse)
    monkeypatch.setattr(controller, "_fence_started_dispatch_for_recovery", lambda _: True)

    controller._recover_worker_outputs(archive, _target(), [0])
    rows = list(archive.iter_records(ResultRecord))
    material = (f"fixture::{slot.cand.candidate_id}::{slot.tick_id}::"
                f"{slot.out_dir.name}::0::")
    expected_result = hashlib.sha256(material.encode()).hexdigest()[:16]
    final = [row for row in rows if row.result_id == expected_result]
    assert len(final) == 1
    assert final[0].parent_ids == [slot.cand.candidate_id]
    assert final[0].metrics == {} and final[0].artifacts == {}
    assert {row.bins["worker_launch_key"] for row in rows} == {launch_key(slot)}
    assert sum(row.gpu_h for row in rows) == pytest.approx(.01)
    assert parse.call_count == 1 and str(parse.call_args.args[0]) == started.output_dir
    assert list(archive.iter_records(DispatchRecord))[0] == started
    assert controller._recovered_dispatch_ids(archive) == {started.dispatch_id}
    index = json.loads((archive.root / controller.RECOVERED_DISPATCHES_FILE).read_text())
    assert index["worker_receipt"] == str(receipt)
    assert {path: path.read_bytes() for path in originals} == originals
    _assert_second_recovery_unchanged(archive)
    assert parse.call_count == 1


def test_missing_dispatch_restores_once_from_worker_receipt_with_nested_native_output(layout):
    archive, worker, slot, started = layout
    observe_worker(slot, now=136.0, return_code=0)
    receipt = worker / "trex_worker_state.json"
    before_receipt = receipt.read_bytes()
    restore_dispatch_records(archive)
    assert list(archive.iter_records(DispatchRecord)) == [started]
    before_dispatch = (archive.root / "dispatch_records.jsonl").read_bytes()
    restore_dispatch_records(archive)
    assert (archive.root / "dispatch_records.jsonl").read_bytes() == before_dispatch
    assert receipt.read_bytes() == before_receipt
    assert json.loads(before_receipt)["worker_launch_key"] == launch_key(slot)


def test_parser_failure_recovery_keeps_original_selection_path_and_partial_cost(layout, monkeypatch):
    archive, worker, slot, started = layout
    archive.append(LaunchDecision("launch-original", "selection-original", slot.cand.candidate_id,
                                  "selected", mode="explore", system_reason=None))
    archive.append(LaunchDecision("launch-later", "selection-later", slot.cand.candidate_id,
                                  "selected", mode="rescue", system_reason=None))
    archive.append(started)
    prior = ResultRecord("partial-result", [slot.cand.candidate_id], "fixture", slot.cand.method_family,
                          {},   .004, "ok")
    append_charged_result(archive, slot, prior, observed_at=time.time())
    observe_worker(slot, now=136.0, return_code=0)
    launch_bytes = (archive.root / "launch_decisions.jsonl").read_bytes()
    receipt_bytes = (worker / "trex_worker_state.json").read_bytes()
    parse = Mock(side_effect=ValueError("fixture unreadable native row"))
    monkeypatch.setattr(controller, "parse_complexa_output", parse)
    monkeypatch.setattr(controller, "_fence_started_dispatch_for_recovery", lambda _: True)

    controller._recover_worker_outputs(archive, _target(), [0])
    dispatches = list(archive.iter_records(DispatchRecord))
    assert dispatches[0] == started
    [failed] = [row for row in dispatches if row.status == "parse_failed"]
    assert failed.launch_id == "launch-original" and dispatch_mode(failed, unambiguous_launch_index(archive.iter_records(LaunchDecision))) == "explore"
    assert failed.attempt == 2 and failed.output_dir == started.output_dir
    assert failed.dispatch_id == terminal_result_id(slot, 0.0, "parse_dispatch")
    rows = list(archive.iter_records(ResultRecord))
    [failure] = [row for row in rows if row.result_id != "partial-result"]
    assert failure.result_id == terminal_result_id(slot, .01, "parsefail")
    assert failure.gpu_h == pytest.approx(.006)
    assert failure.bins["failure_category"] == "parser"
    assert {row.bins["worker_launch_key"] for row in rows} == {launch_key(slot)}
    assert sum(row.gpu_h for row in rows) == pytest.approx(.01)
    assert parse.call_count == 1 and str(parse.call_args.args[0]) == started.output_dir
    assert (archive.root / "launch_decisions.jsonl").read_bytes() == launch_bytes
    assert (worker / "trex_worker_state.json").read_bytes() == receipt_bytes
    _assert_second_recovery_unchanged(archive)
    assert parse.call_count == 1


def test_receipt_cannot_rebind_an_old_launch_to_a_different_output_path(layout):
    _, worker, slot, _ = layout
    observe_worker(slot, now=136.0, return_code=0)
    receipt = json.loads((worker / "trex_worker_state.json").read_text())
    moved = replace(slot, out_dir=slot.out_dir.parent / "replacement")
    assert not valid_receipt(receipt, moved)
    assert launch_key(moved) != launch_key(slot)
