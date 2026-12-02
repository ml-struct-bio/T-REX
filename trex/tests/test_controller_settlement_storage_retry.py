"""The whole parse -> archive -> settle boundary waits for storage.

CPU-only fixtures. A failed read or write of
controller-owned storage -- the failure record, archive and ledger reads, frozen copies,
the invalid-final sidecar, an observation receipt, the Complexa artifact copy -- is
retried: it never becomes a terminal failure, a sealed batch, a permanent invalid final
or a freed worker. A restart marks a dispatch recovered only when its output and ledger
settlement are verified, and a pending one stops the restart before anything is closed.
Genuine parser failures and missing native outputs keep their existing path.
"""
from trex.decision_rule_profiles import a5x_decision_rules
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex import controller
from trex.archive import Archive
from trex.campaign.runtime import WorkerSlot
from trex.execution import tranche_controller as tranche_controller_module
from trex.execution import tranches as tranches_module
from trex.execution.resource_watch import marker_path
from trex.execution.worker_accounting import SettlementPending, launch_key
from trex.execution.worker_receipts import observe_worker
from trex.execution.worker_supervision import supervise_worker_slots
from trex.identity import StorageWriteError, digest
from trex.observations import ingest
from trex.observations import ledger as observation_ledger
from trex.output_parsers.types import ParseError
from trex.schemas import DispatchRecord, ResultRecord
from trex.tests.fixtures.tranches_ledger_liveness import add_observation, dead_process
from trex.tests.fixtures.controller_settlement_write_failures import _finished, _native, _parse, _switch
from trex.tests.fixtures.tranche_controller import add_final, bridge, write_pdb  # noqa: F401 - pytest fixture
from trex.tests.fixtures.worker_supervision import _dependencies
from trex.tests.fixtures import fake_generator_plugin

from trex.tests.fixtures.controller_settlement_storage_retry import (  # noqa: F401
    EIO,
    _fail_text_reads,
    _marker,
    _rows,
    _dispatch,
    _claimed_L,
    _claimed_observation,
    _running_canary,
)


def _fail_reads(monkeypatch, archive, cls=ResultRecord):
    """Make ``archive.iter_records(cls)`` raise EIO while switched on."""
    real = archive.iter_records
    switch = {"on": True}
    def iter_records(record_cls, **kwargs):
        if switch["on"] and record_cls is cls:
            raise OSError(*EIO)
        return real(record_cls, **kwargs)
    monkeypatch.setattr(archive, "iter_records", iter_records)
    return switch


# ---------------------------------------------------------------- the failure record

@pytest.mark.parametrize("failing_file", ["dispatch_records.jsonl", "result_records.jsonl"])
def test_failure_record_storage_error_keeps_the_slot_and_the_retry_records_it_once(bridge, tmp_path, monkeypatch,
                                                                                   failing_file):
    adapter, candidate, _ = bridge
    adapter.archive._sequence_tranche_controller = adapter
    def malformed(*_args):
        raise RuntimeError("malformed native output")
    monkeypatch.setattr(fake_generator_plugin, 'parse_records', malformed)
    disk = _switch(monkeypatch, Archive, "_append_line", lambda _self, path, _line: Path(path).name == failing_file)
    slot = _finished(candidate, tmp_path / "out")
    dependencies = _dependencies(parse_worker_output=controller._parse_and_archive_worker_output,
                                 record_parse_failure=controller._append_parse_failed_dispatch_record)
    run = lambda now: supervise_worker_slots([slot], archive=adapter.archive, target=adapter.target,
                                             auto_chain_sequence=[0], dependencies=dependencies, clock=lambda: now)
    run(136.0)
    assert slot.busy
    disk["on"] = False
    run(500.0)
    assert not slot.busy
    assert len([d for d in adapter.archive.iter_records(DispatchRecord) if d.status == "parse_failed"]) == 1
    assert _rows(adapter.archive) == ["parsefail"]
    state = adapter.ledger.read()
    assert state["batches"]["g"]["batch_sealed"]
    archived = sum(r.gpu_h for r in adapter.archive.iter_records(ResultRecord))
    assert archived == pytest.approx(state["batches"]["g"]["charged_gpu_h"]) == pytest.approx(.01)


# ---------------------------------------------------------------- restart recovery

def test_restart_does_not_mark_an_unsettled_ledger_error_recovered(bridge, tmp_path, monkeypatch):
    adapter, action, oid, out = _claimed_L(bridge, tmp_path)
    slot = _finished(action, out)
    slot.tick_id = "tick001"
    observe_worker(slot, now=136.0, return_code=0)
    _dispatch(adapter.archive, slot)
    monkeypatch.setattr(controller, "_fence_started_dispatch_for_recovery", lambda d: True)
    def integrity_error(*_args, **_kwargs):
        raise ValueError("Terminal attempt replay changed measured cost")
    monkeypatch.setattr(adapter.ledger, "finish_evaluation", integrity_error)
    with pytest.raises(RuntimeError, match=r"Cannot resume: .*d1.*ValueError"):
        controller._recover_worker_outputs(adapter.archive, adapter.target, [0])
    assert not adapter.ledger.read()["obligations"][oid]["attempts"][-1].get("finish_sha256")
    assert "d1" not in controller._recovered_dispatch_ids(adapter.archive)
    assert not [r for r in adapter.archive.iter_records(ResultRecord) if r.result_id.startswith("worker_parsefail_")]


def test_restart_parser_failure_settled_by_the_ledger_is_still_recorded_and_recovered(bridge, tmp_path,
                                                                                       monkeypatch):
    """Guard: a genuine parser failure keeps its restart path (record + recovered)."""
    adapter, candidate, _ = bridge
    adapter.archive._sequence_tranche_controller = adapter
    slot = _finished(candidate, tmp_path / "out")
    slot.tick_id = "tick001"
    observe_worker(slot, now=136.0, return_code=0)
    _dispatch(adapter.archive, slot)
    monkeypatch.setattr(controller, "_fence_started_dispatch_for_recovery", lambda d: True)
    def malformed(*_args):
        raise RuntimeError("malformed native output")
    monkeypatch.setattr(fake_generator_plugin, 'parse_records', malformed)
    controller._recover_worker_outputs(adapter.archive, adapter.target, [0])
    index = [json.loads(line) for line in
             (adapter.archive.root / controller.RECOVERED_DISPATCHES_FILE).read_text().splitlines()]
    assert [(row["dispatch_id"], row["outcome"]) for row in index] == [("d1", "salvage_parse_failed")]
    batch = adapter.ledger.read()["batches"]["g"]
    assert batch["batch_sealed"] and _rows(adapter.archive) == ["parsefail"]
    assert sum(r.gpu_h for r in adapter.archive.iter_records(ResultRecord)) == pytest.approx(batch["charged_gpu_h"])


def test_a_pending_restart_settlement_stops_before_auxiliary_attempts_are_closed(bridge, tmp_path, monkeypatch):
    adapter, cand, oid, out = _claimed_observation(bridge, tmp_path)
    slot = SimpleNamespace(cand=cand, out_dir=out, launched_at=100., tick_id="t1", slot_id=0,
                           proc=SimpleNamespace(_trex_progress_path=None))
    observe_worker(slot, now=118., return_code=0)
    _dispatch(adapter.archive, slot)
    monkeypatch.setattr(controller, "_fence_started_dispatch_for_recovery", lambda d: True)
    real = controller._parse_and_archive_worker_output_unchecked
    def failing(*_args, **_kwargs):
        raise StorageWriteError("archive append result_records.jsonl: OSError: [Errno 5] Input/output error")
    monkeypatch.setattr(controller, "_parse_and_archive_worker_output_unchecked", failing)
    # Recovery stops here; continuing would let recover_auxiliary_attempts close the attempt at its
    # full cap, and every later restart would refuse ("Finalized worker cost differs").
    with pytest.raises(RuntimeError, match=r"Cannot resume: .*d1"):
        controller._recover_worker_outputs(adapter.archive, adapter.target, [0])
    assert not observation_ledger.records(adapter.ledger.read())[oid]["attempts"][0].get("finish_sha256")
    monkeypatch.setattr(controller, "_parse_and_archive_worker_output_unchecked", real)  # storage is back
    controller._recover_worker_outputs(adapter.archive, adapter.target, [0])
    assert adapter.recover_auxiliary_attempts()["closed_observations"] == []
    attempt = observation_ledger.records(adapter.ledger.read())[oid]["attempts"][0]
    assert attempt["charged_gpu_h"] == pytest.approx((118. - 100.) / 3600)  # the measured interval, not the cap
    assert "d1" in controller._recovered_dispatch_ids(adapter.archive)


def test_the_loop_exit_waits_for_unsettled_workers(bridge, monkeypatch):
    import time as time_module
    from trex.campaign.runtime import ControllerLoopConfig
    tranches, candidate, _ = bridge
    tranches.ledger.charge_generation(candidate.candidate_id, cumulative_gpu_h=0., final=True, full_launch_evaluation=a5x_decision_rules())
    assert not tranches.ledger.barrier()["outstanding_L"]
    assert not tranches.ledger.barrier()["blocks_planning"]
    class PastTheExit(Exception):
        pass
    def past(*_args, **_kwargs):
        raise PastTheExit
    monkeypatch.setattr(controller, "_llm_outage_stop", past)
    loop = controller._TrancheLoop(
        args=SimpleNamespace(max_wall_h=1.0, target_pdb=str(tranches.target_pdb),
                             archive_root=str(tranches.archive.root)),
        archive=tranches.archive, target=tranches.target, tranches=tranches,
        pool=[WorkerSlot(slot_id=0, gpu_id="0")], pending=[], cfg=None, round_id=0, elapsed_offset_h=0.,
        started_monotonic=time_module.monotonic(), planning_deadline=time_module.time() + 3600,
        supervision_deadline=None, worker_supervision=None, adaptive_timeouts=None, dispatch_candidate=None,
        chain_seq_ref=[0], dispatch_retries={}, dispatch_defer_seen=set(),
        observe_scheduler=lambda activity=None: None, guards=(),
        loop_config=ControllerLoopConfig(maximum_iterations=None, poll_interval_seconds=0.), latest_state=None,
        worker_gpu_count=1, checkpoint_dependencies=controller._progress_checkpoint_dependencies())
    loop.unsettled = [WorkerSlot(slot_id=1, gpu_id="1")]  # a detached copy whose settlement is pending
    with pytest.raises(PastTheExit):
        loop._iteration()
    loop.unsettled = []
    assert loop._iteration() == "stop"


# ---------------------------------------------------------------- reading a native structure

def test_a_transient_structure_read_error_is_retried_not_an_invalid_final(bridge, monkeypatch):
    adapter, candidate, pdb = bridge
    add_final(bridge)
    real = Path.read_bytes
    switch = {"on": True}
    def read_bytes(path):
        if switch["on"] and path == pdb:
            raise OSError(*EIO)
        return real(path)
    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    with pytest.raises(StorageWriteError):
        adapter.observe_generation(candidate, cumulative_gpu_h=.01, final=True)
    batch = adapter.ledger.read()["batches"]["g"]
    assert not batch["batch_sealed"] and not batch.get("invalid_finals")
    switch["on"] = False
    adapter.observe_generation(candidate, cumulative_gpu_h=.01, final=True)
    batch = adapter.ledger.read()["batches"]["g"]
    assert batch["batch_sealed"] and not batch.get("invalid_finals") and len(batch["final_rows"]) == 1


@pytest.mark.parametrize("site", ["chain_map", "pose_identity"])
def test_a_frozen_copy_read_error_is_retried_not_an_invalid_final(bridge, monkeypatch, site):
    adapter, candidate, _ = bridge
    add_final(bridge)
    switch = {"on": True}
    if site == "chain_map":
        real = Path.read_text
        def read_text(self, *args, **kwargs):
            if switch["on"] and self.parent.name == "frozen_inputs":
                raise OSError(*EIO)
            return real(self, *args, **kwargs)
        monkeypatch.setattr(Path, "read_text", read_text)
    else:
        real = tranche_controller_module.pose_identity
        def pose_identity(path, **kwargs):
            if switch["on"]:
                raise OSError(*EIO)
            return real(path, **kwargs)
        monkeypatch.setattr(tranche_controller_module, "pose_identity", pose_identity)
    with pytest.raises(StorageWriteError):
        adapter.observe_generation(candidate, cumulative_gpu_h=.01, final=True)
    batch = adapter.ledger.read()["batches"]["g"]
    assert not batch["batch_sealed"] and not batch.get("invalid_finals")
    switch["on"] = False
    adapter.observe_generation(candidate, cumulative_gpu_h=.01, final=True)
    assert len(adapter.ledger.read()["batches"]["g"]["final_rows"]) == 1


def test_a_missing_native_structure_stays_an_invalid_final(bridge, tmp_path):
    """Guard: an absent worker output is a genuinely invalid final, not a storage error."""
    adapter, candidate, _ = bridge
    add_final(bridge, path=tmp_path / "absent.pdb")
    adapter.observe_generation(candidate, cumulative_gpu_h=.01, final=True)
    batch = adapter.ledger.read()["batches"]["g"]
    assert batch["batch_sealed"] and len(batch["invalid_finals"]) == 1


# ---------------------------------------------------------------- controller-owned reads

def test_an_archive_read_error_while_settling_a_generation_is_pending(bridge, tmp_path, monkeypatch):
    adapter, candidate, pdb = bridge
    adapter.archive._sequence_tranche_controller = adapter
    monkeypatch.setattr(fake_generator_plugin, 'parse_records', lambda *a: [_native(candidate, "r1", pdb, 0)])
    disk = _fail_reads(monkeypatch, adapter.archive)
    slot = _finished(candidate, tmp_path / "out")
    with pytest.raises(SettlementPending):
        _parse(slot, adapter, .01)
    batch = adapter.ledger.read()["batches"]["g"]
    assert not batch["batch_sealed"] and batch["final_rows"] == []
    disk["on"] = False
    _parse(slot, adapter, .05)
    batch = adapter.ledger.read()["batches"]["g"]
    assert batch["batch_sealed"] and [r["source_ref"]["local_id"] for r in batch["final_rows"]] == ["r1"]
    assert batch["charged_gpu_h"] == pytest.approx(.01)


def test_an_archive_read_error_in_observe_generation_is_a_storage_error(bridge, monkeypatch):
    adapter, candidate, _ = bridge
    add_final(bridge)
    _fail_reads(monkeypatch, adapter.archive)
    with pytest.raises(StorageWriteError):
        adapter.observe_generation(candidate, cumulative_gpu_h=.01, final=True)
    assert not adapter.ledger.read()["batches"]["g"]["batch_sealed"]


def test_controller_owned_reads_of_an_L_evaluation_are_storage_errors(bridge, tmp_path, monkeypatch):
    adapter, action, _, out = _claimed_L(bridge, tmp_path)
    report = out / "af2_refilter_result.json"
    report.write_text("{}")
    _fail_text_reads(monkeypatch, report)
    with pytest.raises(StorageWriteError):
        adapter._verified_evaluation(action, out)
    monkeypatch.undo()
    # Force a size change: touch() can retain both timestamps within one clock tick.
    # The JSON state stays valid; signature-read errors on a warm cache are separate.
    adapter.ledger.path.write_text(adapter.ledger.path.read_text() + "\n")
    _fail_text_reads(monkeypatch, adapter.ledger.path)
    with pytest.raises(StorageWriteError):
        adapter._verified_evaluation(action, out)


def test_an_L_row_is_not_archived_incomplete_on_a_storage_read_error(bridge, tmp_path, monkeypatch):
    adapter, action, _, out = _claimed_L(bridge, tmp_path)
    row = ResultRecord("L1", [action.candidate_id], "target_frame_test", action.method_family,  {},
                        .001, "ok", {"evaluation_status": "complete"}, {})
    _fail_text_reads(monkeypatch, adapter.ledger.path)
    # Not archived as incomplete, which would finish the attempt as a "receipt" failure.
    with pytest.raises(StorageWriteError):
        adapter.annotate_result(row, action, out)


def test_an_archive_read_error_does_not_finish_an_L_attempt(bridge, tmp_path, monkeypatch):
    adapter, action, oid, out = _claimed_L(bridge, tmp_path)
    monkeypatch.setattr(adapter, "_verified_evaluation", lambda candidate, output_dir: (digest("k"), {}))
    _fail_reads(monkeypatch, adapter.archive)
    with pytest.raises(StorageWriteError):
        adapter.settle(_finished(action, out), cumulative_gpu_h=.01, final=True)
    assert not adapter.ledger.read()["obligations"][oid]["attempts"][-1].get("finish_sha256")


# ---------------------------------------------------------------- Complexa artifact archive

def test_a_complexa_archive_copy_failure_is_a_storage_error_not_a_parse_error(tmp_path, monkeypatch):
    from trex.output_parsers import complexa
    source = tmp_path / "native" / "design.pdb"
    source.parent.mkdir()
    source.write_text("ATOM\nEND\n")
    archive_dir = str(tmp_path / "archive" / "complexa_artifacts")
    disk = _switch(monkeypatch, complexa.shutil, "copyfileobj", lambda *_args: True)
    with pytest.raises(StorageWriteError):
        complexa._durable_structure(str(source), source.parent, "r1", archive_dir)
    disk["on"] = False
    staged, sha, _ = complexa._durable_structure(str(source), source.parent, "r1", archive_dir)
    assert Path(staged).read_text() == source.read_text() and sha == complexa._file_sha256(source)


def test_an_unreadable_complexa_source_stays_a_parse_error(tmp_path, monkeypatch):
    """Guard: reading the worker's own structure keeps the ParseError semantics."""
    from trex.output_parsers import complexa
    source = tmp_path / "native" / "design.pdb"
    source.parent.mkdir()
    source.write_text("ATOM\nEND\n")
    _switch(monkeypatch, complexa, "_file_sha256", lambda path: Path(path) == source)
    with pytest.raises(ParseError):
        complexa._durable_structure(str(source), source.parent, "r1", str(tmp_path / "archive"))


# ---------------------------------------------------------------- observation receipt

def test_an_observation_receipt_write_failure_is_pending_not_an_incomplete_row(bridge, tmp_path, monkeypatch):
    adapter, cand, oid, out = _claimed_observation(bridge, tmp_path)
    record = observation_ledger.records(adapter.ledger.read())[oid]
    body = {**ingest._base(record, 1), "status": "complete", "evaluation_keys": [digest("k")]}
    monkeypatch.setattr(ingest, "_af2", lambda *_args: (body, {"pLDDT": 90.0}))
    _switch(monkeypatch, ingest, "atomic_json", lambda *_args: True)
    row = ResultRecord("o1", [cand.candidate_id], "target_frame_test", cand.method_family,  {},
                        .001, "ok", {"observation_id": oid, "evaluation_status": "native_complete"},
                       {})
    with pytest.raises(StorageWriteError):
        adapter.annotate_result(row, cand, out)


# ---------------------------------------------------------------- invalid-final sidecar

def test_an_invalid_final_sidecar_write_failure_is_pending_and_the_retry_keeps_it(bridge, tmp_path, monkeypatch):
    adapter, candidate, pdb = bridge
    adapter.archive._sequence_tranche_controller = adapter
    bad = _native(candidate, "bad", pdb, 0)
    bad = replace(bad, bins={**bad.bins, "binder_sequence": "AAAA"})  # an invalid final (sequence mismatch)
    good = _native(candidate, "good", pdb, 1)
    monkeypatch.setattr(fake_generator_plugin, 'parse_records', lambda *a: [bad, good])
    disk = _switch(monkeypatch, tranche_controller_module, "atomic_json",
                   lambda path, _value: path.parent.name == "tranche_invalid_finals")
    slot = _finished(candidate, tmp_path / "out")
    with pytest.raises(SettlementPending):
        _parse(slot, adapter, .01)
    batch = adapter.ledger.read()["batches"]["g"]
    assert not batch["batch_sealed"] and not batch.get("invalid_finals")
    disk["on"] = False
    _parse(slot, adapter, .05)
    batch = adapter.ledger.read()["batches"]["g"]
    assert batch["batch_sealed"] and len(batch["invalid_finals"]) == 1
    assert [r["source_ref"]["local_id"] for r in batch["final_rows"]] == ["good"]
    assert len(list((adapter.archive.root / "tranche_invalid_finals").glob("*.json"))) == 1


# ---------------------------------------------------------------- one terminal row per launch

def test_a_settlement_retry_after_a_nonzero_exit_adds_no_second_terminal_row(bridge, tmp_path, monkeypatch):
    adapter, candidate, pdb = bridge
    adapter.archive._sequence_tranche_controller = adapter
    monkeypatch.setattr(fake_generator_plugin, 'parse_records', lambda *a: [_native(candidate, "r1", pdb, 0)])
    disk = _switch(monkeypatch, tranches_module, "_durable_write",
                   lambda path, text: path == adapter.ledger.path and '"batch_sealed":true' in text)
    slot = _finished(candidate, tmp_path / "out")
    call = lambda elapsed: controller._parse_and_archive_worker_output(slot, return_code=1, archive=adapter.archive,
        target=adapter.target, auto_chain_sequence=[0], elapsed_gpu_hours=elapsed)
    with pytest.raises(SettlementPending):
        call(.01)
    disk["on"] = False
    call(.05)
    assert _rows(adapter.archive) == ["failure", "r1"]
    batch = adapter.ledger.read()["batches"]["g"]
    assert batch["batch_sealed"] and batch["charged_gpu_h"] == pytest.approx(.01)


# ---------------------------------------------------------------- restart settles the measured end

def test_restart_settles_an_archived_terminal_row_at_the_measured_interval(bridge, tmp_path, monkeypatch):
    adapter, candidate, _ = bridge
    adapter.archive._sequence_tranche_controller = adapter
    adapter.adaptive = True
    slot = _finished(candidate, tmp_path / "out")
    slot.tick_id = "tick001"
    marker = marker_path(adapter, slot)
    marker.parent.mkdir(parents=True, exist_ok=True)
    # The watcher measured 18 s; the controller reaped (and wrote the receipt) at 36 s.
    marker.write_text(json.dumps({"launch_key": launch_key(slot), "candidate_id": candidate.candidate_id,
                                  "started_at": 100.0, "ended_at": 118.0}))
    observe_worker(slot, now=136.0, return_code=0)
    _dispatch(adapter.archive, slot)
    monkeypatch.setattr(fake_generator_plugin, 'parse_records', lambda *a: [])
    disk = _switch(monkeypatch, tranches_module, "_durable_write",
                   lambda path, text: path == adapter.ledger.path and '"batch_sealed":true' in text)
    with pytest.raises(SettlementPending):  # the terminal row is archived; the seal fails
        _parse(slot, adapter, .01)
    assert _rows(adapter.archive) == ["completion"]
    disk["on"] = False
    monkeypatch.setattr(controller, "_fence_started_dispatch_for_recovery", lambda d: True)
    controller._recover_worker_outputs(adapter.archive, adapter.target, [0])
    batch = adapter.ledger.read()["batches"]["g"]
    archived = sum(r.gpu_h for r in adapter.archive.iter_records(ResultRecord))
    assert batch["batch_sealed"] and archived == pytest.approx(18 / 3600)
    assert batch["charged_gpu_h"] == pytest.approx(archived)  # the archived elapsed time, not the reap time


# ---------------------------------------------------------------- canary receipt

def test_an_unreadable_canary_receipt_is_retried_not_an_unverified_canary(bridge, tmp_path, monkeypatch):
    adapter, canary, out = _running_canary(bridge, tmp_path)
    frozen = adapter.qualification_canary_input
    report = out / "af2_refilter_result.json"
    report.write_text(json.dumps({"execution_input": {"input_sha256": frozen["file_sha256"], "seed": 0},
                                  "metric_audit": {"metric_reference_sha256": frozen["reference_sha256"]}}))
    monkeypatch.setattr(tranche_controller_module, "verify_observation", lambda report, directory: {})
    monkeypatch.setattr(tranche_controller_module.TrancheController, "_verify_evaluator", lambda self, report: None)
    slot = SimpleNamespace(cand=canary, out_dir=out)
    disk = _fail_text_reads(monkeypatch, report)
    with pytest.raises(StorageWriteError):
        adapter.settle(slot, cumulative_gpu_h=.002, final=True)
    assert adapter.finalized_worker_cost(canary) is None
    disk["on"] = False
    adapter.settle(slot, cumulative_gpu_h=.002, final=True)
    assert adapter.ledger.read()["evaluator_health"] == "healthy"
    assert adapter.finalized_worker_cost(canary) == pytest.approx(.002)


def test_a_missing_canary_receipt_still_closes_the_canary_unverified(bridge, tmp_path):
    """Guard: no AF2 receipt is the canary's genuine outcome, not a storage error."""
    adapter, canary, out = _running_canary(bridge, tmp_path)
    adapter.settle(SimpleNamespace(cand=canary, out_dir=out), cumulative_gpu_h=.002, final=True)
    assert adapter.finalized_worker_cost(canary) == pytest.approx(.002)
    assert adapter.ledger.read()["evaluator_health"] == "degraded"


# ---------------------------------------------------------------- observation settlement reads

@pytest.mark.parametrize("site", ["archive", "receipt"])
def test_an_observation_settlement_read_error_is_retried_not_a_failed_attempt(bridge, tmp_path, monkeypatch, site):
    from trex.af2_observation import file_sha256
    adapter, cand, oid, out = _claimed_observation(bridge, tmp_path)
    receipt = out / "receipt.json"  # stands in for the receipt _write_receipt stored
    receipt.write_text(json.dumps({"evaluation_keys": [digest("k")]}))
    adapter.archive.append(ResultRecord(
        "o1", [cand.candidate_id], "target_frame_test", cand.method_family,  {},   .001,
        "ok", {"observation_id": oid, "evaluation_status": "complete", "observation_native_output": "present"},
        {"observation_receipt": str(receipt), "observation_receipt_sha256": file_sha256(receipt)}))
    disk = _fail_reads(monkeypatch, adapter.archive) if site == "archive" else _fail_text_reads(monkeypatch, receipt)
    slot = _finished(cand, out)
    with pytest.raises(StorageWriteError):
        adapter.settle(slot, cumulative_gpu_h=.005, final=True)
    assert not observation_ledger.records(adapter.ledger.read())[oid]["attempts"][0].get("finish_sha256")
    disk["on"] = False
    adapter.settle(slot, cumulative_gpu_h=.005, final=True)
    record = observation_ledger.records(adapter.ledger.read())[oid]
    assert record["status"] == "complete" and record["attempts"][0]["charged_gpu_h"] == pytest.approx(.005)


# ---------------------------------------------------------------- the completion marker

def test_an_unreadable_completion_marker_is_pending_not_a_parse_failure(bridge, tmp_path, monkeypatch):
    adapter, candidate, pdb = bridge
    adapter.archive._sequence_tranche_controller = adapter
    adapter.adaptive = True
    monkeypatch.setattr(fake_generator_plugin, 'parse_records', lambda *a: [_native(candidate, "r1", pdb, 0)])
    slot = _finished(candidate, tmp_path / "out")
    disk = _fail_text_reads(monkeypatch, _marker(adapter, slot, ended_at=118.0))
    with pytest.raises(SettlementPending):
        _parse(slot, adapter, .01)
    assert not adapter.ledger.read()["batches"]["g"]["batch_sealed"] and _rows(adapter.archive) == []
    disk["on"] = False
    _parse(slot, adapter, .01)
    batch = adapter.ledger.read()["batches"]["g"]
    assert batch["batch_sealed"] and batch["charged_gpu_h"] == pytest.approx(18 / 3600)  # the watcher's interval


def test_a_completion_marker_removed_after_the_check_still_means_no_marker(bridge, tmp_path, monkeypatch):
    from trex.execution.resource_watch import completed_observation
    adapter, candidate, _ = bridge
    slot = _finished(candidate, tmp_path / "out")
    _fail_text_reads(monkeypatch, _marker(adapter, slot, ended_at=118.0), error=(2, "No such file or directory"))
    assert completed_observation(adapter, slot) is None


# ---------------------------------------------------------------- the ledger load of a mutation

def test_a_ledger_load_error_inside_a_mutation_is_pending_not_a_parse_failure(bridge, tmp_path, monkeypatch):
    from contextlib import contextmanager
    adapter, action, oid, out = _claimed_L(bridge, tmp_path)
    held, disk = {"on": False}, {"on": True}
    real_lock, real_load = tranches_module.exclusive_lock, tranches_module.TrancheLedger._load
    @contextmanager
    def exclusive_lock(path):
        with real_lock(path):
            held["on"] = True
            try:
                yield
            finally:
                held["on"] = False
    def load(self):
        if held["on"] and disk["on"]:
            raise OSError(*EIO)  # only the load inside _mutate (finish_evaluation here)
        return real_load(self)
    monkeypatch.setattr(tranches_module, "exclusive_lock", exclusive_lock)
    monkeypatch.setattr(tranches_module.TrancheLedger, "_load", load)
    # The next mutation would reuse this process's last committed state; drop it so the
    # finish_evaluation loads the ledger from disk, where the error is injected.
    adapter.ledger._mutation_state = None
    slot = _finished(action, out)
    with pytest.raises(SettlementPending):
        _parse(slot, adapter, .01)
    assert not adapter.ledger.read()["obligations"][oid]["attempts"][-1].get("finish_sha256")
    disk["on"] = False
    _parse(slot, adapter, .05)
    attempt = adapter.ledger.read()["obligations"][oid]["attempts"][-1]
    assert attempt.get("finish_sha256") and attempt["charged_gpu_h"] == pytest.approx(.01)


# ---------------------------------------------------------------- Complexa replay from the archive copy

def test_an_unreadable_archived_complexa_copy_is_a_storage_error(tmp_path, monkeypatch):
    from trex.output_parsers import complexa
    source = tmp_path / "native" / "design.pdb"
    source.parent.mkdir()
    source.write_text("ATOM\nEND\n")
    archive_dir = str(tmp_path / "archive" / "complexa_artifacts")
    staged, sha, _ = complexa._durable_structure(str(source), source.parent, "r1", archive_dir)
    source.unlink()  # the backend checkout is gone: only the checksummed archive copy is trusted
    disk = _switch(monkeypatch, complexa, "_file_sha256", lambda path: Path(path) == Path(staged))
    with pytest.raises(StorageWriteError):
        complexa._durable_structure(str(source), source.parent, "r1", archive_dir)
    disk["on"] = False
    assert complexa._durable_structure(str(source), source.parent, "r1", archive_dir) == (staged, sha, str(source))
