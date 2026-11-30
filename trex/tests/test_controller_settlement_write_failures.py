"""A failed storage write is not a worker outcome.

CPU-only fixtures. When the archive, ledger or frozen-input write fails while a finished
worker is parsed and settled, nothing terminal is recorded from the partial state: no
batch is sealed, no evaluation finishes, no parse failure or recovered dispatch is
written, and the slot is kept. The retry archives what is missing and settles exactly
once at the original worker interval. Parser and native failures keep their existing path.
"""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from trex import controller
from trex.archive import Archive
from trex.campaign.runtime import WorkerSlot
from trex.execution import tranche_controller as tranche_controller_module
from trex.execution import tranches as tranches_module
from trex.execution.worker_accounting import SettlementPending
from trex.execution.worker_receipts import observe_worker
from trex.execution.worker_supervision import drain_worker_slots, supervise_worker_slots
from trex.identity import StorageWriteError
from trex.schemas import DispatchRecord, ResultRecord
from trex.tests.fixtures.controller_integration_failure_reproductions import record, slot_at
from trex.tests.fixtures.event_driven_controller import _record_frozen_runtime
from trex.tests.fixtures.tranche_controller import add_final, bridge, write_pdb  # noqa: F401 - pytest fixture
from trex.tests.fixtures.worker_supervision import FakeProcess, _dependencies, _worker_slot
from trex.tests.fixtures import fake_generator_plugin
from trex.tests.fixtures.fake_generator_plugin import fake_generator  # noqa: F401

from trex.tests.fixtures.controller_settlement_write_failures import (  # noqa: F401
    DISK_FULL,
    _switch,
    _native,
    _finished,
    _parse,
)


def test_partial_archive_write_does_not_seal_the_batch_and_the_retry_admits_every_final(bridge, tmp_path,
                                                                                         monkeypatch):
    adapter, candidate, pdb = bridge
    adapter.archive._sequence_tranche_controller = adapter
    other = tmp_path / "other.pdb"
    write_pdb(other, binder="HIS")
    monkeypatch.setattr(fake_generator_plugin, 'parse_records',
                        lambda *a: [_native(candidate, "r1", pdb, 0), _native(candidate, "r2", other, 1)])
    disk = _switch(monkeypatch, Archive, "_append_line", lambda _self, _path, line: '"r2"' in line)
    slot = _finished(candidate, tmp_path / "out")
    with pytest.raises(SettlementPending):
        _parse(slot, adapter, .01)
    batch = adapter.ledger.read()["batches"]["g"]
    assert not batch["batch_sealed"] and batch["final_rows"] == []
    disk["on"] = False
    _parse(slot, adapter, .05)  # a later reap: the original worker interval is kept
    batch = adapter.ledger.read()["batches"]["g"]
    assert batch["batch_sealed"]
    assert sorted(r["source_ref"]["local_id"] for r in batch["final_rows"]) == ["r1", "r2"]
    assert batch["charged_gpu_h"] == pytest.approx(.01)


def test_ledger_write_failure_while_sealing_is_pending_and_settles_once(bridge, tmp_path, monkeypatch):
    adapter, candidate, pdb = bridge
    adapter.archive._sequence_tranche_controller = adapter
    monkeypatch.setattr(fake_generator_plugin, 'parse_records', lambda *a: [_native(candidate, "r1", pdb, 0)])
    disk = _switch(monkeypatch, tranches_module, "_durable_write",
                   lambda path, text: path == adapter.ledger.path and '"batch_sealed":true' in text)
    slot = _finished(candidate, tmp_path / "out")
    with pytest.raises(SettlementPending):
        _parse(slot, adapter, .01)
    state = adapter.ledger.read()
    assert not state["batches"]["g"]["batch_sealed"] and len(state["batches"]["g"]["final_rows"]) == 1
    disk["on"] = False
    _parse(slot, adapter, .05)
    state = adapter.ledger.read()
    assert state["batches"]["g"]["batch_sealed"] and len(state["batches"]["g"]["final_rows"]) == 1
    assert state["spent_gpu_h"] == pytest.approx(.01)


def test_archive_write_failure_of_an_L_worker_does_not_finish_its_attempt(bridge, tmp_path, monkeypatch):
    adapter, candidate, _ = bridge
    add_final(bridge)
    adapter.observe_generation(candidate, cumulative_gpu_h=.001, final=True)
    action = adapter.evaluation_candidates()[0]
    oid = action.config_delta["tranche_obligation_id"]
    adapter.ledger.claim_evaluation(oid, token="t1")
    adapter.archive._sequence_tranche_controller = adapter
    disk = _switch(monkeypatch, Archive, "_append_line",
                   lambda _self, path, _line: Path(path).name == "result_records.jsonl")
    slot = _finished(action, tmp_path / "L")
    with pytest.raises(SettlementPending):
        _parse(slot, adapter, .01)
    attempt = adapter.ledger.read()["obligations"][oid]["attempts"][-1]
    assert not attempt.get("finish_sha256")
    disk["on"] = False
    _parse(slot, adapter, .05)
    attempt = adapter.ledger.read()["obligations"][oid]["attempts"][-1]
    assert attempt.get("finish_sha256") and attempt["charged_gpu_h"] == pytest.approx(.01)


def test_parser_file_errors_are_not_storage_errors(bridge, tmp_path, monkeypatch):
    adapter, candidate, _ = bridge
    adapter.archive._sequence_tranche_controller = adapter
    def missing(*_args):
        raise FileNotFoundError("final_design_stats.csv")
    monkeypatch.setattr(fake_generator_plugin, 'parse_records', missing)
    with pytest.raises(FileNotFoundError):
        _parse(_finished(candidate, tmp_path / "out"), adapter, .01)
    assert adapter.ledger.read()["batches"]["g"]["batch_sealed"]  # the existing failure path settles


class _TornFile:
    """An ``open("xb")`` whose write stops half way (a full disk)."""
    def __init__(self, path):
        self.path = path
    def __enter__(self):
        return self
    def __exit__(self, *_exc):
        return False
    def write(self, data):
        self.path.write_bytes(data[: len(data) // 2])
        raise OSError(*DISK_FULL)


def test_frozen_input_write_failure_is_not_an_invalid_final_and_leaves_no_torn_copy(bridge, monkeypatch):
    adapter, candidate, _ = bridge
    add_final(bridge)
    real_open = Path.open
    switch = {"on": True}
    def open_(self, mode="r", *args, **kwargs):
        if switch["on"] and mode == "xb" and self.parent.name == "frozen_inputs":
            return _TornFile(self)
        return real_open(self, mode, *args, **kwargs)
    monkeypatch.setattr(Path, "open", open_)
    with pytest.raises(StorageWriteError):
        adapter.observe_generation(candidate, cumulative_gpu_h=.01, final=True)
    batch = adapter.ledger.read()["batches"]["g"]
    assert not batch.get("invalid_finals") and not batch["batch_sealed"]
    switch["on"] = False
    adapter.observe_generation(candidate, cumulative_gpu_h=.01, final=True)
    batch = adapter.ledger.read()["batches"]["g"]
    assert not batch.get("invalid_finals") and len(batch["final_rows"]) == 1


def _pending_once(results=1):
    calls = []
    def parse(slot, **kwargs):
        calls.append(kwargs["elapsed_gpu_hours"])
        if len(calls) == 1:
            slot.final_elapsed_gpu_h = kwargs["elapsed_gpu_hours"]  # pinned by the first parse
            raise SettlementPending("archive append: OSError: No space left on device")
        return results
    return MagicMock(side_effect=parse)


def test_completion_keeps_a_pending_slot_and_its_original_receipt(tmp_path):
    record_failure = MagicMock()
    slot = _worker_slot("complexa_beam", FakeProcess(return_code=0))
    slot.out_dir = tmp_path
    dependencies = _dependencies(parse_worker_output=_pending_once(), record_parse_failure=record_failure)
    run = lambda now: supervise_worker_slots([slot], archive=object(), target=MagicMock(target_id="t"),
                                             auto_chain_sequence=[0], dependencies=dependencies, clock=lambda: now)
    report = run(136.0)
    assert slot.busy and report.parse_failures == 0 and not record_failure.called
    report = run(3_700.0)
    assert not slot.busy and report.archived_results == 1 and not record_failure.called
    receipt = json.loads((tmp_path / "trex_worker_state.json").read_text())
    assert receipt["elapsed_gpu_h"] == pytest.approx(.01)  # the retry does not move the worker's end


def test_lease_kill_stops_the_writer_and_keeps_a_pending_slot(monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    record_failure, terminate = MagicMock(), MagicMock()
    slot = _worker_slot("complexa_beam", FakeProcess(return_code=None), launched_at=0.0)
    report = supervise_worker_slots([slot], archive=object(), target=MagicMock(target_id="t"),
        auto_chain_sequence=[0], clock=lambda: 200.0,
        dependencies=_dependencies(parse_worker_output=_pending_once(), record_parse_failure=record_failure,
                                   terminate=terminate, hard_ceiling_seconds=100.0))
    assert report.timed_out_workers == 1 and report.parse_failures == 0
    assert terminate.called and slot.busy and not record_failure.called


@pytest.mark.parametrize("process", [FakeProcess(return_code=0), FakeProcess(return_code=None, wait_times_out=True)])
def test_drain_leaves_a_pending_slot_for_restart_recovery(monkeypatch, process):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    record_failure = MagicMock()
    slot = _worker_slot("boltzgen", process, launched_at=0.0)
    report = drain_worker_slots([slot], grace_seconds_per_slot=60.0, archive=object(),
        target=MagicMock(target_id="t"), auto_chain_sequence=[0], clock=lambda: 3_600.0,
        dependencies=_dependencies(parse_worker_output=_pending_once(), record_parse_failure=record_failure))
    assert report.parse_failures == 0 and slot.busy and not record_failure.called


def test_restart_recovery_marks_a_dispatch_recovered_only_once_settled(tmp_path, monkeypatch, fake_generator):
    archive = Archive(tmp_path)
    slot = slot_at(tmp_path)
    archive.append(slot.cand)
    observe_worker(slot, now=136, return_code=0)
    archive.append(DispatchRecord("d1", slot.tick_id, slot.cand.candidate_id, "started",
        worker_started_at=100, output_dir=str(tmp_path), worker_slot="0", gpu_id="1"))
    monkeypatch.setattr(controller, "_fence_started_dispatch_for_recovery", lambda d: True)
    monkeypatch.setattr(fake_generator_plugin, 'parse_records', lambda *a: [record(slot, "recovered", 99)])
    real = controller._parse_and_archive_worker_output
    calls = []
    def parse(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise SettlementPending("archive append: OSError: No space left on device")
        return real(*args, **kwargs)
    monkeypatch.setattr(controller, "_parse_and_archive_worker_output", parse)
    target = SimpleNamespace(target_id="fixture", chain_ids=["A"], hotspots=[])
    with pytest.raises(RuntimeError, match="pending on storage"):  # the restart fails closed
        controller._recover_worker_outputs(archive, target, [0])
    assert not list(archive.iter_records(ResultRecord))  # no parse-failure row
    assert not (tmp_path / controller.RECOVERED_DISPATCHES_FILE).exists()
    controller._recover_worker_outputs(archive, target, [0])
    index = [json.loads(line) for line in (tmp_path / controller.RECOVERED_DISPATCHES_FILE).read_text().splitlines()]
    assert [(row["dispatch_id"], row["outcome"]) for row in index] == [("d1", "salvaged")]
    assert [r.result_id for r in archive.iter_records(ResultRecord)] == ["recovered"]


def test_a_deterministic_ledger_error_is_recorded_once_and_left_unsettled(bridge, tmp_path, monkeypatch):
    """Not a storage error, and not a parse failure either: the worker is held with
    its typed error, recorded once and never retried (the tranche loop then stops)."""
    adapter, candidate, _ = bridge
    add_final(bridge)
    adapter.observe_generation(candidate, cumulative_gpu_h=.001, final=True)
    action = adapter.evaluation_candidates()[0]
    oid = action.config_delta["tranche_obligation_id"]
    adapter.ledger.claim_evaluation(oid, token="t1")
    adapter.archive._sequence_tranche_controller = adapter
    calls = []
    def integrity_error(*_args, **_kwargs):
        calls.append(1)
        raise ValueError("Terminal attempt replay changed measured cost")
    monkeypatch.setattr(adapter.ledger, "finish_evaluation", integrity_error)
    record_failure = MagicMock()
    slot = _finished(action, tmp_path / "L")
    dependencies = _dependencies(parse_worker_output=controller._parse_and_archive_worker_output,
                                 record_parse_failure=record_failure)
    for now in (136.0, 500.0):
        supervise_worker_slots([slot], archive=adapter.archive, target=adapter.target, auto_chain_sequence=[0],
                               dependencies=dependencies, clock=lambda now=now: now)
    assert record_failure.call_count == 0 and len(calls) == 1  # never a parse failure; not retried
    assert slot.busy and slot.settlement_error == "ValueError: Terminal attempt replay changed measured cost"
    errors = (adapter.archive.root / "controller_errors.jsonl").read_text().splitlines()
    assert [json.loads(row)["phase"] for row in errors] == ["settlement_integrity"]  # recorded once
    assert not adapter.ledger.read()["obligations"][oid]["attempts"][-1].get("finish_sha256")


def test_a_settled_closure_does_not_hold_the_loop_exit(bridge, monkeypatch):
    """The loop's own drain exit quarantines settled incompletes first (as the POST drain)."""
    import time as time_module
    from trex.campaign.runtime import ControllerLoopConfig
    tranches, candidate, _ = bridge
    add_final(bridge)
    tranches.observe_generation(candidate, cumulative_gpu_h=.001, final=True)
    oid = next(iter(tranches.ledger.read()["obligations"]))
    tranches.ledger.finish_evaluation(oid, token="settled", cumulative_gpu_h=0.,
        failure_class="input_invalid", failure_reason="fixture input invalid")
    assert not tranches.ledger.read()["obligations"][oid]["quarantined"]
    assert tranches.ledger.barrier()["blocks_planning"]
    monkeypatch.setattr(controller, "_llm_outage_stop", lambda *a, **k: None)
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
    assert loop._iteration() == "stop"
    assert tranches.ledger.read()["obligations"][oid]["quarantined"]
    assert not tranches.ledger.barrier()["blocks_planning"]
