"""The settlement/execution boundary keeps what it cannot settle.

CPU-only fixtures. The contract: a deterministic settlement error is not retried every
pass, stays unsettled and is recorded once, and is never counted as settled or as a parser
failure; a transient storage error (``identity.transient_failure``) is retried; a restart
fails closed. The external probes are copied below with their assertions unchanged.
"""
import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from trex import controller
from trex.campaign.runtime.worker import WorkerSlot
from trex.execution.progress_checkpoint import ProgressCheckpointResult, refresh_progress_checkpoint
from trex.execution.worker_accounting import SettlementPending, inflight_gpu_h, slot_inflight_gpu_h
from trex.execution.worker_receipts import observe_worker
from trex.execution.worker_supervision import drain_worker_slots, supervise_worker_slots
from trex.identity import StorageWriteError, digest
from trex.observations import ingest, r_pose
from trex.schemas import DispatchRecord, ResultRecord
from trex.tests.fixtures.progress_checkpoint import FakeArchive, _dependencies as _checkpoint_dependencies
from trex.tests.fixtures.controller_settlement_storage_retry import EIO, _claimed_L, _dispatch, _marker, _rows
from trex.tests.fixtures.controller_settlement_error_classification import ENOENT, _fail_path, _live_dependencies, _malformed, _restart
from trex.tests.fixtures.controller_settlement_write_failures import _finished, _native, _parse
from trex.tests.fixtures.tranche_controller import bridge  # noqa: F401 - pytest fixture
from trex.tests.fixtures.tranche_loop_async import harness  # noqa: F401 - pytest fixture
from trex.tests.fixtures.worker_supervision import FakeProcess, _dependencies
from trex.backend_extensions import clear_backend_adapter_cache
from trex.tests.fixtures import fake_generator_plugin
from trex.tests.fixtures.fake_generator_plugin import fake_generator  # noqa: F401

REPLAY_CHANGED = "Attempt completion replay changed"
TYPED_RESTART = (r"Cannot resume: previous worker d1 is not settled in the tranche ledger "
                 r"\(ValueError: Attempt completion replay changed\); no new workers started")


def _errors(archive):
    path = archive.root / "controller_errors.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _loop(adapter, *unsettled):
    """The attributes ``_TrancheLoop._settle`` reads (as the external probe builds them)."""
    return SimpleNamespace(unsettled=list(unsettled), archive=adapter.archive, target=adapter.target,
                           chain_seq_ref=[0], supervision_deadline=None, adaptive_timeouts=None,
                           worker_supervision=_live_dependencies())


def _integrity_error(monkeypatch, adapter):
    calls = []
    def finish_evaluation(*_args, **_kwargs):
        calls.append(1)
        raise ValueError(REPLAY_CHANGED)
    monkeypatch.setattr(adapter.ledger, "finish_evaluation", finish_evaluation)
    return calls


def _parse_failures(archive):
    return ([d for d in archive.iter_records(DispatchRecord) if d.status == "parse_failed"]
            + [r for r in archive.iter_records(ResultRecord) if r.result_id.startswith("worker_parsefail_")])


# ================================================================ a live deterministic ledger error

def test_external_probe_live_loop_keeps_integrity_failure_tracked_or_stops(bridge, tmp_path, monkeypatch):
    """External probe test_recheck.py::test_live_loop_keeps_integrity_failure_tracked_or_stops (unchanged)."""
    adapter, action_, oid, out = _claimed_L(bridge, tmp_path)
    slot = _finished(action_, out)
    slot.launched_at = time.time() - 36.0
    def integrity_error(*args, **kwargs):
        raise ValueError('Attempt completion replay changed')
    monkeypatch.setattr(adapter.ledger, 'finish_evaluation', integrity_error)
    loop = SimpleNamespace(unsettled=[slot], archive=adapter.archive, target=adapter.target,
        chain_seq_ref=[0], supervision_deadline=None, adaptive_timeouts=None,
        worker_supervision=_dependencies(parse_worker_output=controller._parse_and_archive_worker_output,
                                        record_parse_failure=controller._append_parse_failed_dispatch_record))
    raised = None
    try:
        controller._TrancheLoop._settle(loop)
    except Exception as exc:
        raised = type(exc).__name__ + ': ' + str(exc)
    state = adapter.ledger.read()
    barrier = adapter.ledger.barrier()
    print('actual_loop_after_integrity_error', {'unsettled': len(loop.unsettled), 'raised': raised,
        'obligation': state['obligations'][oid]['status'], 'blocks_planning': barrier['blocks_planning']})
    assert loop.unsettled or raised is not None or barrier['blocks_planning']


def test_the_live_settle_holds_the_identity_with_its_typed_error_and_never_retries(bridge, tmp_path, monkeypatch):
    """No parse failure is recorded and the copy is not dropped (unsettled=[] while the obligation runs)."""
    adapter, action_, oid, out = _claimed_L(bridge, tmp_path)
    slot = _finished(action_, out)
    slot.launched_at, slot.tick_id = time.time() - 36.0, "tick001"
    calls = _integrity_error(monkeypatch, adapter)
    loop = _loop(adapter, slot)
    for _ in range(3):  # three loop iterations
        controller._TrancheLoop._settle(loop)
    assert loop.unsettled == [slot] and slot.busy  # the identity is retained
    assert getattr(slot, "settlement_error", "") == f"ValueError: {REPLAY_CHANGED}"  # its typed reason
    assert len(calls) == 1  # not retried every poll
    obligation = adapter.ledger.read()["obligations"][oid]
    assert obligation["status"] == "running" and not obligation["attempts"][-1].get("finish_sha256")
    assert _parse_failures(adapter.archive) == []  # never a parser failure
    errors = _errors(adapter.archive)
    assert [(e["phase"], e["error_type"]) for e in errors] == [("settlement_integrity", "SettlementIntegrityError")]
    assert REPLAY_CHANGED in errors[0]["traceback"] and action_.candidate_id in errors[0]["traceback"]
    # In-flight GPU-h counts the copy up to its recorded end, not to "now".
    later = time.time() + 7200
    assert inflight_gpu_h(loop.unsettled, later) == pytest.approx(inflight_gpu_h(loop.unsettled, later + 7200))
    assert slot_inflight_gpu_h(slot, later) == pytest.approx(
        max(0., slot.final_elapsed_gpu_h - slot.archived_elapsed_gpu_h))


def test_a_completion_marker_of_another_launch_is_held_not_a_parse_failure(bridge, tmp_path):
    """The boundary's other deterministic refusal (completed_observation's launch check, adaptive mode).

    It is not recorded as a parse failure and dropped while the ledger never settles the attempt."""
    adapter, action_, oid, out = _claimed_L(bridge, tmp_path)
    adapter.adaptive = True
    slot = _finished(action_, out)
    slot.launched_at, slot.tick_id = time.time() - 36.0, "tick001"
    slot.proc._trex_completed_at = slot.launched_at + 18.0  # the watcher's in-memory end
    path = _marker(adapter, slot, ended_at=slot.launched_at + 18.0)
    path.write_text(json.dumps({**json.loads(path.read_text()), "candidate_id": "another_launch"}))
    loop = _loop(adapter, slot)
    for _ in range(2):
        controller._TrancheLoop._settle(loop)
    assert loop.unsettled == [slot]
    assert getattr(slot, "settlement_error", "") == "ValueError: Process completion marker belongs to another launch"
    assert slot.final_elapsed_gpu_h == pytest.approx(18 / 3600)  # in flight up to the watcher's end
    assert _parse_failures(adapter.archive) == []
    assert [e["phase"] for e in _errors(adapter.archive)] == ["settlement_integrity"]
    assert adapter.ledger.read()["obligations"][oid]["status"] == "running"


def test_a_parser_failure_in_the_live_settle_is_still_a_recorded_parse_failure(bridge, tmp_path, monkeypatch):
    """Control: a genuine parser failure keeps its path (one record, the copy settled and dropped)."""
    adapter, candidate, _ = bridge
    adapter.archive._sequence_tranche_controller = adapter
    monkeypatch.setattr(fake_generator_plugin, 'parse_records', _malformed)
    slot = _finished(candidate, tmp_path / "out")
    slot.launched_at = time.time() - 36.0
    loop = _loop(adapter, slot)
    controller._TrancheLoop._settle(loop)
    assert loop.unsettled == [] and not getattr(slot, "settlement_error", "")
    assert _rows(adapter.archive) == ["parsefail"]
    assert len([d for d in adapter.archive.iter_records(DispatchRecord) if d.status == "parse_failed"]) == 1
    assert adapter.ledger.read()["batches"]["g"]["batch_sealed"]
    assert _errors(adapter.archive) == []


def test_a_raw_transient_storage_error_from_the_settle_is_retried_not_held(bridge, tmp_path, monkeypatch):
    """The one rule at the settle call: a transient OSError is pending, never an integrity error."""
    adapter, action_, oid, out = _claimed_L(bridge, tmp_path)
    real = adapter.ledger.finish_evaluation
    disk = {"on": True}
    def finish_evaluation(*args, **kwargs):
        if disk["on"]:
            raise OSError(*EIO)
        return real(*args, **kwargs)
    monkeypatch.setattr(adapter.ledger, "finish_evaluation", finish_evaluation)
    slot = _finished(action_, out)
    slot.launched_at = time.time() - 36.0
    loop = _loop(adapter, slot)
    controller._TrancheLoop._settle(loop)
    assert loop.unsettled == [slot] and not getattr(slot, "settlement_error", "")
    assert _parse_failures(adapter.archive) == [] and _errors(adapter.archive) == []
    disk["on"] = False
    controller._TrancheLoop._settle(loop)
    assert loop.unsettled == []
    assert adapter.ledger.read()["obligations"][oid]["attempts"][-1].get("finish_sha256")
    assert _parse_failures(adapter.archive) == []


@pytest.mark.parametrize("adaptive", [True, False])
def test_the_loop_stops_fail_closed_and_its_exit_reports_the_held_identity(harness, adaptive):
    """The convention of a restart ("Cannot resume ... not settled in the tranche ledger") and of the
    loop's typed stops: raised at once (no MAX_CONSECUTIVE_LOOP_ERRORS retries), then the exit records.

    The loop does not go on planning: the obligation stays active, so no drain could complete."""
    harness.release.set()
    loop = harness.make("sync", iterations=3)
    loop.tranches.adaptive = adaptive  # adaptive: detached at completion; fixed: released by the loop
    held = WorkerSlot(slot_id=0, gpu_id="0", proc=FakeProcess(return_code=0), launched_at=100.0, tick_id="tick001",
                      cand=SimpleNamespace(candidate_id="tranche_L_o1_a1", method_family="structure_refilter",
                                           config_delta={}),
                      final_elapsed_gpu_h=.01)
    held.settlement_error = f"ValueError: {REPLAY_CHANGED}"  # as supervision leaves it
    loop.pool[0] = held
    with pytest.raises(RuntimeError, match="not settled in the tranche ledger") as raised:
        loop.run()
    assert raised.typename == "SettlementIntegrityError"
    assert loop.consecutive_errors == 0 and loop.round_id == 0  # stopped on the first iteration, no planning
    assert not loop.pool[0].busy  # the GPU slot is released
    assert [(s.cand.candidate_id, s.settlement_error) for s in loop.unsettled] == [
        ("tranche_L_o1_a1", f"ValueError: {REPLAY_CHANGED}")]
    exit_rows = [e for e in _errors(harness.archive) if e["phase"] == "unsettled_at_exit"]
    assert len(exit_rows) == 1
    assert "tranche_L_o1_a1" in exit_rows[0]["traceback"] and REPLAY_CHANGED in exit_rows[0]["traceback"]


def test_the_exit_drain_records_no_parse_failure_and_the_restart_refuses_typed(bridge, tmp_path, monkeypatch):
    adapter, action_, oid, out = _claimed_L(bridge, tmp_path)
    slot = _finished(action_, out)
    slot.tick_id = "tick001"
    observe_worker(slot, now=136.0, return_code=0)
    _dispatch(adapter.archive, slot)
    _integrity_error(monkeypatch, adapter)
    drain_worker_slots([slot], grace_seconds_per_slot=0.0, archive=adapter.archive, target=adapter.target,
                       auto_chain_sequence=[0], dependencies=_live_dependencies(), clock=lambda: 136.0)
    assert not slot.busy  # released at the end of the campaign
    assert _parse_failures(adapter.archive) == []
    assert [e["phase"] for e in _errors(adapter.archive)] == ["settlement_integrity"]
    assert not adapter.ledger.read()["obligations"][oid]["attempts"][-1].get("finish_sha256")
    monkeypatch.setattr(controller, "_fence_started_dispatch_for_recovery", lambda d: True)
    for _ in range(2):  # every restart refuses with the same typed error
        with pytest.raises(RuntimeError, match=TYPED_RESTART):
            _restart(adapter)
    assert "d1" not in controller._recovered_dispatch_ids(adapter.archive)


# ================================================================ lease publication
# The ledger is the one lease source. The committed extend/stop reaching the watcher, also while
# another transaction holds the ledger lock, and a real control action reaching the watcher's
# lease are tested in test_tranches_single_lease_source.


# ================================================================ the loop's checkpoint call site

def test_external_probe_actual_controller_checkpoint_passes_detached_work(monkeypatch):
    """External probe test_checkpoint_wiring.py (unchanged)."""
    now = 10000.
    running = WorkerSlot(slot_id=0, gpu_id='0', proc=FakeProcess(return_code=None), launched_at=6400.,
        archived_elapsed_gpu_h=.25,
        cand=SimpleNamespace(candidate_id='running', method_family='structure_refilter', config_delta={}))
    detached = WorkerSlot(slot_id=1, gpu_id='1', proc=FakeProcess(return_code=0), launched_at=2800.,
        final_elapsed_gpu_h=.5, archived_elapsed_gpu_h=.1,
        cand=SimpleNamespace(candidate_id='ended', method_family='complexa_beam', config_delta={}))
    tick = MagicMock(return_value={'evidence': {}})
    deps = _checkpoint_dependencies(score_conversion_feedback_inflight=MagicMock(return_value=True), run_live_tick=tick)
    loop = SimpleNamespace(archive=FakeArchive(), target=SimpleNamespace(target_id='T'), pool=[running],
        unsettled=[detached], pending=[], cfg=object(), round_id=2, args=SimpleNamespace(max_wall_h=4.),
        elapsed_offset_h=0., started_monotonic=0., worker_gpu_count=2, latest_state=None,
        progress_checkpoint_at=0., loop_config=SimpleNamespace(progress_checkpoint_interval_seconds=0.),
        checkpoint_dependencies=deps)
    monkeypatch.setattr(controller, 'refresh_progress_checkpoint',
        lambda request, dependencies: refresh_progress_checkpoint(request, dependencies,
            wall_clock=lambda: now, monotonic_clock=lambda: 3600.))
    controller._TrancheLoop._checkpoint(loop, 1.)
    actual = tick.call_args.kwargs['inflight_gpu_h']
    expected = inflight_gpu_h([running, detached], now)
    print('checkpoint_wiring', {'actual': actual, 'planning_and_review': expected})
    assert actual == pytest.approx(expected)


def test_the_loop_checkpoint_passes_its_copies_outside_the_busy_and_load_counts(monkeypatch):
    requests = []
    monkeypatch.setattr(controller, "refresh_progress_checkpoint", lambda request, dependencies: requests.append(
        request) or ProgressCheckpointResult(last_checkpoint_at=1., latest_state=None, wrote_checkpoint=False))
    running = WorkerSlot(slot_id=0, gpu_id="0", proc=FakeProcess(return_code=None), launched_at=10.,
                         cand=SimpleNamespace(candidate_id="running", method_family="complexa_beam", config_delta={}))
    held = WorkerSlot(slot_id=1, gpu_id="1", proc=FakeProcess(return_code=0), launched_at=10.,
                      final_elapsed_gpu_h=.2, cand=SimpleNamespace(candidate_id="held", method_family="complexa_beam",
                                                                   config_delta={}))
    loop = SimpleNamespace(archive=FakeArchive(), target=SimpleNamespace(target_id="T"), pool=[running],
        unsettled=[held], pending=[], cfg=None, round_id=1, args=SimpleNamespace(max_wall_h=4.),
        elapsed_offset_h=0., started_monotonic=0., worker_gpu_count=1, latest_state=None,
        progress_checkpoint_at=0., loop_config=SimpleNamespace(progress_checkpoint_interval_seconds=0.),
        checkpoint_dependencies=None)
    controller._TrancheLoop._checkpoint(loop, 1.)
    assert list(requests[0].unsettled_slots) == [held]
    assert list(requests[0].worker_slots) == [running]  # busy/free/family-load counts see the pool only


# ================================================================ the restart's completion-marker read

@pytest.mark.parametrize("marker", ["absent", "present", "unreadable"])
def test_restart_reads_the_completion_marker_once_under_the_rule(bridge, tmp_path, monkeypatch, marker):
    adapter, action_, _, out = _claimed_L(bridge, tmp_path)
    adapter.adaptive = True
    slot = _finished(action_, out)
    slot.tick_id = "tick001"
    observe_worker(slot, now=118.0)  # its last receipt, written while it ran
    _dispatch(adapter.archive, slot)
    monkeypatch.setattr(controller, "_fence_started_dispatch_for_recovery", lambda d: True)
    seen = []
    monkeypatch.setattr(controller, "_parse_and_archive_worker_output",
                        lambda restored, **_kwargs: seen.append(restored.interruption_reason) or 0)
    if marker != "absent":
        path = _marker(adapter, slot, ended_at=118.0)
    if marker == "unreadable":
        for method in ("stat", "read_bytes", "read_text"):
            _fail_path(monkeypatch, method, path)
        with pytest.raises(RuntimeError, match=r"Cannot resume: settlement of previous workers \['d1'\] is pending"):
            _restart(adapter)
        assert seen == [] and "d1" not in controller._recovered_dispatch_ids(adapter.archive)
        return
    _restart(adapter)
    # An absent marker keeps its meaning: the restart lost the attempt (administrative).
    assert seen == ["controller_restart" if marker == "absent" else ""]


# ================================================================ frozen and qualification reads of R observations

@pytest.mark.parametrize("site", ["reference", "sample", "method_launch", "canonical_L_pose"])
@pytest.mark.parametrize("error", [EIO, ENOENT], ids=["transient", "missing"])
def test_an_R_observations_frozen_reads_follow_the_one_rule(tmp_path, monkeypatch, site, error):
    from trex.tests.fixtures.r_pose_support_and_evidence import _r_case
    record, row = _r_case(tmp_path, models=("esmfold2_fast",))
    frozen = record["frozen_input"]
    if site == "sample":  # the frozen R reference, read for every sample
        real = r_pose.sample_diagnostics
        def sample_diagnostics(**kwargs):
            if Path(kwargs["reference"]) == Path(frozen["reference_path"]):
                raise OSError(*error)
            return real(**kwargs)
        monkeypatch.setattr(r_pose, "sample_diagnostics", sample_diagnostics)
    else:
        failing = {"reference": frozen["reference_path"], "method_launch": row.artifacts["method_launch"],
                   "canonical_L_pose": frozen["canonical_L_pose"]["path"]}[site]
        real_sha = ingest.file_sha256
        def file_sha256(path):
            if str(path) == str(failing):
                raise OSError(*error)
            return real_sha(path)
        monkeypatch.setattr(ingest, "file_sha256", file_sha256)
    if error == EIO:
        with pytest.raises(StorageWriteError):  # retried by annotate's caller, never a recorded outcome
            ingest._r(None, record, 1, row)
        return
    # A missing file keeps its meaning (annotate: an incomplete row; one invalid sample; an invalid L pose).
    if site in ("reference", "method_launch"):
        with pytest.raises(FileNotFoundError):
            ingest._r(None, record, 1, row)
        return
    body, _ = ingest._r(None, record, 1, row)
    if site == "sample":
        assert all(s["mapping_status"] == "invalid" and s["reason"].startswith("FileNotFoundError")
                   for s in body["samples"])
    else:
        assert all(s["vs_canonical_pose"]["mapping_status"] == "invalid" for s in body["samples"])


@pytest.mark.parametrize("error", [EIO, ENOENT], ids=["transient", "missing"])
def test_r_policy_retries_a_transient_qualification_read(tmp_path, monkeypatch, error):
    policy = tmp_path / "policy.json"
    policy.write_text("{}")
    record = {"frozen_input": {"r_pose_policy": {"profile_id": "r_pose_heuristic_cr050_dockq023_v1",
                                                 "qualification": {"path": str(policy), "sha256": digest("q")}}}}
    real_sha = ingest.file_sha256
    def file_sha256(path):
        if Path(path) == policy:
            raise OSError(*error)
        return real_sha(path)
    monkeypatch.setattr(ingest, "file_sha256", file_sha256)
    if error == EIO:
        with pytest.raises(StorageWriteError):
            ingest.r_policy(record)
    else:
        profile, qualified = ingest.r_policy(record)
        assert profile is not None and qualified is False  # missing: unqualified


# ================================================================ no incremental charge past the durable receipt

def test_an_incremental_pass_whose_receipt_was_not_written_charges_nothing(bridge, tmp_path, monkeypatch,
                                                                              fake_generator):
    from trex.execution import worker_receipts
    adapter, candidate, _ = bridge
    adapter.archive._sequence_tranche_controller = adapter
    monkeypatch.setattr(controller, "_fence_started_dispatch_for_recovery", lambda d: True)
    monkeypatch.setattr(fake_generator_plugin, 'parse_records', lambda *a: [])
    # Two incremental passes inside the fixture's 0.1 GPU-h (360 s) lease.
    monkeypatch.setattr(fake_generator_plugin, "INCREMENTAL_PARSE_INTERVAL_S", 60.0)
    clear_backend_adapter_cache()
    adapter.ledger.dispatch_generation("g", token="tok")
    out = tmp_path / "out"
    out.mkdir()
    slot = WorkerSlot(0, "1", proc=FakeProcess(return_code=None), cand=candidate, out_dir=out, launched_at=1000.0)
    slot.tick_id = "tick001"
    _dispatch(adapter.archive, slot)
    dependencies = _dependencies(parse_incremental=controller._archive_incremental_output)
    def supervise(now):
        supervise_worker_slots([slot], archive=adapter.archive, target=adapter.target, auto_chain_sequence=[0],
                               dependencies=dependencies, clock=lambda: now)
    supervise(1100.0)  # receipt and incremental charge at 1100 s
    receipt = json.loads((out / "trex_worker_state.json").read_text())
    assert adapter.ledger.read()["batches"]["g"]["charged_gpu_h"] == pytest.approx(receipt["elapsed_gpu_h"])
    real = worker_receipts.observe_worker
    def disk_full(*_args, **_kwargs):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(worker_receipts, "observe_worker", disk_full)
    supervise(1200.0)  # the receipt write fails (swallowed); the incremental pass is due
    monkeypatch.setattr(worker_receipts, "observe_worker", real)
    assert slot.busy  # still running (inside its lease)
    charged = adapter.ledger.read()["batches"]["g"]["charged_gpu_h"]
    assert charged == pytest.approx(receipt["elapsed_gpu_h"], abs=1e-12)  # not charged to the 1200 s clock
    _restart(adapter)  # the controller crashed
    batch = adapter.ledger.read()["batches"]["g"]
    assert batch["batch_sealed"] and batch["charged_gpu_h"] == pytest.approx(receipt["elapsed_gpu_h"])


# ================================================================ other existence pre-checks on the path

def test_the_restart_reads_the_recovered_dispatch_index_under_the_rule(bridge, monkeypatch):
    adapter, _, _ = bridge
    adapter.archive._sequence_tranche_controller = adapter
    index = adapter.archive.root / controller.RECOVERED_DISPATCHES_FILE
    assert controller._recovered_dispatch_ids(adapter.archive) == set()  # absent: none recovered
    index.write_text(json.dumps({"dispatch_id": "d0"}) + "\n")
    switches = [_fail_path(monkeypatch, method, index) for method in ("stat", "read_text", "read_bytes")]
    with pytest.raises(RuntimeError, match="Cannot resume: .*recovered"):
        _restart(adapter)
    for switch in switches:
        switch["on"] = False
    assert controller._recovered_dispatch_ids(adapter.archive) == {"d0"}


@pytest.mark.parametrize("present", [True, False])
def test_a_transient_launch_configuration_read_is_pending_not_a_sealed_empty_batch(bridge, tmp_path, monkeypatch,
                                                                                      present):
    """failure_evidence.launch_configuration runs inside every archive append (append_charged_result)."""
    adapter, candidate, pdb = bridge
    adapter.archive._sequence_tranche_controller = adapter
    monkeypatch.setattr(fake_generator_plugin, 'parse_records', lambda *a: [_native(candidate, "r1", pdb, 0)])
    slot = _finished(candidate, tmp_path / "out")
    configuration = slot.out_dir / "launch_configuration.json"
    if present:
        from trex.execution.worker_accounting import launch_key
        configuration.write_text(json.dumps({"candidate_id":candidate.candidate_id,
            "worker_launch_key":launch_key(slot),"requested_config": {"num_designs": 1}}))
        switches = [_fail_path(monkeypatch, method, configuration) for method in ("stat", "read_text", "read_bytes")]
        with pytest.raises(SettlementPending):
            _parse(slot, adapter, .01)
        assert not adapter.ledger.read()["batches"]["g"]["batch_sealed"] and _rows(adapter.archive) == []
        for switch in switches:
            switch["on"] = False
    _parse(slot, adapter, .01)
    batch = adapter.ledger.read()["batches"]["g"]
    assert batch["batch_sealed"] and [r["source_ref"]["local_id"] for r in batch["final_rows"]] == ["r1"]
    row = next(r for r in adapter.archive.iter_records(ResultRecord) if r.result_id == "r1")
    assert ("effective_launch_config" in row.bins) is present  # absent: no configuration


@pytest.mark.parametrize("finish", ["while_draining_other_slot", "during_settlement", "after_deadline"])
def test_shutdown_settles_late_worker_marker_at_its_measured_end(bridge, tmp_path, monkeypatch, finish):
    adapter, candidate, _ = bridge
    adapter.archive._sequence_tranche_controller = adapter
    adapter.adaptive = True
    slot = _finished(candidate, tmp_path / "out")
    slot.proc.returncode = -15
    slots = [slot]
    now = 220.0
    measured_end = 224.24
    marker_written = False

    class Watcher:
        def join(self, timeout):
            nonlocal now
            if self.is_alive():
                now += min(timeout, measured_end - now)

        def is_alive(self):
            nonlocal marker_written
            if now < measured_end:
                return True
            if not marker_written:
                _marker(adapter, slot, ended_at=measured_end)
                marker_written = True
            return False

    slot.proc._trex_resource_watch = Watcher()
    adapter.ledger.charge_generation("g", cumulative_gpu_h=72.87 / 3600, final=False)
    monkeypatch.setattr(fake_generator_plugin, 'parse_records', lambda *args: [])
    if finish == "while_draining_other_slot":
        other = WorkerSlot(1, "2", proc=FakeProcess(return_code=0), cand=candidate, launched_at=now)
        def finish_other(timeout):
            nonlocal now
            assert slot.busy
            now = 240.0
            return 0
        other.proc.wait = finish_other
        slots.append(other)

    def parse(worker, **kwargs):
        return controller._parse_and_archive_worker_output(worker, **kwargs) if worker is slot else 0

    deadline = 223.0 if finish == "after_deadline" else 245.0
    report = drain_worker_slots(slots, grace_seconds_per_slot=60, archive=adapter.archive, target=adapter.target,
        auto_chain_sequence=[0], dependencies=_dependencies(parse_worker_output=parse), clock=lambda: now,
        campaign_deadline=222.0, settlement_deadline=deadline)
    batch = adapter.ledger.read()["batches"]["g"]
    assert report.drained_workers == len(slots) and report.parse_failures == 0
    assert now <= deadline
    if finish == "after_deadline":
        assert slot.busy and not batch["batch_sealed"] and not _rows(adapter.archive)
        assert batch["charged_gpu_h"] == pytest.approx(72.87 / 3600)
    else:
        assert marker_written and not slot.busy and batch["batch_sealed"]
        results = list(adapter.archive.iter_records(ResultRecord))
        assert report.archived_results == 0  # no native outputs
        assert len(results) == 1 and results[0].result_id.startswith("worker_completion_")
        assert results[0].gpu_h == pytest.approx((measured_end - 100.0) / 3600)
        assert batch["charged_gpu_h"] == pytest.approx(results[0].gpu_h)


@pytest.mark.parametrize("restart", [False, True])
def test_completion_write_failure_uses_the_watched_end_on_retry_and_restart(bridge, tmp_path, monkeypatch, restart):
    import subprocess
    import sys
    from trex.execution import resource_watch
    from trex.execution.worker_receipts import receipt_path, valid_receipt
    adapter, candidate, _ = bridge
    adapter.archive._sequence_tranche_controller = adapter
    adapter.adaptive = True
    slot = _finished(candidate, tmp_path / "out")
    with subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True) as worker:
        assert worker.wait(timeout=10) == 0
    slot.proc = worker
    adapter.archive.append(DispatchRecord("d1", slot.tick_id, candidate.candidate_id, "started",
        worker_started_at=slot.launched_at, output_dir=str(slot.out_dir), worker_slot="0", gpu_id="1",
        worker_process={"pid": worker.pid}))
    marker = resource_watch.marker_path(adapter, slot)
    monkeypatch.setattr(fake_generator_plugin, 'parse_records', lambda *args: [])
    monkeypatch.setattr(resource_watch, "time", SimpleNamespace(time=lambda: 118.0))
    with monkeypatch.context() as disk:
        def fail_write(path, row):
            raise OSError(*EIO)
        disk.setattr(resource_watch, "atomic_json", fail_write)
        resource_watch.start(adapter, slot)
        slot.proc._trex_resource_watch.join(timeout=5)
        assert not slot.proc._trex_resource_watch.is_alive() and not marker.exists()
        observe_worker(slot, now=136, return_code=0)
        receipt = json.loads(receipt_path(slot).read_text())
        assert valid_receipt(receipt, slot) and receipt["observed_at"] == 118
        with pytest.raises(SettlementPending):
            _parse(slot, adapter, 36 / 3600)
        assert not _rows(adapter.archive) and not adapter.ledger.read()["batches"]["g"]["batch_sealed"]
    if restart:
        _restart(adapter)  # The new process only has the exact end in the worker receipt.
    else:
        _parse(slot, adapter, 36 / 3600)
        assert json.loads(marker.read_text())["ended_at"] == 118
    [row] = list(adapter.archive.iter_records(ResultRecord))
    assert row.gpu_h == pytest.approx(18 / 3600)
    assert adapter.ledger.read()["batches"]["g"]["charged_gpu_h"] == receipt["elapsed_gpu_h"] == row.gpu_h


def test_finished_watcher_without_end_does_not_replace_lower_bound_or_settle(bridge, tmp_path):
    from trex.execution.worker_receipts import receipt_path
    adapter, candidate, _ = bridge
    adapter.archive._sequence_tranche_controller = adapter
    adapter.adaptive = True
    slot = _finished(candidate, tmp_path / "out")
    observe_worker(slot, now=110)
    before = receipt_path(slot).read_bytes()
    slot.proc._trex_resource_watch = SimpleNamespace(join=lambda timeout: None, is_alive=lambda: False)
    observe_worker(slot, now=136, return_code=0)
    with pytest.raises(SettlementPending, match="no measured completion"):
        _parse(slot, adapter, 36 / 3600)
    assert receipt_path(slot).read_bytes() == before
    assert not _rows(adapter.archive) and not adapter.ledger.read()["batches"]["g"]["batch_sealed"]
