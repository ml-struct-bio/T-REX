"""Frozen original-API contracts for dispatch process grouping; CPU Slurm only."""
from copy import deepcopy
from dataclasses import fields
import importlib.util
import inspect
import json
import os
from pathlib import Path
import signal
import socket
from types import SimpleNamespace
import pytest
from trex import schemas, controller
from trex.archive import Archive
from trex.archive_schema import archive_layout
from trex.analysis import validate_archive
from trex.identity import digest
from trex.record_reconstruction import _reconstruct
from trex.schemas import ActionCandidate, DispatchRecord, to_jsonable
from trex.execution.worker_receipts import observe_worker, restore_dispatch_records
from trex.tests.fixtures.adaptive_timeout_and_backfill import _chain, _WorkerSlot
FLAT = ('worker_pid', 'worker_pgid', 'worker_pid_start_ticks', 'worker_host', 'slurm_job_id')
IDENTITY = {'pid': 4321, 'start_ticks': 987654, 'host': 'nodeA', 'slurm_job_id': '100'}
OLD_NAMES = 'dispatch_id tick_id candidate_id status launch_id worker_slot gpu_id output_dir parent_result_id parent_pdb_path method_family operator_id supervisor_mode refilter_role score_credit_basis worker_started_at progress_path progress_protocol_id worker_log_path target_chains_csv binder_chain worker_pid worker_pgid worker_pid_start_ticks worker_host slurm_job_id attempt why'.split()

def _new(identity):
    row = to_jsonable(DispatchRecord('D1', 'T1', 'C1', 'started'))
    row['worker_process'] = deepcopy(identity)
    return row

def _module():
    assert importlib.util.find_spec('trex.worker_process') is not None, 'common process reader missing'
    from trex import worker_process
    return worker_process

def test_current_schema_no_operator_or_flat_aliases():
    row = to_jsonable(DispatchRecord('D1', 'T1', 'C1', 'started'))
    assert 'worker_process' in row
    assert len(fields(DispatchRecord)) == 20
    assert not set(FLAT) & set(row)
    assert not set(FLAT) & set(inspect.signature(DispatchRecord).parameters)
    assert row['worker_process'] is None
    assert not any((hasattr(DispatchRecord('D1', 'T1', 'C1', 'started'), key) for key in FLAT))
    assert 'WorkerProcessIdentity' in vars(schemas)
    identity_type = schemas.WorkerProcessIdentity
    assert [x.name for x in fields(identity_type)] == ['pid', 'start_ticks', 'host', 'slurm_job_id']
    assert set(to_jsonable(identity_type(**IDENTITY))) == set(IDENTITY)

@pytest.mark.parametrize('identity', [None, {}, {'pid': None}, {'pid': 4321}, {'host': 'nodeA', 'slurm_job_id': '100'}, IDENTITY], ids=['null', 'empty', 'partial-null', 'pid-only', 'scope-only', 'full'])
def test_current_partial_null_codec_archive_and_hash_survive(tmp_path, identity):
    raw = _new(identity)
    original = deepcopy(raw)
    record = _reconstruct(DispatchRecord, raw)
    assert to_jsonable(record) == original
    assert type(record) is DispatchRecord and 'worker_process' in to_jsonable(record)
    assert digest(to_jsonable(record)) == digest(raw)
    assert raw == original
    archive = Archive(tmp_path / 'archive')
    archive.append(record)
    rows = list(Archive(archive.root).iter_records(DispatchRecord))
    assert len(rows) == 1 and to_jsonable(rows[0]) == original
    assert archive.read_skip_counts() == {}
    view = _module().view(rows[0])
    payload = identity or {}
    assert view == {'pid': payload.get('pid'), 'pgid': payload.get('pid'), 'start_ticks': payload.get('start_ticks'), 'host': payload.get('host'), 'slurm_job_id': payload.get('slurm_job_id')}

@pytest.mark.parametrize('partial', [False, True], ids=['full', 'partial'])
def test_durable_receipt_restores_original_process_shape_once(tmp_path, partial):
    archive = Archive(tmp_path / 'archive')
    candidate = ActionCandidate('C1', [], None, 'rfd4_proteina', {})
    archive.append(candidate)
    output = archive.root / 'worker_outputs' / 'launch' / 'results'
    output.mkdir(parents=True)
    raw = _new(IDENTITY)
    raw.update(worker_started_at=100.0, output_dir=str(output), worker_slot='0', gpu_id='0')
    if partial:
        raw['worker_process'] = {'pid': None, 'host': 'nodeA', 'slurm_job_id': '100'}
    dispatch = _reconstruct(DispatchRecord, raw)
    slot = SimpleNamespace(proc=SimpleNamespace(), cand=candidate, out_dir=output, launched_at=100.0, tick_id='T1', slot_id=0, gpu_id='0', dispatch_record=dispatch)
    observe_worker(slot, now=160.0, return_code=0)
    path = output / 'trex_worker_state.json'
    contents = json.loads(path.read_text())
    assert contents['dispatch_record'] == raw
    original_bytes = path.read_bytes()
    restore_dispatch_records(archive)
    restore_dispatch_records(archive)
    (restored,) = list(archive.iter_records(DispatchRecord))
    assert to_jsonable(restored) == raw and digest(to_jsonable(restored)) == digest(raw)
    assert path.read_bytes() == original_bytes
    assert _module().view(restored) == _module().view(raw)
    assert contents['elapsed_gpu_h'] == pytest.approx(1 / 60)

@pytest.mark.parametrize('leader_alive', [False, True], ids=['group-only', 'leader-and-group'])
def test_fencing_keeps_old_independent_group_and_derived_new_group(monkeypatch, leader_alive):
    raw = _new(IDENTITY)
    monkeypatch.setenv('SLURM_JOB_ID', '100')
    monkeypatch.setattr(controller.socket, 'gethostname', lambda : 'nodeA')
    monkeypatch.setattr(controller, '_pid_alive', lambda pid: leader_alive)
    stopped = []
    expected_group = 4321
    monkeypatch.setattr(controller, '_pgid_alive', lambda pgid: not stopped)
    monkeypatch.setattr(controller, '_pid_start_ticks', lambda pid: 987654 if leader_alive else None)
    monkeypatch.setattr(controller.os, 'killpg', lambda pgid, sig: stopped.append((pgid, sig)))
    assert controller._fence_started_dispatch_for_recovery(_reconstruct(DispatchRecord, raw))
    assert stopped == [(expected_group, signal.SIGTERM)]

def test_pid_reuse_never_signals_the_new_process(monkeypatch):
    raw = _new(IDENTITY)
    monkeypatch.setenv('SLURM_JOB_ID', '100')
    monkeypatch.setattr(controller.socket, 'gethostname', lambda : 'nodeA')
    monkeypatch.setattr(controller, '_pid_alive', lambda pid: True)
    monkeypatch.setattr(controller, '_pgid_alive', lambda pgid: True)
    monkeypatch.setattr(controller, '_pid_start_ticks', lambda pid: 987655)
    monkeypatch.setattr(controller.os, 'killpg', lambda *a: pytest.fail('unrelated reused PID signalled'))
    assert controller._fence_started_dispatch_for_recovery(_reconstruct(DispatchRecord, raw))

@pytest.mark.parametrize('status', ['COMPLETED', 'RUNNING'])
def test_old_allocation_check_retains_partial_scope_without_touching_local_pid(monkeypatch, status):
    raw = _new({'pid': None, 'start_ticks': None, 'host': 'oldNode', 'slurm_job_id': '100'})
    monkeypatch.setenv('SLURM_JOB_ID', '200')
    monkeypatch.setattr(controller.subprocess, 'run', lambda *a, **kw: SimpleNamespace(returncode=0, stdout=status))
    monkeypatch.setattr(controller, '_pid_alive', lambda pid: pytest.fail('old allocation treated as local process'))
    record = _reconstruct(DispatchRecord, raw)
    assert controller._fence_started_dispatch_for_recovery(record) == (status == 'COMPLETED')

def test_capture_retains_scope_when_pid_read_fails(monkeypatch):
    module = _module()
    monkeypatch.setattr(module.socket, 'gethostname', lambda : 'nodeA')
    monkeypatch.setenv('SLURM_JOB_ID', '100')

    class BadProcess:

        @property
        def pid(self):
            raise ValueError('synthetic unavailable PID')
    (identity, reason) = module.capture(BadProcess(), process_start_ticks=lambda pid: 99)
    assert to_jsonable(identity) == {'pid': None, 'start_ticks': None, 'host': 'nodeA', 'slurm_job_id': '100'}
    assert 'synthetic unavailable PID' in reason

def test_actual_queue_writer_records_one_identity_with_existing_timing(tmp_path, monkeypatch):
    monkeypatch.setenv('SLURM_JOB_ID', '100')
    archive = Archive(tmp_path / 'archive')
    candidate = _chain('chain_process')
    archive.append(candidate)
    pending = [candidate.candidate_id]
    output = archive.root / 'worker_outputs' / 'launch'
    output.mkdir(parents=True)
    proc = SimpleNamespace(pid=424242)
    slot = _WorkerSlot(slot_id=0, gpu_id='1')
    count = controller._dispatch_pending_to_free_slots([slot], pending, {candidate.candidate_id: candidate}, archive=archive, target=None, target_pdb=None, archive_root=archive.root, round_id=1, dispatch_fn=lambda *a, **kw: (proc, output, '', ''), dispatch_retries={})
    assert count == 1 and (not pending)
    (dispatch,) = list(archive.iter_records(DispatchRecord))
    raw = to_jsonable(dispatch)
    assert 'worker_process' in raw and (not set(FLAT) & set(raw))
    assert raw['worker_process']['pid'] == 424242
    assert raw['worker_process']['host'] == socket.gethostname()
    assert raw['worker_process']['slurm_job_id'] == '100'
    assert raw['worker_started_at'] == slot.launched_at
    assert _module().view(dispatch)['pgid'] == 424242

@pytest.mark.parametrize('bad', [[], False, '4321', {'pid': True}, {'pid': 4.5}, {'host': 7}, {'pgid': 3}])
def test_invalid_new_process_shapes_are_rejected_without_coercion(bad):
    with pytest.raises((TypeError, ValueError)):
        _reconstruct(DispatchRecord, _new(bad))

def test_mixed_flat_and_nested_identity_is_not_silently_reinterpreted():
    row = _new(IDENTITY)
    row['worker_pgid'] = 8765
    with pytest.raises((TypeError, ValueError)):
        _reconstruct(DispatchRecord, row)
