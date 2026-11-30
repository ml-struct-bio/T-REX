"""Explicit deferral changes audit meaning, not admission or retry policy.

Real archive and queue code run with a simulated native launch callback. These
CPU tests do not qualify native backends, providers or biological outcomes.
"""
from copy import deepcopy
from dataclasses import fields
import json
from types import SimpleNamespace
from typing import get_args, get_type_hints
import pytest
from trex.archive import Archive
from trex.archive_schema import archive_layout
from trex.campaign.runtime import WorkerSlot
from trex.dispatch_outcomes import classify_dispatch_outcome, count_dispatch_outcomes, is_dispatch_deferred
from trex.execution.dispatch import DispatchQueueDependencies, PermanentDispatchSkip, dispatch_pending_to_free_slots
from trex.schemas import DispatchRecord
from trex.schemas import ActionCandidate, DispatchRecord, LaunchDecision, to_jsonable

@pytest.mark.parametrize('status,dispatch_id,why,expected', [('dispatch_deferred', 'D1', 'new health reason', True), ('dispatch_deferred', 'D1', '', True), ('dispatch_failed', 'dispatch_deferred_old', 'tranche:health_wait', False), ('dispatch_failed', 'D1', 'high_cost_inflight_cap: active=1', False), ('dispatch_failed', 'deep_stall_throttle_old', '', False), ('dispatch_failed', 'D1', 'current tick state=deep_stall', False), ('dispatch_failed', 'D1', 'tranche:unknown_failure', False), ('dispatch_failed', 'D1', 'observation:af2_evaluator_unavailable', False), ('dispatch_failed', 'D1', 'OSError: executable unavailable', False), ('dispatch_failed', 'stale_prefetch_old', 'stale scientific prefetch', False), ('started', 'dispatch_deferred_old', 'high_cost_inflight_cap: old text', False), ('parse_failed', 'dispatch_deferred_old', 'current tick state=deep_stall', False), ('unknown', 'dispatch_deferred_old', 'high_cost_inflight_cap', False)])
@pytest.mark.parametrize('form', ['record', 'mapping'])
def test_deferred_interpretation_requires_explicit_status(status, dispatch_id, why, expected, form):
    record = DispatchRecord(dispatch_id, 'T1', 'C1', status, system_reason=why)
    value = to_jsonable(record) if form == 'mapping' else record
    before = deepcopy(to_jsonable(value))
    assert is_dispatch_deferred(value) is expected
    if expected:
        assert classify_dispatch_outcome(value) == 'dispatch_deferred'
    assert to_jsonable(value) == before

def test_malformed_historical_markers_do_not_create_a_deferral():
    for value in (None, True, 1, [], {}, {'dispatch_deferred_': 1}):
        record = {'status': 'dispatch_failed', 'dispatch_id': value, 'system_reason': value}
        assert not is_dispatch_deferred(record)

def test_stale_cancellation_and_real_failure_remain_distinct():
    rows = [{'status': 'dispatch_failed', 'dispatch_id': 'stale_prefetch_old'}, {'status': 'dispatch_failed', 'system_reason': 'cancelled deterministic diagnostic score-conversion reserve before dispatch'}, {'status': 'dispatch_failed', 'system_reason': 'OSError: launch failed'}, {'status': 'parse_failed'}, {'status': 'dispatch_deferred'}, {'status': 'dispatch_failed', 'dispatch_id': 'dispatch_deferred_old'}]
    before = deepcopy(rows)
    assert count_dispatch_outcomes(rows) == {'cancelled_before_start': 2, 'dispatch_deferred': 1, 'dispatch_failed': 2, 'parse_failed': 1}
    assert rows == before

def test_four_event_values_add_no_field_or_archive_rewrite(tmp_path):
    statuses = get_args(get_type_hints(DispatchRecord)['status'])
    assert set(statuses) == {'started', 'dispatch_deferred', 'dispatch_failed', 'parse_failed'}
    assert len(fields(DispatchRecord)) == 20
    stream = next((s for s in archive_layout()['streams'] if s['file_name'] == 'dispatch_records.jsonl'))
    status_field = next((f for f in stream['fields'] if f['name'] == 'status'))
    assert 'dispatch_deferred' in status_field['type']
    archive = Archive(tmp_path)
    records = [DispatchRecord(f'D-{s}', 'T1', 'C1', s, launch_id='L1') for s in statuses]
    for row in records:
        archive.append(row)
    path = tmp_path / 'dispatch_records.jsonl'
    before = path.read_bytes()
    restored = list(archive.iter_records(DispatchRecord))
    assert restored == records
    assert is_dispatch_deferred(next(row for row in restored if row.status == 'dispatch_deferred'))
    assert path.read_bytes() == before

from trex.tests.fixtures.dispatch_deferred_contract import _queue_fixture  # noqa: F401


@pytest.mark.parametrize('reason', ['tranche:evaluator_unavailable_new_generation_blocked', 'observation:af2_evaluator_unavailable', 'high_cost_inflight_cap: active=1'])
def test_actual_queue_deferral_is_nonterminal_idempotent_and_can_later_start(tmp_path, monkeypatch, reason):
    (archive, candidate, state, slots, pending, retries, audits, run) = _queue_fixture(tmp_path, monkeypatch)
    state['defer'] = reason
    retries['C1'] = 2

    def native_callback(candidate, **kwargs):
        state['calls'].append(candidate.candidate_id)
        return (SimpleNamespace(pid=None, poll=lambda : None), tmp_path / 'outputs', '', '')
    assert run(native_callback) == 0
    rows = list(archive.iter_records(DispatchRecord))
    assert len(rows) == 1
    deferred = rows[0]
    assert deferred.status == 'dispatch_deferred'
    assert deferred.launch_id == 'L1' and deferred.candidate_id == 'C1'
    assert deferred.system_reason == reason and deferred.worker_started_at is None
    assert state['calls'] == [] and pending == ['C1'] and (retries == {'C1': 2})
    assert not slots[0].busy
    raw = (archive.root / 'dispatch_records.jsonl').read_bytes()
    assert run(native_callback, round_id=2) == 0
    assert (archive.root / 'dispatch_records.jsonl').read_bytes() == raw
    assert pending == ['C1'] and retries == {'C1': 2}
    state['defer'] = None
    assert run(native_callback, round_id=3) == 1
    rows = list(archive.iter_records(DispatchRecord))
    assert rows[0] == deferred
    assert [r.status for r in rows] == ['dispatch_deferred', 'started']
    assert rows[0].dispatch_id != rows[1].dispatch_id
    assert rows[1].launch_id == 'L1' and rows[1].candidate_id == 'C1'
    assert rows[1].attempt == 3
    assert pending == [] and retries == {} and (state['calls'] == ['C1'])
    assert slots[0].busy

@pytest.mark.parametrize('failure', ['permanent', 'retry_exhaustion'])
def test_actual_prestart_failure_does_not_become_a_deferral(tmp_path, monkeypatch, failure):
    (archive, _, state, slots, pending, retries, _, run) = _queue_fixture(tmp_path, monkeypatch)

    def native_callback(candidate, **kwargs):
        state['calls'].append(candidate.candidate_id)
        if failure == 'permanent':
            raise PermanentDispatchSkip('fixture input is invalid')
        return None
    assert run(native_callback, max_dispatch_retries=1) == 0
    if failure == 'retry_exhaustion':
        assert pending == ['C1'] and retries == {'C1': 1}
        assert list(archive.iter_records(DispatchRecord)) == []
        assert run(native_callback, round_id=2, max_dispatch_retries=1) == 0
    rows = list(archive.iter_records(DispatchRecord))
    assert len(rows) == 1 and rows[0].status == 'dispatch_failed'
    assert not is_dispatch_deferred(rows[0])
    assert rows[0].launch_id == 'L1' and rows[0].candidate_id == 'C1'
    assert pending == [] and (not slots[0].busy)
    assert len(state['calls']) == (1 if failure == 'permanent' else 2)
