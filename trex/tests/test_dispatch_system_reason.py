"""Dispatch reasons are one field without a second alias; historical identity and queue admission stay exact."""
from copy import deepcopy
from dataclasses import fields, replace
import inspect, json
from types import SimpleNamespace
import pytest
from trex.archive import Archive
from trex.archive_schema import archive_layout
from trex.record_reconstruction import _reconstruct
from trex.identity import digest
from trex.schemas import DispatchRecord, to_jsonable
from trex import controller
from trex import dispatch_outcomes as outcomes
from trex.execution.dispatch import PermanentDispatchSkip
from trex.execution.worker_receipts import observe_worker, restore_dispatch_records
from trex.tests.fixtures.dispatch_deferred_contract import _queue_fixture
from trex.live_tick import _execution_realization_summary
from trex.tick.archive_snapshot import build_work_records
from trex.llm.context_packing import pack
VALUES = [None, '', False, 0, 'OSError: executable missing', 'high_cost_inflight_cap: active=1', 'stale scientific prefetch: expired']

def test_new_reason_is_one_field_not_a_second_alias():
    row = DispatchRecord('D', 'T', 'C', 'started', system_reason='worker subprocess started')
    names = [f.name for f in fields(DispatchRecord)]
    assert len(names) == 20 and (not hasattr(row, 'why'))
    assert to_jsonable(row)['system_reason'] == 'worker subprocess started'
    assert fields(DispatchRecord)[-1].default == ''
    assert fields(DispatchRecord)[-1].type == 'str'
    with pytest.raises(TypeError):
        DispatchRecord('D', 'T', 'C', 'started', why='retired')

@pytest.mark.parametrize('event', ['deferred', 'permanent', 'exhausted', 'started'])
def test_real_queue_writes_new_reason_and_preserves_admission_semantics(tmp_path, monkeypatch, event):
    (archive, candidate, state, slots, pending, retries, _, run) = _queue_fixture(tmp_path, monkeypatch)
    reason = 'observation:af2_evaluator_unavailable'
    if event == 'deferred':
        state['defer'] = reason
    if event == 'exhausted':
        retries[candidate.candidate_id] = 1

    def launch(*args, **kwargs):
        if event == 'permanent':
            raise PermanentDispatchSkip('fixture invalid input')
        if event == 'exhausted':
            return None
        return (SimpleNamespace(pid=None, poll=lambda : None), tmp_path / 'outputs', '', '')
    count = run(launch, max_dispatch_retries=1)
    (row,) = list(archive.iter_records(DispatchRecord))
    raw = to_jsonable(row)
    assert 'why' not in raw and isinstance(raw['system_reason'], str)
    if event == 'deferred':
        assert row.status == 'dispatch_deferred' and row.attempt is None
        assert row.system_reason == reason and pending == [candidate.candidate_id] and (retries == {}) and (count == 0)
    elif event == 'started':
        assert row.status == 'started' and row.system_reason.startswith('worker subprocess started from controller pending queue')
        assert count == 1 and (not pending)
    else:
        assert row.status == 'dispatch_failed' and row.attempt == (2 if event == 'exhausted' else 1) and (count == 0) and (not pending)
        assert 'fixture invalid input' in row.system_reason if event == 'permanent' else 'dispatch_fn returned None after bounded retries' in row.system_reason

def test_live_summary_reason_and_configuration_survive_same_role_packing(tmp_path, monkeypatch):
    (archive, candidate, state, slots, pending, retries, _, run) = _queue_fixture(tmp_path, monkeypatch)
    state['defer'] = 'observation:af2_evaluator_unavailable'
    assert run(lambda *a, **k: None) == 0
    dispatches = list(archive.iter_records(DispatchRecord))
    launches = list(archive.iter_records(__import__('trex.schemas', fromlist=['LaunchDecision']).LaunchDecision))
    execution = _execution_realization_summary([candidate], launches, dispatches, [])
    execution['work_records'] = build_work_records([candidate], dispatches, launches)
    dispatch = execution["mode_summary"]
    assert execution['by_family'][candidate.method_family]['defer_reasons'] == {'observation': 1}
    assert dispatch['dispatch_defer_reason_counts'] == {'observation': 1}
    body = {'task_context': {'summary_ref': {'row_sha256': 's'}}, 'evidence': {'execution_realization': execution}}
    for role in ('planner', 'supervisor'):
        (payload, receipt) = pack(body, 'system', role=role)
        packed = json.loads(payload)['evidence']['execution_realization']
        assert packed['by_family'][candidate.method_family]['defer_reasons'] == {'observation': 1}
        assert packed['work_records']['entries'][0]['requested_config'] == candidate.config_delta
