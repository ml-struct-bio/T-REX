"""Dispatch attempts describe observed invocations, never inferred worker starts.

CPU fixtures exercise the actual queue, parse-failure, receipt and recovery
writers. They do not launch workers or qualify native scientific methods.
"""
from trex.tests.fixtures.archive_views import append_all
from dataclasses import fields, replace
import json
from types import SimpleNamespace
from typing import get_args, get_type_hints
from trex.dispatch_outcomes import dispatch_mode, unambiguous_launch_index
import pytest
from trex import controller
from trex.archive import Archive
from trex.campaign.runtime import WorkerSlot
from trex.execution.dispatch import PermanentDispatchSkip
from trex.execution.worker_receipts import observe_worker, restore_dispatch_records
from trex.schemas import DispatchRecord
from trex.schemas import DispatchRecord, ResultRecord, LaunchDecision, to_jsonable
from trex.tests.fixtures.dispatch_deferred_contract import _queue_fixture
from trex.tests.fixtures.launch_exact_attribution import BAD_LINKS, _case

from trex.tests.fixtures.dispatch_attempt_writers import _parse_fixture, _parse_failures  # noqa: F401


def test_attempt_is_nullable_without_changing_field_count_or_legacy_default():
    assert len(fields(DispatchRecord)) == 20
    assert set(get_args(get_type_hints(DispatchRecord)['attempt'])) == {int, type(None)}
    assert next((field for field in fields(DispatchRecord) if field.name == 'attempt')).default == 1

@pytest.mark.parametrize('attempt', [None, 1, 3])
def test_archive_preserves_valid_current_attempt_values_without_rewriting(tmp_path, attempt):
    archive = Archive(tmp_path)
    record = DispatchRecord('D-old', 'T-old', 'C-old', 'parse_failed', attempt=attempt)
    archive.append(record)
    path = archive.root / 'dispatch_records.jsonl'
    raw = path.read_bytes()
    [restored] = list(archive.iter_records(DispatchRecord))
    assert to_jsonable(restored) == to_jsonable(record)
    assert type(restored.attempt) is type(attempt)
    assert path.read_bytes() == raw

def test_archive_missing_historical_attempt_retains_original_default_and_bytes(tmp_path):
    archive = Archive(tmp_path)
    raw = {'dispatch_id': 'dispatch_deferred_historical', 'tick_id': 'old', 'candidate_id': 'C-old', 'status': 'dispatch_failed', 'system_reason': 'tranche:health_wait'}
    path = archive.root / 'dispatch_records.jsonl'
    path.write_text(json.dumps(raw) + '\n')
    before = path.read_bytes()
    [restored] = list(archive.iter_records(DispatchRecord))
    assert restored.attempt == 1
    assert restored.status == 'dispatch_failed'
    assert path.read_bytes() == before

def test_actual_deferral_records_null_then_preserves_nth_start_and_retry_state(tmp_path, monkeypatch):
    (archive, _, state, slots, pending, retries, _, run) = _queue_fixture(tmp_path, monkeypatch)
    retries['C1'] = 2
    state['defer'] = 'observation:af2_evaluator_unavailable'

    def launch(candidate, **kwargs):
        state['calls'].append(candidate.candidate_id)
        return (SimpleNamespace(pid=None, poll=lambda : None), tmp_path / 'outputs', '', '')
    assert run(launch) == 0
    [deferred] = list(archive.iter_records(DispatchRecord))
    assert deferred.status == 'dispatch_deferred' and deferred.attempt is None
    path = archive.root / 'dispatch_records.jsonl'
    raw = path.read_bytes()
    assert json.loads(raw)['attempt'] is None
    assert pending == ['C1'] and retries == {'C1': 2}
    assert state['calls'] == [] and (not slots[0].busy)
    assert run(launch, round_id=2) == 0
    assert path.read_bytes() == raw
    assert retries == {'C1': 2}
    state['defer'] = None
    assert run(launch, round_id=3) == 1
    rows = list(archive.iter_records(DispatchRecord))
    assert rows[0] == deferred
    assert rows[1].status == 'started' and rows[1].attempt == 3
    assert slots[0].dispatch_record == rows[1]
    assert retries == {} and pending == [] and (state['calls'] == ['C1'])

@pytest.mark.parametrize('failure', ['permanent', 'retry_exhausted'])
def test_actual_prestart_failures_keep_existing_positive_ordinal(tmp_path, monkeypatch, failure):
    (archive, _, _, slots, pending, retries, _, run) = _queue_fixture(tmp_path, monkeypatch)
    retries['C1'] = 2

    def fail(candidate, **kwargs):
        if failure == 'permanent':
            raise PermanentDispatchSkip('fixture invalid input')
        return None
    assert run(fail, max_dispatch_retries=2) == 0
    [record] = list(archive.iter_records(DispatchRecord))
    assert record.status == 'dispatch_failed' and record.attempt == 3
    assert pending == [] and (not slots[0].busy)

@pytest.mark.parametrize('kind', ['exact', 'same_selection_round', *BAD_LINKS])
def test_parse_failure_copies_start_attempt_independently_of_launch_resolution(tmp_path, kind):
    (archive, slot, started) = _parse_fixture(tmp_path, kind=kind)
    path = archive.root / 'dispatch_records.jsonl'
    original = path.read_bytes()
    controller._append_parse_failed_dispatch_record(archive, slot, 'fixture parse error')
    [failed] = _parse_failures(archive)
    assert failed.attempt == 3 and failed.launch_id == started.launch_id
    assert dispatch_mode(failed, unambiguous_launch_index(archive.iter_records(LaunchDecision))) == ('explore' if kind in {'exact', 'same_selection_round'} else None)
    assert path.read_bytes().startswith(original)
    assert list(archive.iter_records(ResultRecord)) == []

@pytest.mark.parametrize('attempt', [None, True, False, 0, -1, '3', 3.0, [], {}])
def test_parse_failure_does_not_invent_or_coerce_unknown_start_attempt(tmp_path, attempt):
    (archive, slot, started) = _parse_fixture(tmp_path, attempt=attempt)
    controller._append_parse_failed_dispatch_record(archive, slot, 'fixture parse error')
    [failed] = _parse_failures(archive)
    assert failed.attempt is None
    assert failed.launch_id == started.launch_id and dispatch_mode(failed, unambiguous_launch_index(archive.iter_records(LaunchDecision))) == 'explore'
    original = list(archive.iter_records(DispatchRecord))[0]
    assert type(original.attempt) is type(attempt)
    assert original.attempt == attempt

@pytest.mark.parametrize('source', ['none', 'mapping', 'object', 'foreign_candidate', 'dispatch_failed', 'dispatch_deferred', 'parse_failed'])
def test_parse_failure_requires_same_candidate_started_record_for_attempt(tmp_path, source):
    (archive, slot, started) = _parse_fixture(tmp_path)
    if source == 'none':
        slot.dispatch_record = None
    elif source == 'mapping':
        slot.dispatch_record = to_jsonable(started)
    elif source == 'object':
        slot.dispatch_record = SimpleNamespace(**to_jsonable(started))
    elif source == 'foreign_candidate':
        slot.dispatch_record = replace(started, candidate_id='C-other')
    else:
        slot.dispatch_record = replace(started, status=source)
    controller._append_parse_failed_dispatch_record(archive, slot, 'fixture parse error')
    [failed] = _parse_failures(archive)
    assert failed.attempt is None
    assert failed.candidate_id == 'C1'
    assert list(archive.iter_records(DispatchRecord))[0] == started

@pytest.mark.parametrize('launch_id', ['L-unresolved', None])
def test_unresolved_launch_link_keeps_known_attempt_and_exact_failure_cost(tmp_path, launch_id):
    (archive, slot, started) = _parse_fixture(tmp_path)
    slot.dispatch_record = replace(started, launch_id=launch_id)
    slot.final_elapsed_gpu_h = 0.01
    for _ in range(2):
        controller._append_parse_failed_dispatch_record(archive, slot, 'fixture parse error', target_id='fixture')
    [failed] = _parse_failures(archive)
    assert failed.attempt == 3 and failed.launch_id == launch_id
    assert dispatch_mode(failed, unambiguous_launch_index(archive.iter_records(LaunchDecision))) is None
    [result] = list(archive.iter_records(ResultRecord))
    assert result.gpu_h == pytest.approx(0.01)
    assert result.parent_ids == ['C1']
    assert result.bins['failure_category'] == 'parser'
    assert slot.archived_elapsed_gpu_h == pytest.approx(0.01)

@pytest.mark.parametrize('attempt', [3, None])
@pytest.mark.parametrize('kind', ['exact', 'missing', 'unknown'])
def test_recovery_replays_original_attempt_and_charges_parse_failure_once(tmp_path, monkeypatch, attempt, kind):
    (archive, slot, started) = _parse_fixture(tmp_path, kind=kind, attempt=attempt)
    observe_worker(slot, now=136.0, return_code=0)
    receipt = slot.out_dir / 'trex_worker_state.json'
    original_receipt = receipt.read_bytes()
    assert json.loads(original_receipt)['dispatch_record']['attempt'] == attempt
    monkeypatch.setattr(controller, '_fence_started_dispatch_for_recovery', lambda record: True)
    recovered = []

    def fail_parse(recovered_slot, **kwargs):
        assert recovered_slot.dispatch_record == started
        recovered.append(recovered_slot)
        raise ValueError('fixture recovery parse error')
    monkeypatch.setattr(controller, '_parse_and_archive_worker_output', fail_parse)
    target = SimpleNamespace(target_id='fixture', chain_ids=['A'])
    controller._recover_worker_outputs(archive, target, [0])
    [failed] = _parse_failures(archive)
    assert failed.attempt == attempt and failed.launch_id == started.launch_id
    [result] = list(archive.iter_records(ResultRecord))
    assert result.gpu_h == pytest.approx(0.01)
    assert result.parent_ids == ['C1'] and result.bins['failure_category'] == 'parser'
    assert controller._recovered_dispatch_ids(archive) == {started.dispatch_id}
    before = {name: (archive.root / name).read_bytes() for name in ('dispatch_records.jsonl', 'result_records.jsonl', controller.RECOVERED_DISPATCHES_FILE)}
    controller._recover_worker_outputs(archive, target, [0])
    assert len(recovered) == 1
    assert {name: (archive.root / name).read_bytes() for name in before} == before
    assert receipt.read_bytes() == original_receipt

@pytest.mark.parametrize('attempt', [3, None])
def test_receipt_restore_keeps_attempt_and_does_not_invent_one(tmp_path, attempt):
    (archive, slot, started) = _parse_fixture(tmp_path, attempt=attempt, archive_start=False)
    observe_worker(slot, now=136.0, return_code=0)
    restore_dispatch_records(archive)
    assert list(archive.iter_records(DispatchRecord)) == [started]
    before = (archive.root / 'dispatch_records.jsonl').read_bytes()
    restore_dispatch_records(archive)
    assert (archive.root / 'dispatch_records.jsonl').read_bytes() == before
