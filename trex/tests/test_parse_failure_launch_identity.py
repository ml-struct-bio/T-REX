"""Parse-failure attribution follows the observed start, including after recovery.

CPU fixtures use actual archive/receipt/recovery code. No worker or predictor runs.
"""
from trex.tests.fixtures.archive_views import append_all
from dataclasses import replace
from types import SimpleNamespace
import pytest
from trex import controller
from trex.archive import Archive
from trex.dispatch_outcomes import dispatch_mode, unambiguous_launch_index
from trex.campaign.runtime import WorkerSlot
from trex.execution.worker_receipts import observe_worker
from trex.schemas import DispatchRecord, LaunchDecision, ResultRecord, to_jsonable
from trex.tests.fixtures.launch_exact_attribution import BAD_LINKS, _case

def _setup(tmp_path, kind):
    (candidate, launches, dispatch, _) = _case(kind)
    archive = Archive(tmp_path / 'archive')
    out = archive.root / 'worker_outputs' / 'fixture'
    out.mkdir(parents=True)
    dispatch = replace(dispatch, worker_started_at=100.0, worker_slot='0', gpu_id='1', output_dir=str(out))
    archive.append(candidate)
    append_all(archive, launches)
    archive.append(dispatch)
    slot = WorkerSlot(slot_id=0, gpu_id='1', cand=candidate, out_dir=out, launched_at=100.0, tick_id=dispatch.tick_id, dispatch_record=dispatch)
    return (archive, slot, dispatch)

def _parse_failures(archive):
    return [row for row in archive.iter_records(DispatchRecord) if row.status == 'parse_failed']

@pytest.mark.parametrize('kind', ['exact', 'same_selection_round', *BAD_LINKS])
def test_parse_failure_keeps_explicit_start_identity_without_latest_fallback(tmp_path, kind):
    (archive, slot, started) = _setup(tmp_path, kind)
    launches_path = archive.root / 'launch_decisions.jsonl'
    before_launches = launches_path.read_bytes() if launches_path.exists() else None
    before_start = to_jsonable(started)
    controller._append_parse_failed_dispatch_record(archive, slot, 'fixture parser failure')
    [failed] = _parse_failures(archive)
    assert failed.launch_id == started.launch_id
    assert dispatch_mode(failed, unambiguous_launch_index(archive.iter_records(LaunchDecision))) == ('explore' if kind in {'exact', 'same_selection_round'} else None)
    assert failed.tick_id == slot.tick_id
    assert failed.candidate_id == slot.cand.candidate_id
    assert failed.method_family == slot.cand.method_family
    assert failed.system_reason == 'fixture parser failure'
    assert failed.worker_slot == '0' and failed.gpu_id == '1'
    assert failed.output_dir == str(slot.out_dir)
    assert list(archive.iter_records(ResultRecord)) == []
    assert to_jsonable(list(archive.iter_records(DispatchRecord))[0]) == before_start
    if before_launches is not None:
        assert launches_path.read_bytes() == before_launches
    else:
        assert not launches_path.exists()
    recorded = (archive.root / 'dispatch_records.jsonl').read_bytes()
    controller._append_parse_failed_dispatch_record(archive, slot, 'fixture parser failure')
    assert (archive.root / 'dispatch_records.jsonl').read_bytes() == recorded
    assert slot.final_elapsed_gpu_h is None


def test_parse_failure_without_started_record_does_not_infer_one_from_archive(tmp_path):
    (archive, slot, _) = _setup(tmp_path, 'exact')
    slot.dispatch_record = None
    controller._append_parse_failed_dispatch_record(archive, slot, 'fixture parser failure')
    [failed] = _parse_failures(archive)
    assert failed.launch_id is None and dispatch_mode(failed, unambiguous_launch_index(archive.iter_records(LaunchDecision))) is None
    assert failed.candidate_id == slot.cand.candidate_id
    assert failed.system_reason == 'fixture parser failure'

def test_parse_failure_does_not_take_mode_from_a_different_worker_candidate(tmp_path):
    (archive, slot, started) = _setup(tmp_path, 'foreign')
    slot.dispatch_record = replace(started, candidate_id='C2')
    controller._append_parse_failed_dispatch_record(archive, slot, 'fixture parser failure')
    [failed] = _parse_failures(archive)
    assert failed.launch_id == 'L-foreign' and dispatch_mode(failed, unambiguous_launch_index(archive.iter_records(LaunchDecision))) is None
    assert failed.candidate_id == 'C1'

def test_parse_failure_does_not_treat_a_non_started_record_as_start_authority(tmp_path):
    (archive, slot, started) = _setup(tmp_path, 'exact')
    slot.dispatch_record = replace(started, status='dispatch_failed')
    controller._append_parse_failed_dispatch_record(archive, slot, 'fixture parser failure')
    [failed] = _parse_failures(archive)
    assert failed.launch_id == started.launch_id
    assert failed.attempt is None
    assert 'supervisor_mode' not in to_jsonable(failed)
    assert dispatch_mode(failed, unambiguous_launch_index(archive.iter_records(LaunchDecision))) == 'explore'

@pytest.mark.parametrize('kind', ['exact', 'missing', 'unknown'])
def test_recovery_retains_started_dispatch_for_parse_failure_and_replays_once(tmp_path, monkeypatch, kind):
    (archive, slot, started) = _setup(tmp_path, kind)
    observe_worker(slot, now=136.0, return_code=0)
    monkeypatch.setattr(controller, '_fence_started_dispatch_for_recovery', lambda record: True)
    recovered_slots = []

    def fail_parse(recovered, **kwargs):
        assert recovered.dispatch_record == started
        recovered_slots.append(recovered)
        raise ValueError('fixture recovery parser failure')
    monkeypatch.setattr(controller, '_parse_and_archive_worker_output', fail_parse)
    target = SimpleNamespace(target_id='fixture', chain_ids=['A'])
    controller._recover_worker_outputs(archive, target, [0])
    [failed] = _parse_failures(archive)
    assert failed.launch_id == started.launch_id
    assert dispatch_mode(failed, unambiguous_launch_index(archive.iter_records(LaunchDecision))) == ('explore' if kind == 'exact' else None)
    assert failed.system_reason.startswith('restart salvage: ValueError:')
    assert recovered_slots[0].dispatch_record == started
    [result] = list(archive.iter_records(ResultRecord))
    assert result.gpu_h == pytest.approx(0.01)
    assert result.parent_ids == [slot.cand.candidate_id]
    assert result.bins['failure_category'] == 'parser'
    assert controller._recovered_dispatch_ids(archive) == {started.dispatch_id}
    before = {name: (archive.root / name).read_bytes() for name in ('dispatch_records.jsonl', 'result_records.jsonl', controller.RECOVERED_DISPATCHES_FILE)}
    controller._recover_worker_outputs(archive, target, [0])
    assert len(recovered_slots) == 1
    assert {name: (archive.root / name).read_bytes() for name in before} == before

@pytest.mark.parametrize('malformed_id', [['L-original'], {'id': 'L-original'}])
def test_malformed_started_launch_id_keeps_raw_failure_and_cost(tmp_path, malformed_id):
    (archive, slot, started) = _setup(tmp_path, 'exact')
    slot.dispatch_record = replace(started, launch_id=malformed_id)
    slot.final_elapsed_gpu_h = 0.01
    before = (archive.root / 'launch_decisions.jsonl').read_bytes()
    for _ in range(2):
        controller._append_parse_failed_dispatch_record(archive, slot, 'fixture parser failure', target_id='fixture')
    [failed] = _parse_failures(archive)
    assert failed.launch_id == malformed_id and dispatch_mode(failed, unambiguous_launch_index(archive.iter_records(LaunchDecision))) is None
    assert slot.dispatch_record.launch_id == malformed_id
    [result] = list(archive.iter_records(ResultRecord))
    assert result.gpu_h == pytest.approx(0.01)
    assert result.bins['failure_category'] == 'parser'
    assert slot.archived_elapsed_gpu_h == pytest.approx(0.01)
    assert (archive.root / 'launch_decisions.jsonl').read_bytes() == before

@pytest.mark.parametrize('kind,mode', [('exact', 'explore'), ('absent_launches', None)])
@pytest.mark.parametrize('malformed_id', [['L-original'], {'id': 'L-original'}])
def test_malformed_launch_row_does_not_block_failure_cost_or_replace_valid_source(tmp_path, kind, mode, malformed_id):
    (archive, slot, started) = _setup(tmp_path, kind)
    (_, launches, _, _) = _case('exact')
    archive.append(replace(launches[0], launch_id=malformed_id))
    before = (archive.root / 'launch_decisions.jsonl').read_bytes()
    slot.final_elapsed_gpu_h = 0.01
    for _ in range(2):
        controller._append_parse_failed_dispatch_record(archive, slot, 'fixture parser failure', target_id='fixture')
    [failed] = _parse_failures(archive)
    assert failed.launch_id == started.launch_id and dispatch_mode(failed, unambiguous_launch_index(archive.iter_records(LaunchDecision))) == mode
    [result] = list(archive.iter_records(ResultRecord))
    assert result.gpu_h == pytest.approx(0.01)
    assert result.bins['failure_category'] == 'parser'
    assert slot.archived_elapsed_gpu_h == pytest.approx(0.01)
    assert (archive.root / 'launch_decisions.jsonl').read_bytes() == before
