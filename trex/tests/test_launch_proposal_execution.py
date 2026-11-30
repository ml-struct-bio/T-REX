"""Proposal, approval, actual worker start and results are separate facts."""

from trex.tests.fixtures.campaign_control import bridge
from trex.schemas import LaunchDecision
from copy import deepcopy
from dataclasses import replace
import pytest
from trex import campaign_contract
from trex.archive import Archive
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import apply_actions
from trex.identity import RecordRef
from trex.live_tick import _execution_realization_summary, _resolve_dispatch_launch, _unambiguous_launch_index
from trex.schemas import CandidateDecision, DispatchRecord, LaunchDecision, ResultRecord, SupervisorDecision, SupervisorOutput, to_jsonable
from trex.tests.fixtures.campaign_control import campaign, action, built

from trex.tests.fixtures.launch_proposal_execution import _proposed  # noqa: F401


def _record(out):
    return SupervisorDecision('T-select', {}, out.candidate_decisions, [], False, out.rationale)

def test_ranked_proposal_alone_is_not_approval_or_worker_execution(campaign):
    (adapter, evidence) = campaign
    (_, candidate) = built(evidence)
    (out, _) = _proposed(evidence, candidate, request_execution=False)
    (launches, _) = campaign_contract.select_launches(evidence, [candidate], out, slots=1, tick_id='T-select', fallback_reason=None)
    assert launches == []
    row = _execution_realization_summary([candidate], [], [], [_record(out)])['by_family'][candidate.method_family]
    assert row['proposed'] == 1 and row['selected'] == row['started'] == 0
    assert candidate.candidate_id not in adapter.ledger.read()['batches']

def test_approval_retains_exact_action_snapshot_without_launch_duplicate(campaign):
    (adapter, evidence) = campaign
    (_, candidate) = built(evidence)
    (out, command) = _proposed(evidence, candidate)
    (launches, _) = campaign_contract.select_launches(evidence, [candidate], out, slots=1, tick_id='T-select', fallback_reason=None)
    assert len(launches) == 1
    chosen = launches[0]
    assert chosen.mode == 'explore'
    assert chosen.system_reason is None
    before_actions = deepcopy(out.actions)
    approved = apply_actions(adapter, evidence.task_context, out.actions, [candidate], decision_id='phase-proof', selected_launches=launches, candidate_decisions=out.candidate_decisions)
    assert candidate.candidate_id in approved
    state = adapter.ledger.read()
    batch = state['batches'][candidate.candidate_id]
    assert batch['candidate_id'] == candidate.candidate_id
    assert batch['approved_launch']['launch_id'] == chosen.launch_id
    assert batch['approved_launch']['candidate_id'] == chosen.candidate_id
    assert batch['approved_launch'] == to_jsonable(chosen)
    assert state['scientific_decisions'][batch['wave_request_id']]['launch_expectations'][candidate.candidate_id]['reasoning_trace'] == out.candidate_decisions[0].reasoning_trace
    saved_action = batch['approval_action']
    assert saved_action['subject_ref']['kind'] == 'candidate'
    assert saved_action['subject_ref']['local_id'] == chosen.candidate_id
    assert saved_action['subject_ref']['archive_id'] == adapter.origin
    assert saved_action['snapshot_id'] == evidence.task_context['snapshot_id']
    snapshot = runtime.load_snapshot(adapter, saved_action['snapshot_id'])
    for ref in saved_action['reason_refs']:
        assert snapshot.resolve(RecordRef(**ref)) is not None
    assert out.actions == before_actions
    assert batch['dispatch_state'] == 'reserved'
    row = _execution_realization_summary([candidate], launches, [], [_record(out)])['by_family'][candidate.method_family]
    assert row['proposed'] == row['selected'] == 1
    assert row['started'] == 0 and row['selected_not_started'] == 1
    pending = []
    runtime.queue_approved_generation(adapter, pending)
    assert candidate.candidate_id in pending
    assert list(adapter.archive.iter_records(DispatchRecord)) == []
    assert next((r for r in adapter.archive.iter_records(LaunchDecision) if r.candidate_id == candidate.candidate_id)).launch_id == chosen.launch_id

def test_actual_start_and_failed_result_do_not_rewrite_selection(campaign):
    (adapter, evidence) = campaign
    (_, candidate) = built(evidence)
    (out, _) = _proposed(evidence, candidate)
    (launches, _) = campaign_contract.select_launches(evidence, [candidate], out, slots=1, tick_id='T-select', fallback_reason=None)
    chosen = launches[0]
    dispatch = DispatchRecord('D-start', 'T-later', candidate.candidate_id, 'started', launch_id=chosen.launch_id, method_family=candidate.method_family, worker_started_at=1000.0)
    row = _execution_realization_summary([candidate], launches, [dispatch], [_record(out)])['by_family'][candidate.method_family]
    assert row['selected'] == row['started'] == 1 and row['selected_not_started'] == 0
    assert _resolve_dispatch_launch(dispatch, _unambiguous_launch_index(launches)) == chosen
    result = ResultRecord(result_id='R-error', target_id=evidence.target_id, method_family=candidate.method_family,  parent_ids=[candidate.candidate_id], metrics={},   gpu_h=0.01, exit_status='error')
    adapter.archive.append(chosen)
    adapter.archive.append(dispatch)
    adapter.archive.append(result)
    assert list(adapter.archive.iter_records(LaunchDecision))[-1].status == 'selected'
    assert list(adapter.archive.iter_records(DispatchRecord))[-1].status == 'started'
    stored = next((r for r in adapter.archive.iter_records(ResultRecord) if r.result_id == result.result_id))
    assert stored.exit_status == 'error' and candidate.candidate_id in stored.parent_ids

@pytest.mark.parametrize('damage', ['missing', 'unknown', 'wrong_candidate'])
def test_unresolved_dispatch_does_not_borrow_another_selection(campaign, damage):
    (_, evidence) = campaign
    (_, candidate) = built(evidence)
    (out, _) = _proposed(evidence, candidate)
    (launches, _) = campaign_contract.select_launches(evidence, [candidate], out, slots=1, tick_id='T-select', fallback_reason=None)
    dispatch = DispatchRecord('D1', 'T-later', candidate.candidate_id, 'started', launch_id=launches[0].launch_id, method_family=candidate.method_family)
    if damage == 'missing':
        dispatch = replace(dispatch, launch_id=None)
    elif damage == 'unknown':
        dispatch = replace(dispatch, launch_id='L-missing')
    else:
        dispatch = replace(dispatch, candidate_id='C-other')
    assert _resolve_dispatch_launch(dispatch, _unambiguous_launch_index(launches)) is None

@pytest.mark.parametrize('metadata', [{'mode': 'explore'}, {'mode': 'explore', 'source': 'llm_adaptive', 'snapshot_id': 'historical-id'}])
def test_old_and_reduced_launch_rows_keep_original_metadata_and_bytes(tmp_path, metadata):
    archive = Archive(tmp_path)
    launch = LaunchDecision(launch_id='L1', tick_id='T1', candidate_id='C1', status='selected', mode=None, system_reason='Original reason')
    archive.append(launch)
    path = tmp_path / 'launch_decisions.jsonl'
    raw = path.read_bytes()
    assert to_jsonable(list(archive.iter_records(LaunchDecision))[0]) == to_jsonable(launch)
    assert path.read_bytes() == raw
