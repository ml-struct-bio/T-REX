"""Decision/launch/dispatch authority does not depend on a candidate hint.

CPU fixtures exercise real selection, queue audit and report boundaries. The
native dispatch callback is simulated; these tests qualify no provider, predictor,
biological success, throughput improvement or complete campaign execution.
"""

from trex.tests.fixtures.campaign_control import bridge
from dataclasses import replace
import json
from types import SimpleNamespace
from trex.dispatch_outcomes import dispatch_mode, unambiguous_launch_index
import pytest
from trex import campaign_contract, controller, supervisor
from trex.analysis import decision_trace
from trex.archive import Archive
from trex.campaign.runtime import WorkerSlot
from trex.execution.dispatch import DispatchQueueDependencies, PermanentDispatchSkip, dispatch_pending_to_free_slots
from trex.llm.context_packing import _candidates, _core_candidates, pack_request
from trex.schemas import ActionCandidate, DispatchRecord, LaunchDecision, SupervisorOutput, to_jsonable
from trex.tests.fixtures.candidate_hypothesis_runtime import compiled
from trex.tests.fixtures.campaign_control import action, campaign
from trex.tests.fixtures.selector import _sup_decision


def selected_launch(evidence, candidate, mode='explore'):
    decision = _sup_decision(candidate.candidate_id, mode, 1, global_rank=1)
    review = SupervisorOutput(True, False,  None, {name: float(name == mode) for name in ('exploit', 'rescue', 'explore')}, [decision], 'Selected from the actual fixture evidence', '{}', {'resolved_model_status': 'verified'}, [action(evidence, candidate)])
    (launches, _) = campaign_contract.select_launches(evidence, [candidate], review, slots=1, tick_id=evidence.tick_id, fallback_reason=None)
    assert len(launches) == 1
    return (decision, launches[0])

def audit_dispatch(tmp_path, candidate, launch, *, outcome):
    archive = Archive(tmp_path / 'mode-audit')
    archive.append(candidate)
    archive.append(launch)
    stored = (archive.root / 'action_candidates.jsonl').read_bytes()
    dependencies = DispatchQueueDependencies(prioritize_pending_queue=controller._prioritize_pending_queue, high_cost_defer_reason=lambda *args: None, latest_launch_decision=controller._latest_launch_decision, dispatch_record_metadata=controller._dispatch_record_metadata, short_id=controller._short_id, process_start_ticks=lambda _: 123)
    calls = []

    def native_callback(action_candidate, **kwargs):
        calls.append(action_candidate.candidate_id)
        if outcome == 'failed':
            raise PermanentDispatchSkip('Deterministic fixture rejection before native process creation')
        return (SimpleNamespace(pid=424242, poll=lambda : None), tmp_path / 'worker-output', '', '')
    pending = [candidate.candidate_id]
    slot = WorkerSlot(slot_id=0, gpu_id='fixture')
    started = dispatch_pending_to_free_slots([slot], pending, {candidate.candidate_id: candidate}, archive=archive, target=None, target_pdb=None, archive_root=archive.root, round_id=9, dispatch_candidate=native_callback, dependencies=dependencies, retry_counts={})
    assert calls == [candidate.candidate_id]
    assert pending == []
    assert started == int(outcome == 'started')
    assert (archive.root / 'action_candidates.jsonl').read_bytes() == stored
    rows = list(archive.iter_records(DispatchRecord))
    assert len(rows) == 1
    assert rows[0].status == ('started' if outcome == 'started' else 'dispatch_failed')
    assert rows[0].launch_id == launch.launch_id
    return rows[0]

@pytest.mark.parametrize('form', ['full', 'compact', 'core', 'packed'])
def test_actual_current_builder_and_role_views_have_no_copied_mode(campaign, form):
    (_, evidence, card, candidate) = compiled(campaign)
    assert not hasattr(candidate, 'supervisor_mode')
    assert 'supervisor_mode' not in to_jsonable(candidate)
    payload = json.loads(supervisor.build_user_prompt(evidence, [card], [candidate]))
    if form == 'packed':
        payload = json.loads(pack_request(payload, campaign_contract.system_prompt('supervisor'), role='supervisor')['validation_payload'])
    elif form in {'compact', 'core'}:
        _candidates(payload)
        if form == 'core':
            _core_candidates(payload)
    row = payload['candidates'][0]
    assert 'supervisor_mode' not in row
    assert 'supervisor_mode' not in row.get('intent_contract', {})

@pytest.mark.parametrize('mode', ['exploit', 'rescue', 'explore'])
def test_actual_candidate_decision_reaches_launch_without_mutating_candidate(campaign, mode):
    (_, evidence, _, candidate) = compiled(campaign)
    before = to_jsonable(candidate)
    (decision, launch) = selected_launch(evidence, candidate, mode)
    assert decision.mode == mode
    assert launch.mode == mode
    assert to_jsonable(candidate) == before
    assert not hasattr(candidate, 'supervisor_mode')

@pytest.mark.parametrize('outcome', ['started', 'failed'])
def test_actual_queue_audit_links_current_launch_mode(campaign, tmp_path, outcome):
    (_, evidence, _, current) = compiled(campaign)
    candidate = current
    (decision, launch) = selected_launch(evidence, candidate, 'explore')
    assert decision.mode == launch.mode == 'explore'
    row = audit_dispatch(tmp_path, candidate, launch, outcome=outcome)
    assert not hasattr(row, 'supervisor_mode')
    assert dispatch_mode(row, unambiguous_launch_index([launch])) == 'explore'
    assert launch.mode == 'explore'
    assert row.method_family == candidate.method_family

def test_missing_actual_launch_mode_stays_unknown_without_exploit_default(campaign):
    (_, _, _, current) = compiled(campaign)
    candidate = current
    launch = LaunchDecision('source-missing', 'tick', candidate.candidate_id, 'selected', None, 'No declared mode')
    metadata = controller._dispatch_record_metadata(cand=candidate)
    assert 'supervisor_mode' not in metadata
    assert 'supervisor_mode' not in controller._dispatch_record_metadata(cand=candidate)


def test_trace_uses_actual_current_launch_mode(campaign):
    (adapter, evidence, _, current) = compiled(campaign)
    candidate = current
    (_, launch) = selected_launch(evidence, candidate, 'explore')
    adapter.archive.append(evidence)
    adapter.archive.append(candidate)
    adapter.archive.append(launch)
    before = (adapter.archive.root / 'action_candidates.jsonl').read_bytes()
    traces = decision_trace(adapter.archive.root)
    (row,) = next((trace for trace in traces if trace['tick_id'] == evidence.tick_id))['launches']
    assert row['candidate_join_status'] == 'unique'
    assert row['mode'] == launch.mode == 'explore'
    assert row['mode'] == 'explore'
    assert (adapter.archive.root / 'action_candidates.jsonl').read_bytes() == before

@pytest.mark.parametrize('join', ['missing', 'ambiguous'])
def test_trace_reads_launch_mode_independently_of_candidate_join(campaign, join):
    (adapter, evidence, _, candidate) = compiled(campaign)
    (_, launch) = selected_launch(evidence, candidate, 'explore')
    adapter.archive.append(evidence)
    if join == 'ambiguous':
        adapter.archive.append(candidate)
        adapter.archive.append(replace(candidate, config_delta={'num_sequences': 3}))
    adapter.archive.append(launch)
    (row,) = next((trace for trace in decision_trace(adapter.archive.root) if trace['tick_id'] == evidence.tick_id))['launches']
    assert row['candidate_join_status'] == join
    assert row['mode'] == launch.mode == 'explore'

def test_snapshotless_current_queued_intents_recover_without_mode_writes(campaign, tmp_path):
    (_, evidence, _, current) = compiled(campaign)
    second = replace(current, candidate_id='second-snapshotless')
    archive = Archive(tmp_path / 'mode-recovery')
    for candidate in (current, second):
        (_, launch) = selected_launch(evidence, candidate, 'explore')
        archive.append(candidate)
        archive.append(launch)
    before = (archive.root / 'action_candidates.jsonl').read_bytes()
    assert controller._recover_undispatched_launch_ids(archive) == [current.candidate_id, second.candidate_id]
    assert (archive.root / 'action_candidates.jsonl').read_bytes() == before
    assert not hasattr(current, 'supervisor_mode')
    assert not hasattr(second, 'supervisor_mode')

@pytest.mark.parametrize('mode', ['chain_refilter', 'required_assessment'])
def test_system_launch_roles_are_kept_without_inventing_ere_classification(mode):
    candidate = ActionCandidate('system-mode-fixture', [], None, 'structure_refilter', {}, refilter_role='canonical_score_conversion')
    launch = LaunchDecision('system-launch', 'tick', candidate.candidate_id, 'selected', mode, 'System execution role')
    assert 'supervisor_mode' not in controller._dispatch_record_metadata(cand=candidate)
    row = DispatchRecord('system-dispatch', 'tick', candidate.candidate_id, 'started', launch_id=launch.launch_id)
    assert dispatch_mode(row, unambiguous_launch_index([launch])) == mode


def test_current_snapshotless_candidate_keeps_explicit_frozen_runtime_authority(campaign):
    from trex.candidate_execution import runtime_bucket_for
    _, evidence, _, candidate = compiled(campaign)
    before = to_jsonable(candidate)
    bucket = evidence.task_context['capabilities'][candidate.method_family]['runtime_bucket_id']
    assert not hasattr(candidate, 'feasibility')
    assert runtime_bucket_for(candidate, binding=bucket) == bucket
    assert to_jsonable(candidate) == before
