"""Campaign decision boundaries; no predictor/provider qualification claims."""
from trex.decision_rule_profiles import a5x_decision_rules
from trex.candidate_comparisons import local_baseline_id
import copy
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path
import pytest
from trex.candidate_hypotheses import candidate_intent_contracts, hypothesis_revision_index
from trex import campaign_contract
from trex.archive import Archive
from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE, STRUCTURAL_GOAL_PROFILE
from trex.identity import digest
from trex.evaluation_policy import record_binding
from trex.planner import _materialize_cards, _repair_planner_schema_drift, _validate_schema, build_user_prompt, planner_system_prompt
from trex.schemas import CandidateDecision, HypothesisCard, LaunchDecision, ResultRecord, SupervisorOutput, to_jsonable
from trex.supervisor import build_user_prompt as supervisor_prompt, supervisor_system_prompt
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import apply_actions
from trex.execution.provider_budget import ProviderBudget
from trex.tests.fixtures.tranche_controller import bridge, add_final
from trex.tests.fixtures.planner_parsing import _empty_evidence

from trex.tests.fixtures.campaign_control import campaign, card, built, action, launch  # noqa: F401


def test_observation_intent_survives_prompt_materialization_and_archive(campaign):
    (adapter, evidence) = campaign
    (hypothesis, candidate) = built(evidence)
    assert not hasattr(hypothesis, 'predicted_metric_changes')
    assert 'intent' not in candidate.intent_contract
    assert candidate_intent_contracts(candidate, hypothesis_revision_index([hypothesis]), archive_id=adapter.origin)[0]['intent'] == 'evidence_acquisition'
    assert candidate.parent_result_id == 'r'
    adapter.archive.append(hypothesis)
    restored = list(Archive(adapter.archive.root).iter_records(HypothesisCard))[-1]
    assert restored == hypothesis
    planner = json.loads(build_user_prompt(evidence, [], []))
    supervisor = json.loads(supervisor_prompt(evidence, [hypothesis], [candidate]))
    assert planner['task_context'] == supervisor['task_context']
    assert len(planner['task_context']['methods']) == 1
    assert 'capability_notes' not in supervisor['candidates'][0]
    for prompt in (planner_system_prompt(), supervisor_system_prompt(), json.dumps(planner)):
        assert 'SU/worker-GPU-hour remains primary' not in prompt
        assert 'TM0.8' not in prompt

def test_fresh_expectations_are_prose_without_threshold_repair_or_scoring(campaign):
    from trex.identity import RecordRef
    (_, evidence) = campaign
    original = {'cards': [card(evidence)]}
    assert _repair_planner_schema_drift(copy.deepcopy(original), allowed_evidence_refs={'evidence'}) == (original, [])
    structural = card(evidence)
    baseline = RecordRef(**structural['comparison_refs'][0]['ref']).key
    structural.update(intent='structural_improvement')
    allowed = {'evidence', baseline}
    valid = {'abstain': False, 'confidence': 0.5, 'cards': [structural], 'rationale': 'fixture'}
    assert _validate_schema(copy.deepcopy(valid), allowed_evidence_refs=allowed) == (True, '')
    structural['description'] += '\nPrediction: canonical retention may improve; no numeric gain is imposed.'
    hypothesis = _materialize_cards({'cards':[structural]},target_id=evidence.target_id,tick_id=1)[0]
    assert hypothesis.description == structural['description']
    assert not hasattr(hypothesis,'predicted_metric_changes')

def test_one_result_may_be_both_justification_and_measured_comparison(campaign):
    from trex.identity import RecordRef
    (_, evidence) = campaign
    value = card(evidence)
    ref = value['comparison_refs'][0]['ref']
    key = RecordRef(**ref).key
    value.update(intent='structural_improvement', evidence_refs=[key])
    original = copy.deepcopy(value)
    obj = {'abstain': False, 'confidence': 0.5, 'cards': [value], 'rationale': 'parent-relative trial'}
    assert _validate_schema(obj, allowed_evidence_refs={key}) == (True, '')
    hypothesis = _materialize_cards(obj, target_id=evidence.target_id, tick_id=1)[0]
    candidate = campaign_contract.build_candidates([hypothesis], evidence)[0]
    assert local_baseline_id(candidate, archive_id=evidence.task_context['archive_id']) == ref['local_id']
    assert hypothesis.evidence_refs == [key] and hypothesis.comparison_refs == [{'ref': ref,'primary':True}]
    assert 'comparison_refs' not in candidate.intent_contract
    assert candidate_intent_contracts(candidate, hypothesis_revision_index([hypothesis]), archive_id=evidence.task_context['archive_id'])[0]['comparison_refs'] == [{'ref': ref,'primary':True}]
    assert value == original

def test_flat_native_configuration_cannot_silently_use_defaults(campaign):
    (_, evidence) = campaign
    obj = {'abstain': False, 'confidence': 0.7, 'cards': [card(evidence)], 'rationale': 'bounded probe'}
    obj['cards'][0]['config_delta_suggestions'] = {'num_sequences': 2}
    (ok, why) = _validate_schema(obj, allowed_evidence_refs={'evidence'})
    assert not ok and "Unexpected hypothesis fields: ['config_delta_suggestions']" in why

def test_execution_parent_and_measured_comparator_are_independent(campaign):
    from trex.execution.campaign_runtime import validate_parent
    (adapter, evidence) = campaign
    original = next(adapter.archive.iter_records(ResultRecord))
    assert adapter.observation_profile == adapter.evaluation_policy.observation_profile
    adapter.archive.append(replace(original, result_id='poor_descendant', metrics={'pLDDT': 60.0},
        bins={**original.bins, **record_binding(adapter.evaluation_policy)}))
    evidence = replace(evidence, task_context=runtime.project(adapter, evidence))
    refs = {row['ref']['local_id']: row['ref'] for row in evidence.task_context['input_rows']}
    value = card(evidence)
    value.update(comparison_refs=[{'ref': refs['poor_descendant']}], proposals=[dict(proposal, execution_parent_ref=refs[original.result_id]) for proposal in value['proposals']])
    obj = {'abstain': False, 'confidence': 0.7, 'cards': [value], 'rationale': 'same original input, separate measured baseline'}
    assert _validate_schema(obj, allowed_evidence_refs={'evidence'}) == (True, '')
    hypothesis = _materialize_cards(obj, target_id=evidence.target_id, tick_id=1)[0]
    candidate = campaign_contract.build_candidates([hypothesis], evidence)[0]
    assert candidate.parent_result_id == original.result_id
    assert local_baseline_id(candidate, archive_id=evidence.task_context['archive_id']) == 'poor_descendant'
    assert validate_parent(adapter, candidate)[1] == original.result_id
    assert 'comparison_refs' not in candidate.intent_contract
    assert candidate_intent_contracts(candidate, hypothesis_revision_index([hypothesis]), archive_id=adapter.origin)[0]['comparison_refs'] == [{'ref': refs['poor_descendant']}]
    adapter.archive.append(hypothesis)
    assert list(Archive(adapter.archive.root).iter_records(HypothesisCard))[-1].proposals[0]['execution_parent_ref'] == refs[original.result_id]
    changed = replace(hypothesis, proposals=[{**hypothesis.proposals[0], 'execution_parent_ref': refs['poor_descendant']}])
    assert campaign_contract.build_candidates([changed], evidence)[0].candidate_id != candidate.candidate_id
    foreign = {**refs[original.result_id], 'archive_id': '00000000-0000-0000-0000-000000000001'}
    (built, rejected) = campaign_contract.build_with_rejections([replace(hypothesis, proposals=[{**hypothesis.proposals[0], 'execution_parent_ref': foreign}])], evidence)
    assert built == [] and rejected[0].code == 'execution_parent_invalid'
    assert 'Execution parent absent' in rejected[0].reason

def test_unsupported_route_continue_fails_before_ledger(campaign):
    from trex.execution.control_actions import validate_shape
    from trex.supervisor import _validate_schema as validate_supervisor
    (adapter, evidence) = campaign
    (_, candidate) = built(evidence)
    invalid = action(evidence, candidate, kind='route', local='proteinmpnn_redesign')
    before = adapter.ledger.read()
    with pytest.raises(ValueError, match='Action/subject'):
        validate_shape(invalid)
    obj = {'abstain': False, 'confidence': 0.8, 'mode_mixture': {'exploit': 1, 'rescue': 0, 'explore': 0}, 'candidate_decisions': [], 'actions': [invalid], 'rationale': 'observed probe'}
    (ok, why) = validate_supervisor(obj, set())
    assert not ok and 'Action/subject' in why
    with pytest.raises(ValueError, match='Action/subject'):
        apply_actions(adapter, evidence.task_context, [invalid], [], decision_id='unsupported')
    assert adapter.ledger.read() == before

def test_measured_parent_inherits_design_input_and_metric_reference(campaign, tmp_path, monkeypatch):
    from trex.af2_observation import file_sha256
    from trex.execution.result_processing import WorkerOutputRequest, OutputParserRegistry, process_worker_output
    (adapter, evidence) = campaign
    original = next(adapter.archive.iter_records(ResultRecord))
    reference = tmp_path / 'immutable_design.pdb'
    reference.write_bytes(Path(original.artifacts['pdb_path']).read_bytes())
    measured_input = tmp_path / 'measured_input.pdb'
    measured_input.write_bytes(reference.read_bytes() + b'REMARK sequence-threaded design input\n')
    prediction = tmp_path / 'prediction.pdb'
    prediction.write_text('must never become the redesign backbone\n')
    report_path = tmp_path / 'af2_report.json'
    report_path.write_text(json.dumps({'input_pdb': str(measured_input), 'execution_input': {'input_sha256': file_sha256(measured_input)}, 'metric_audit': {'status': 'passed', 'metric_reference_pdb': str(reference), 'metric_reference_sha256': file_sha256(reference)}}))
    observation = replace(original, result_id='measured', method_family='structure_refilter', artifacts={'pdb_path': str(prediction), 'af2_report_path': str(report_path), 'af2_report_sha256': file_sha256(report_path)})
    adapter.archive.append(observation)
    evidence = replace(evidence, task_context=runtime.project(adapter, evidence))
    row = next((row for row in evidence.task_context['input_rows'] if row['ref']['local_id'] == 'measured'))
    value = card(evidence)
    value['comparison_refs'] = [{'ref':row['ref'],'primary':True}]
    value['proposals'][0]['execution_parent_ref'] = row['ref']
    hypothesis = _materialize_cards({'cards': [value]}, target_id=evidence.target_id, tick_id=1)[0]
    candidate = campaign_contract.build_candidates([hypothesis], evidence)[0]
    (parent_path, _) = runtime.validate_parent(adapter, candidate)
    assert file_sha256(parent_path) == file_sha256(measured_input)
    assert candidate.intent_contract['frozen_metric_reference']['sha256'] == file_sha256(reference)
    forged = copy.deepcopy(candidate.intent_contract)
    forged['frozen_parent'] = {'path': str(prediction), 'sha256': file_sha256(prediction)}
    with pytest.raises(ValueError, match='differs from measured design input'):
        runtime.validate_parent(adapter, replace(candidate, intent_contract=forged))
    runtime_bucket = evidence.task_context['capabilities'][candidate.method_family]['runtime_bucket_id']
    monkeypatch.setattr('trex.execution.result_processing._parse_output_directory', lambda **kw: [replace(original, result_id='child')])
    output = process_worker_output(WorkerOutputRequest(candidate, tmp_path, adapter.target, 'probe', runtime_bucket_id=runtime_bucket), parser_registry=OutputParserRegistry())
    child = output.result_records[0]
    assert child.artifacts['metric_reference_sha256'] == file_sha256(reference)
    assert file_sha256(Path(child.artifacts['metric_reference_pdb'])) == file_sha256(reference)
    unavailable = runtime.parent_geometry(adapter, {'method_family': 'structure_refilter', 'artifacts': {}})
    assert unavailable['frozen_parent'] is None

def test_question_receipts_do_not_mutate_fresh_cards(campaign, monkeypatch):
    (adapter, evidence) = campaign
    (hypothesis, _) = built(evidence)
    before = to_jsonable(hypothesis)
    monkeypatch.setattr(runtime, 'question_receipts', lambda *args, **kwargs: [{'request_id': 'q1', 'status': 'complete'}])
    assert runtime.derived_request_completion(adapter, hypothesis)['observation_request_status'] == 'observed'
    assert to_jsonable(hypothesis) == before
    assert not any((hasattr(hypothesis, key) for key in ('question_status', 'support_points', 'status')))

def test_atomic_wave_replay_and_restart_outbox(campaign):
    (adapter, evidence) = campaign
    _, candidate = built(evidence)
    first, second = (replace(candidate, candidate_id=cid) for cid in ('Z', 'A'))
    proposals = [action(evidence, c) for c in [first, second]]
    launches = [launch(c) for c in [first, second]]
    kwargs = {'decision_id': 'wave', 'selected_launches': launches}
    assert len(apply_actions(adapter, evidence.task_context, proposals, [first, second], **kwargs)) == 2
    saved = adapter.ledger.read()
    apply_actions(adapter, evidence.task_context, proposals, [first, second], **kwargs)
    assert adapter.ledger.read() == saved
    pending = ['evaluation']
    runtime.queue_approved_generation(adapter, pending)
    adapter.archive = Archive(adapter.archive.root)
    runtime.queue_approved_generation(adapter, pending)
    assert pending == ['evaluation', 'Z', 'A']
    assert [row.candidate_id for row in adapter.archive.iter_records(LaunchDecision)] == ['Z', 'A']
    pending[:] = ['A', 'evaluation']
    runtime.queue_approved_generation(adapter, pending)
    assert pending == ['Z', 'evaluation', 'A']
    # A live dispatcher may already have moved a transiently deferred job behind its peers.
    pending[:] = ['A', 'evaluation', 'Z']
    runtime.queue_approved_generation(adapter, pending)
    assert pending == ['A', 'evaluation', 'Z']
    runtime.restore_approved_order(pending, saved)
    assert pending == ['Z', 'evaluation', 'A']

def test_resource_failure_does_not_partially_approve(campaign):
    (adapter, evidence) = campaign
    (_, candidate) = built(evidence)
    before = adapter.ledger.read()
    with pytest.raises(ValueError, match='ceiling'):
        apply_actions(adapter, evidence.task_context, [action(evidence, candidate, budget=100)], [candidate], decision_id='overbudget', selected_launches=[launch(candidate)])
    assert adapter.ledger.read() == before

def test_context_exposes_additional_retry_reservation_and_atomic_limit(campaign):
    (adapter, evidence) = campaign
    focus = evidence.task_context['decision_focus']
    options = focus['affordable_options']
    assert options['canonical_evaluation_max_attempts_per_sequence'] == 2
    assert options['canonical_evaluation_reservation_per_unique_sequence_gpu_h'] == pytest.approx(2 / 60)
    assert options['canonical_evaluation_initial_batch_reservation_gpu_h'] == pytest.approx(16 * 2 / 60)
    assert options['resource_increment_gpu_h_scope'].startswith('native_generation_only')
    (_, candidate) = built(evidence)
    before = adapter.ledger.read()
    available = focus['resources']['remaining_unreserved_GPU_h']
    native_only = available - 2 * options['canonical_evaluation_per_attempt_cap_gpu_h']
    with pytest.raises(ValueError, match='ceiling'):
        apply_actions(adapter, evidence.task_context, [action(evidence, candidate, budget=native_only)], [candidate], decision_id='missing-retry-budget', selected_launches=[launch(candidate)])
    assert adapter.ledger.read() == before
    sufficient = available - 2 * options['canonical_evaluation_reservation_per_unique_sequence_gpu_h']
    apply_actions(adapter, evidence.task_context, [action(evidence, candidate, budget=sufficient)], [candidate], decision_id='complete-reservation', selected_launches=[launch(candidate)])
    assert adapter.ledger.summary()['reserved_gpu_h'] == pytest.approx(available)

@pytest.mark.parametrize(('balance', 'limit'), [(0.592, 5), (0.8, 7), (0.09, 0), (1.0, None)])
def test_initial_evaluation_guidance_leaves_room_for_generation(balance, limit):
    from trex.execution.campaign_runtime import generation_budget_guidance
    guidance = generation_budget_guidance(balance, 0.1, 8)
    if limit is None:
        assert 'at most' not in guidance
    else:
        assert f'at most {limit} outputs' in guidance and 'Fixed-tranche' in guidance


def test_pair_generation_budget_is_shared_in_both_role_views(campaign, monkeypatch):
    from trex.decision_context import core_view

    adapter, evidence = campaign
    monkeypatch.setattr(runtime, 'modern_reasoning', lambda: True)
    context = copy.deepcopy(evidence.task_context)
    ledger = context['evaluation_state']
    ledger.update(total_gpu_h=0.8, spent_gpu_h=0., reserved_gpu_h=0., ph_limits=None)
    ledger.pop('evaluation_reservation', None)
    adapter.config.update(evaluation_tranche_size=1, canonical_evaluation_attempt_cap_s=180)

    def guidance():
        context['decision_focus'] = runtime.decision_focus(adapter, evidence, context, scan=False)
        return context['decision_focus']['affordable_options']['resource_increment_gpu_h_scope']

    for slots, standby in ((2, 0), (1, 1)):
        context.update(dispatch_slots=slots, standby_requested=standby)
        assert 'about 0.6 GPU-h' in guidance()
        for supervisor in (False, True):
            options = core_view(context, supervisor=supervisor)['decision_focus']['affordable_options']
            assert 'about 0.6 GPU-h' in options['resource_increment_gpu_h_scope']
    ledger['evaluation_reservation'] = dict(attempt_reserve_gpu_h=.025, min_attempts=1,
                                             measured_attempts=1, quantile=.9)
    assert 'about 0.7 GPU-h' in guidance()
    ledger['total_gpu_h'] = .08
    assert 'about 0 GPU-h' in guidance()
    for changes in (dict(dispatch_slots=1, standby_requested=0),
                    dict(dispatch_slots=2, review_scope='existing_work_control_only')):
        context.update(changes)
        assert 'across both' not in guidance()
    context.update(dispatch_slots=2, review_scope='drained_tranche_planning')
    ledger['ph_limits'] = {'scope': 'pilot'}
    assert 'across both' not in guidance()


def test_lease_clock_type_is_explicit_and_date_strings_are_not_coerced(campaign):
    from trex.execution.control_actions import ACTION_SCHEMA, validate_shape
    (_, evidence) = campaign
    (_, candidate) = built(evidence)
    proposal = action(evidence, candidate)
    assert 'absolute Unix timestamp' in ACTION_SCHEMA['resource_increment_fields']['lease_expires_at']
    assert 'relative seconds' in ACTION_SCHEMA['resource_increment_fields']['next_review_after_s']
    proposal['resource_increment']['lease_expires_at'] = '2026-10-05T14:00:00Z'
    with pytest.raises(ValueError, match='resource_increment\\.lease_expires_at'):
        validate_shape(proposal)
    proposal['resource_increment']['lease_expires_at'] = evidence.task_context['current_time_unix'] + 3600
    validate_shape(proposal)

def test_foreign_ref_or_stale_snapshot_cannot_control(campaign):
    (adapter, evidence) = campaign
    (_, candidate) = built(evidence)
    proposal = action(evidence, candidate)
    proposal['reason_refs'][0]['row_sha256'] = digest('wrong row')
    with pytest.raises(ValueError, match='mismatch'):
        apply_actions(adapter, evidence.task_context, [proposal], [candidate], decision_id='bad', selected_launches=[launch(candidate)])
    context = runtime.project(adapter, replace(evidence, task_context={}))
    evidence = replace(evidence, task_context=context)
    adapter.ledger.qualify_evaluator(receipt_sha256=digest('outage'), healthy=False)
    from trex.execution.control_actions import ActionRejected
    with pytest.raises(ActionRejected) as rejected:
        apply_actions(adapter, context, [action(evidence, candidate)], [candidate], decision_id='stale', selected_launches=[launch(candidate)])
    assert rejected.value.code == 'barrier_blocked' and rejected.value.details['evaluator_health'] == 'outage'

def test_stop_extend_conflict_and_later_extend_rejected(campaign):
    (adapter, evidence) = campaign
    (_, candidate) = built(evidence)
    apply_actions(adapter, evidence.task_context, [action(evidence, candidate)], [candidate], decision_id='start', selected_launches=[launch(candidate)])
    context = runtime.project(adapter, replace(evidence, task_context={}))
    current = replace(evidence, task_context=context)
    stop = action(current, candidate, verb='stop', kind='batch')
    extend = action(current, candidate, verb='extend', kind='batch')
    with pytest.raises(ValueError, match='Conflicting'):
        apply_actions(adapter, context, [stop, extend], [], decision_id='conflict')
    apply_actions(adapter, context, [stop], [], decision_id='stop')
    with pytest.raises(ValueError, match='changed since'):
        apply_actions(adapter, context, [extend], [], decision_id='stale_extend')
    assert adapter.ledger.read()['batches'][candidate.candidate_id]['stop_requested']

def test_provider_budget_unknown_attempt_still_consumes_authority(tmp_path):
    budget = ProviderBudget(tmp_path)
    budget.initialize({'max_attempts': 1, 'max_output_tokens_per_call': 100, 'max_prompt_bytes': 1000})
    token = budget.reserve(prompt='test', max_output_tokens=50)
    with pytest.raises(ValueError, match='ceiling'):
        budget.reserve(prompt='retry', max_output_tokens=50)
    budget.finish(token, usage=None, failure='timeout; bill unknown')
    row = json.loads(budget.path.read_text())['attempts'][token]
    assert row['usage'] is None and row['status'] == 'incomplete'

@pytest.mark.parametrize('stop', [False, True])
def test_real_process_watch_survives_blocking_planner(campaign, tmp_path, stop):
    import subprocess
    import sys
    from types import SimpleNamespace
    from trex.execution.resource_watch import start, completed_observation
    (adapter, evidence) = campaign
    (_, candidate) = built(evidence)
    apply_actions(adapter, evidence.task_context, [action(evidence, candidate)], [candidate], decision_id='watch', selected_launches=[launch(candidate)])
    proc = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(20)' if stop else 'pass'], start_new_session=True)
    slot = SimpleNamespace(proc=proc, cand=candidate, out_dir=tmp_path, tick_id='watch', slot_id=0, launched_at=time.time())
    start(adapter, slot)
    try:
        if stop:
            context = runtime.project(adapter, replace(evidence, task_context={}), control_only=True)
            evidence = replace(evidence, task_context=context)
            apply_actions(adapter, context, [action(evidence, candidate, verb='stop', kind='batch')], [], decision_id='stop_watch')
        proc._trex_resource_watch.join(timeout=5)
        completion = completed_observation(adapter, slot)
        assert completion is not None and completion['ended_at'] - slot.launched_at < 5
        assert completion['termination_reason'] == ('scientific_stop' if stop else None)
        time.sleep(0.05)
        assert completed_observation(adapter, slot) == completion
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()

@pytest.mark.parametrize('reject_first', [False, True])
def test_full_tick_observation_to_atomic_launch_without_su(campaign, monkeypatch, reject_first):
    from trex import live_tick
    from trex.schemas import PlannerOutput
    (adapter, _) = campaign
    calls = []

    def planner(evidence, **kwargs):
        (hypothesis, _) = built(evidence)
        return PlannerOutput(True, False,  None, [hypothesis], 'fixture observation', '{}', {'resolved_model_status': 'verified'})

    def supervisor(evidence, hypotheses, candidates, **kwargs):
        assert not hasattr(hypotheses[0], 'predicted_metric_changes') and candidates
        calls.append(evidence)
        candidate = candidates[0]
        decision = CandidateDecision(candidate_id=candidate.candidate_id, mode='explore', evidence_refs=['evidence'], global_rank=1, reasoning_trace='reduce uncertainty')
        return SupervisorOutput(True, False,  None, {'explore': 1.0, 'exploit': 0.0, 'rescue': 0.0}, [decision], 'fixture', '{}', {'resolved_model_status': 'verified'}, [action(evidence, candidate, budget=100 if reject_first and len(calls) == 1 else 0.1)])
    monkeypatch.setattr(live_tick, 'call_planner', planner)
    monkeypatch.setattr(live_tick, 'call_supervisor', supervisor)
    before = adapter.ledger.read()
    summary = live_tick.run_live_tick(adapter.archive, adapter.target, tick_id='tick001', tick_id_int=1, elapsed_wall_h=0.01, remaining_wall_h=1, available_slots_override=1)
    if reject_first:
        from trex.execution.control_actions import load_rejections
        from trex.schemas import SupervisorDecision
        assert len(calls) == 2
        receipts = load_rejections(adapter)
        assert [r['code'] for r in receipts] == ['resource_ceiling']
        assert receipts[0]['transaction_committed'] is False and receipts[0]['dispatch_authorized'] is False
        assert 'ceiling' in receipts[0]['reason'] and receipts[0]['attempt'] == 0
        (first, second) = (calls[0].task_context, calls[1].task_context)
        assert first['previous_rejections'] == [] and second['snapshot_id'] != first['snapshot_id']
        shown = second['previous_rejections'][0]
        assert shown['code'] == 'resource_ceiling' and shown['role'] == 'supervisor'
        assert runtime.load_snapshot(adapter, second['snapshot_id']).resolve(runtime.RecordRef(**shown['detail_ref']))['rejection_id'] == receipts[0]['rejection_id']
        from trex.decision_context import prompt_view
        assert shown['detail_ref'] in prompt_view(second)['detail_refs']
        recorded = [d.transaction_rejection for d in adapter.archive.iter_records(SupervisorDecision)]
        assert recorded[0]['rejection_ids'] == [receipts[0]['rejection_id']] and recorded[-1] == {}
        assert len(list(adapter.archive.iter_records(LaunchDecision))) == 1
    batches = adapter.ledger.read()['batches']
    approved = [b for b in batches.values() if b.get('approved_candidate')]
    assert len(approved) == 1
    assert 'intent' not in approved[0]['approved_candidate']['intent_contract']
    sources = hypothesis_revision_index(adapter.archive.iter_records(HypothesisCard))
    assert candidate_intent_contracts(approved[0]['approved_candidate'], sources, archive_id=adapter.origin)[0]['intent'] == 'evidence_acquisition'
    assert approved[0]['charged_gpu_h'] == 0
    pending = []
    runtime.queue_approved_generation(adapter, pending)
    assert pending == [approved[0]['candidate_id']]

def test_budget_rejected_control_preserves_existing_work_and_records_reason(campaign, monkeypatch):
    from trex import live_tick
    from trex.schemas import SupervisorDecision
    (adapter, evidence) = campaign
    (_, candidate) = built(evidence)
    apply_actions(adapter, evidence.task_context, [action(evidence, candidate)], [candidate], decision_id='original-approved', selected_launches=[launch(candidate)])
    before = adapter.ledger.read()

    def supervisor(evidence, hypotheses, candidates, **kwargs):
        proposal = action(evidence, None, verb='extend', kind='batch', local=candidate.candidate_id, budget=100)
        proposal['resource_increment']['lease_expires_at'] = before['batches'][candidate.candidate_id]['lease_expires_at'] + 600
        return SupervisorOutput(True, False,  None, {}, [], 'extend', '{}', {'resolved_model_status': 'verified'}, [proposal])
    monkeypatch.setattr(live_tick, 'call_supervisor', supervisor)
    result = live_tick.run_live_tick(adapter.archive, adapter.target, tick_id='reject-extend', tick_id_int=2, elapsed_wall_h=0.01, remaining_wall_h=1, available_slots_override=0, control_review_only=True)
    assert result['valid'] is False and result['applied_action_count'] == 0
    assert adapter.ledger.read() == before
    assert list(adapter.archive.iter_records(SupervisorDecision))[-1].transaction_rejection == result['transaction_rejection']

def test_existing_invalid_ledger_is_not_a_recoverable_proposal(campaign):
    from trex.identity import atomic_json
    from trex.execution.tranches import ReservationRejected
    (adapter, _) = campaign
    state = adapter.ledger.read()
    state['spent_gpu_h'] = state['total_gpu_h'] + 1
    atomic_json(adapter.ledger.path, state)
    with pytest.raises(ValueError) as error:
        adapter.ledger.read()
    assert not isinstance(error.value, ReservationRejected)

@pytest.mark.parametrize('abstain', [True, False])
def test_direct_control_call_records_actual_invocation_without_candidates(campaign, monkeypatch, abstain):
    from trex import live_tick
    from trex.schemas import LLMCallRecord
    (adapter, evidence) = campaign
    # A stop of a queued launch is the control-only action without a candidate, so the fixture
    # first approves one launch.
    (_, started) = built(evidence)
    apply_actions(adapter, evidence.task_context, [action(evidence, started)], [started], decision_id='start', selected_launches=[launch(started)])

    def supervisor(evidence, hypotheses, candidates, **kwargs):
        assert candidates == []
        actions = [] if abstain else [action(evidence, None, verb='stop', kind='batch', local=started.candidate_id)]
        return SupervisorOutput(True, abstain,  None, {}, [], 'control', '{}', {'resolved_model_status': 'verified', 'attempt_count': 1, 'input_tokens': 111, 'output_tokens': 22}, actions)
    monkeypatch.setattr(live_tick, 'call_supervisor', supervisor)
    monkeypatch.setattr(live_tick, 'call_planner', lambda *a, **k: pytest.fail('Control-only tick called Planner'))
    result = live_tick.run_live_tick(adapter.archive, adapter.target, tick_id='direct_control', tick_id_int=2, elapsed_wall_h=0.01, remaining_wall_h=1, available_slots_override=0, control_review_only=True)
    call = list(adapter.archive.iter_records(LLMCallRecord))[-1]
    assert call.provider_usage['invoked'] is True
    assert call.provider_usage['invocation_path'] == 'existing_work_control'
    assert call.fallback_triggered is False
    assert call.provider_usage['attempt_count'] == 1 and call.tokens_in == 111
    assert result['applied_action_count'] == (0 if abstain else 1)
