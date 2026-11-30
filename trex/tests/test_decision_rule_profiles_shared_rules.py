"""Decision rules of the ``a5x_decision_rules`` profile, checked on CPU fixtures.

The rules apply to the structural campaign only (``decision_rule_profiles.a5x_decision_rules``); the
shared target-frame fixtures are reused with that switch patched on, and every rule is also
checked to keep its target-frame behaviour with the switch off.
"""

from trex.tests.fixtures.tranche_controller import bridge
import pytest
from trex import decision_rule_profiles
from trex.execution.control_actions import ActionRejected, apply_actions
from trex.tests.fixtures.campaign_control import action, built, campaign, launch
from trex.tests.fixtures.observations_request_lifecycle import item, obs, ref_of, request

from trex.tests.fixtures.decision_rule_profiles_shared_rules import structural_rules, _extend  # noqa: F401


def test_launch_and_tail_evaluation_commit_together(obs, structural_rules):
    """A launch and a canonical tail evaluation in one decision commit together."""
    (adapter, evidence) = obs
    (_, candidate) = built(evidence)
    wave = action(evidence, candidate)
    tail = request(evidence, [item(ref_of(evidence), pid='canonical_af2_target_aligned', kind='af2_refold')], 'tail1')
    result = apply_actions(adapter, evidence.task_context, [wave, tail], [candidate], decision_id='r1', selected_launches=[launch(candidate)])
    assert list(result) == [candidate.candidate_id]
    assert result.responses['tail1']['observation_requests'][0]['role'] == 'canonical_primary_L'

def test_target_frame_keeps_wave_with_tail_rule(obs):
    (adapter, evidence) = obs
    (_, candidate) = built(evidence)
    tail = request(evidence, [item(ref_of(evidence), pid='canonical_af2_target_aligned', kind='af2_refold')], 'tail1')
    with pytest.raises(ActionRejected) as error:
        apply_actions(adapter, evidence.task_context, [action(evidence, candidate), tail], [candidate], decision_id='r1e', selected_launches=[launch(candidate)])
    assert error.value.code == 'wave_with_tail_extension'

def _started(campaign):
    from dataclasses import replace
    from trex.execution import campaign_runtime as runtime
    (adapter, evidence) = campaign
    (_, candidate) = built(evidence)
    apply_actions(adapter, evidence.task_context, [action(evidence, candidate)], [candidate], decision_id='start', selected_launches=[launch(candidate)])
    current = replace(evidence, task_context=runtime.project(adapter, replace(evidence, task_context={})))
    return (adapter, current, candidate)

def test_extend_same_expiry_adds_gpu_h_and_shortening_is_refused(campaign, structural_rules):
    """An extend with an unchanged expiry adds GPU-hours; an extend that shortens the lease is refused."""
    (adapter, evidence, candidate) = _started(campaign)
    bid = candidate.candidate_id
    lease = adapter.ledger.read()['batches'][bid]
    result = apply_actions(adapter, evidence.task_context, [_extend(evidence, candidate, lease['lease_expires_at'], 'same')], [], decision_id='same')
    after = adapter.ledger.read()['batches'][bid]
    assert after['cap_gpu_h'] == pytest.approx(lease['cap_gpu_h'] + 0.05)
    assert after['lease_expires_at'] == lease['lease_expires_at'] and result.responses['same']['lease_revision'] == 2
    from dataclasses import replace
    from trex.execution import campaign_runtime as runtime
    evidence = replace(evidence, task_context=runtime.project(adapter, replace(evidence, task_context={})))
    with pytest.raises(ActionRejected) as error:
        apply_actions(adapter, evidence.task_context, [_extend(evidence, candidate, lease['lease_expires_at'] - 30, 'earlier')], [], decision_id='earlier')
    assert error.value.code == 'lease_invalid' and 'shorten' in error.value.reason
    from trex.execution.control_actions import action_schema
    assert "not earlier than the batch's current lease" in action_schema()['extend']

def test_target_frame_still_requires_a_later_expiry(campaign):
    (adapter, evidence, candidate) = _started(campaign)
    lease = adapter.ledger.read()['batches'][candidate.candidate_id]
    with pytest.raises(ActionRejected) as error:
        apply_actions(adapter, evidence.task_context, [_extend(evidence, candidate, lease['lease_expires_at'], 'same')], [], decision_id='same')
    assert error.value.code == 'lease_invalid'
    from trex.execution.control_actions import ACTION_SCHEMA, action_schema
    assert action_schema()['extend'] == ACTION_SCHEMA['extend']

def _control(adapter, evidence):
    from dataclasses import replace
    from trex.execution import campaign_runtime as runtime
    return replace(evidence, task_context=runtime.project(adapter, replace(evidence, task_context={}), control_only=True))

def test_control_review_admits_observations_but_not_launch_or_switch(obs, structural_rules):
    """A control review admits evaluate_more but refuses a candidate launch as ``control_scope``."""
    (adapter, evidence) = obs
    evidence = _control(adapter, evidence)
    schema = evidence.task_context['action_schema']
    assert 'evaluate_more' in schema['action_enum'] and 'switch' not in schema['action_enum']
    assert 'observation_request_item' in schema
    result = apply_actions(adapter, evidence.task_context, [request(evidence, [item(ref_of(evidence))], 'o1')], [], decision_id='control:r2')
    assert result.responses['o1']['created'] == 1
    (_, candidate) = built(evidence)
    # ``switch`` is an unknown verb; a candidate continue stays refused.
    for proposal in (action(evidence, candidate),):
        with pytest.raises(ActionRejected) as error:
            apply_actions(adapter, evidence.task_context, [proposal], [], decision_id='control:' + proposal['request_id'])
        assert error.value.code == 'control_scope'

def test_target_frame_control_review_still_refuses_evaluation_admission(obs):
    (adapter, evidence) = obs
    evidence = _control(adapter, evidence)
    assert 'evaluate_more' not in evidence.task_context['action_schema']['action_enum']
    with pytest.raises(ActionRejected) as error:
        apply_actions(adapter, evidence.task_context, [request(evidence, [item(ref_of(evidence))], 'o1')], [], decision_id='control:r2e')
    assert error.value.code == 'control_scope'

def test_two_observation_requests_on_one_subject(obs, structural_rules):
    """Mouse and R observation requests on the same batch are not rejected as ``conflicting_subject``."""
    (adapter, evidence) = obs
    ref = ref_of(evidence)
    first = request(evidence, [item(ref, rid='R_best_1')], 'obs_a')
    again = request(evidence, [item(ref, rid='R_again')], 'obs_b')
    result = apply_actions(adapter, evidence.task_context, [first, again], [], decision_id='l5')
    assert result.responses['obs_a']['created'] == 1 and result.responses['obs_b']['reused'] == 1
    state = adapter.ledger.read()
    assert len(state['advisory_observations']) == 1

def test_control_verbs_keep_one_action_per_subject(campaign, structural_rules):
    (adapter, evidence, candidate) = _started(campaign)
    stop = action(evidence, candidate, verb='stop', kind='batch')
    extend = action(evidence, candidate, verb='extend', kind='batch')
    result = apply_actions(adapter, evidence.task_context, [stop, extend], [], decision_id='conflict')
    assert set(result.responses) == {stop['request_id']}
    assert [r.code for r in result.rejected] == ['conflicting_subject']
    assert result.rejected[0].details['request_id'] == extend['request_id']
    assert adapter.ledger.read()['batches'][candidate.candidate_id]['stop_requested']

def test_target_frame_keeps_conflicting_subject_for_observations(obs):
    (adapter, evidence) = obs
    ref = ref_of(evidence)
    with pytest.raises(ActionRejected) as error:
        apply_actions(adapter, evidence.task_context, [request(evidence, [item(ref, rid='a')], 'obs_a'), request(evidence, [item(ref, rid='b')], 'obs_b')], [], decision_id='l5e')
    assert error.value.code == 'conflicting_subject'

def test_one_bad_extend_does_not_discard_the_other(campaign, structural_rules):
    """One refused extend does not discard the other extend of the same decision."""
    from dataclasses import replace
    from trex.execution import campaign_runtime as runtime
    (adapter, evidence) = campaign
    (_, first) = built(evidence)
    second = replace(first, candidate_id=first.candidate_id + 'second')
    apply_actions(adapter, evidence.task_context, [action(evidence, c) for c in (first, second)], [first, second], decision_id='start', selected_launches=[launch(first), launch(second)])
    evidence = replace(evidence, task_context=runtime.project(adapter, replace(evidence, task_context={})))
    state = adapter.ledger.read()['batches']
    short = _extend(evidence, first, state[first.candidate_id]['lease_expires_at'] - 60, 'short')
    good = _extend(evidence, second, state[second.candidate_id]['lease_expires_at'] + 300, 'good')
    result = apply_actions(adapter, evidence.task_context, [short, good], [], decision_id='control:l1')
    assert set(result.responses) == {'good'} and [r.code for r in result.rejected] == ['lease_invalid']
    after = adapter.ledger.read()['batches']
    assert after[second.candidate_id]['lease_revision'] == 2 and after[first.candidate_id]['lease_revision'] == 1
    replay = apply_actions(adapter, evidence.task_context, [short, good], [], decision_id='control:l1')
    assert replay.replayed and set(replay.responses) == {'good'}

def test_ceiling_breaking_launch_is_refused_alone_and_the_rest_commits(obs, structural_rules):
    """A ceiling-breaking launch is refused alone; the launch and the observation beside it commit."""
    from dataclasses import replace
    (adapter, evidence) = obs
    (_, first) = built(evidence)
    second = replace(first, candidate_id=first.candidate_id + 'second')
    wave = [action(evidence, first), action(evidence, second, budget=100)]
    observation = request(evidence, [item(ref_of(evidence))], 'obs')
    result = apply_actions(adapter, evidence.task_context, [*wave, observation], [first, second], decision_id='l1wave', selected_launches=[launch(first), launch(second)])
    assert list(result) == [first.candidate_id] and result.responses['obs']['created'] == 1
    assert [r.code for r in result.rejected] == ['resource_ceiling']
    state = adapter.ledger.read()
    assert first.candidate_id in state['batches'] and second.candidate_id not in state['batches']
    assert len(state['advisory_observations']) == 1

def test_extra_continue_is_ranked_not_dispatched_and_unranked_is_rejected_alone(obs, structural_rules):
    """A continue beyond ``dispatch_slots`` is ranked, not dispatched; an unranked one is rejected alone."""
    from dataclasses import replace
    (adapter, evidence) = obs
    (_, first) = built(evidence)
    extra = replace(first, candidate_id=first.candidate_id + 'extra')
    stray = action(evidence, first)
    (stray['request_id'], stray['subject_ref']) = ('stray', {**stray['subject_ref'], 'local_id': 'never_ranked'})
    proposals = [action(evidence, first), action(evidence, extra), stray]
    result = apply_actions(adapter, evidence.task_context, proposals, [first], decision_id='l1slots', selected_launches=[launch(first)], ranked_candidate_ids=[first.candidate_id, extra.candidate_id])
    assert list(result) == [first.candidate_id]
    assert result.responses[f'continue:{extra.candidate_id}']['status'] == 'ranked_not_dispatched'
    assert [r.code for r in result.rejected] == ['unselected_candidate']
    assert extra.candidate_id not in adapter.ledger.read()['batches']

def test_nothing_committed_still_raises_the_whole_decision(campaign, structural_rules):
    (adapter, evidence, candidate) = _started(campaign)
    lease = adapter.ledger.read()['batches'][candidate.candidate_id]['lease_expires_at']
    with pytest.raises(ActionRejected) as error:
        apply_actions(adapter, evidence.task_context, [_extend(evidence, candidate, lease - 60, 'short')], [], decision_id='none')
    assert error.value.code == 'lease_invalid'

def test_supervisor_keeps_output_with_one_malformed_action(monkeypatch, structural_rules):
    from trex import supervisor
    obj = {'abstain': False, 'confidence': 0.5, 'mode_mixture': {'exploit': 1, 'rescue': 0, 'explore': 0}, 'candidate_decisions': [], 'actions': [{'action': 'extend'}], 'rationale': ''}
    (ok, why) = supervisor._validate_schema(dict(obj), set())
    assert not ok and why.startswith('invalid_scientific_action:')
    assert supervisor._validate_schema(dict(obj), set(), defer_action_shapes=True) == (True, '')

def test_partial_result_records_receipts_without_reinvocation(campaign, structural_rules):
    from trex.execution import control_actions as ca
    from trex.live_tick import _role_rejections
    from trex.schemas import SupervisorOutput
    (adapter, evidence, candidate) = _started(campaign)
    lease = adapter.ledger.read()['batches'][candidate.candidate_id]['lease_expires_at']
    stop = action(evidence, candidate, verb='stop', kind='batch')
    short = _extend(evidence, candidate, lease - 60, 'short')
    sup = SupervisorOutput(True, False,  None, {}, [], '', '', {'resolved_model_status': 'verified'}, [stop, short])
    result = _role_rejections(adapter, evidence, sup, decision_id='control:partial', attempt=0, apply=lambda : apply_actions(adapter, evidence.task_context, [stop, short], [], decision_id='control:partial'))
    assert isinstance(result, ca.ActionResult) and set(result.responses) == {stop['request_id']}
    rows = ca.load_rejections(adapter)
    assert [(r['code'], r['details']['request_id']) for r in rows] == [('conflicting_subject', 'short')]
    summary = ca.partial_summary(result)
    assert summary['transaction_committed'] == 'partial' and summary['committed_request_ids'] == [stop['request_id']]





def _plan(monkeypatch, evidence, cards):
    from unittest.mock import MagicMock
    from trex import planner
    from trex.tests.fixtures.lookup_dialogue import reply
    client = MagicMock()
    client.chat.return_value = reply({'abstain': False, 'confidence': 0.7, 'cards': cards, 'rationale': 'fixture'})
    monkeypatch.setattr(planner, 'create_client', lambda *a, **kw: client)
    return planner.call_planner(evidence, [], [], tick_id_int=1)

def test_note_string_ref_is_dropped_and_ref_less_card_rejected_alone(campaign, monkeypatch, structural_rules):
    """A note-like string in evidence_refs is dropped and a card left without refs is rejected alone."""
    from trex.tests.fixtures.campaign_control import card
    (_, evidence) = campaign
    (keep, lone, typed) = (card(evidence), card(evidence), card(evidence))
    keep['evidence_refs'] = ['evidence', 'evidence.supply_signals_placeholder_not_used']
    lone['evidence_refs'] = ['evidence.supply_signals_note:task_context.supply_signals.near_miss']
    bad_ref = dict(evidence.task_context['input_rows'][0]['ref'], row_sha256='0' * 64)
    typed['evidence_refs'] = ['evidence', bad_ref]
    out = _plan(monkeypatch, evidence, [keep, lone, typed])
    assert out.valid and len(out.cards) == 1 and (out.cards[0].evidence_refs == ['evidence'])
    assert out.usage['evidence_reference_drops'] == [{'card_index': 0, 'dropped': ['evidence.supply_signals_placeholder_not_used'], 'kept': 1, 'reasons': [{'ref': 'evidence.supply_signals_placeholder_not_used', 'code': 'unresolved_input_path'}]}]
    rejected = {r['index']: r['reason'] for r in out.usage['card_rejections']}
    assert set(rejected) == {1, 2}
    assert 'no_resolvable_evidence_refs' in rejected[1] and 'unresolved_typed_evidence_refs' in rejected[2]

def test_target_frame_keeps_whole_output_rejection(campaign, monkeypatch):
    from trex.tests.fixtures.campaign_control import card
    (_, evidence) = campaign
    proposed = card(evidence)
    proposed['evidence_refs'] = ['evidence', 'evidence.supply_signals_placeholder_not_used']
    out = _plan(monkeypatch, evidence, [proposed])
    assert not out.valid and out.fail_reason.startswith('schema_fail:unresolved_input_evidence_refs')

def test_missing_choices_are_rejected_without_truncation_or_defaults(campaign, monkeypatch, structural_rules):
    """Cards without a description or requested observations are rejected, never truncated or defaulted."""
    from trex.tests.fixtures.campaign_control import card
    (_, evidence) = campaign
    cards = [card(evidence) for _ in range(5)]
    cards[0].pop('description')
    for key in ('mode_affinity', 'predicted_metric_changes', 'preserve_constraints'):
        cards[1].pop(key, None)
    cards[2].pop('requested_observations')
    out = _plan(monkeypatch, evidence, cards)
    assert not out.valid and 'too_many_cards' in out.fail_reason
    out = _plan(monkeypatch, evidence, cards[:3])
    assert out.valid and len(out.cards) == 1, out.fail_reason
    assert 'card_normalizations' not in out.usage
    assert {r['index'] for r in out.usage['card_rejections']} == {0, 2}
    assert not hasattr(out.cards[0], 'mode_affinity')

def test_target_frame_keeps_format_rejections(campaign, monkeypatch):
    from trex.tests.fixtures.campaign_control import card
    (_, evidence) = campaign
    out = _plan(monkeypatch, evidence, [card(evidence) for _ in range(5)])
    assert not out.valid and 'too_many_cards' in out.fail_reason
    proposed = card(evidence)
    proposed.pop('description')
    out = _plan(monkeypatch, evidence, [proposed, card(evidence)])
    assert out.valid and len(out.cards) == 1 and ('Missing description' in out.usage['card_rejections'][0]['reason'])

@pytest.mark.parametrize('role', ['planner', 'supervisor'])
def test_parse_failure_is_re_asked_once(campaign, monkeypatch, structural_rules, role):
    """An unparseable Planner response is re-asked once within the tick."""
    from trex import live_tick
    from trex.execution.control_actions import load_rejections
    from trex.schemas import CandidateDecision, LaunchDecision, PlannerOutput, SupervisorOutput
    (adapter, _) = campaign
    calls = {'planner': 0, 'supervisor': 0}
    def unparseable(cls, n):
        fields = {'cards': []} if cls is PlannerOutput else {'mode_mixture': {}, 'candidate_decisions': []}
        return cls(valid=False, abstain=False, fail_reason='parse_fail', rationale='',
                   raw_text='{"cards": [', usage={'resolved_model_status': 'verified'}, **fields)

    def planner(evidence, **kwargs):
        calls['planner'] += 1
        if role == 'planner' and calls['planner'] == 1:
            return unparseable(PlannerOutput, 1)
        (hypothesis, _) = built(evidence)
        return PlannerOutput(True, False,  None, [hypothesis], 'fixture', '{}', {'resolved_model_status': 'verified'})

    def supervisor(evidence, hypotheses, candidates, **kwargs):
        calls['supervisor'] += 1
        if role == 'supervisor' and calls['supervisor'] == 1:
            return unparseable(SupervisorOutput, 1)
        candidate = candidates[0]
        decision = CandidateDecision(candidate_id=candidate.candidate_id, mode='explore', evidence_refs=['evidence'], global_rank=1, reasoning_trace='reduce uncertainty')
        return SupervisorOutput(True, False,  None, {'explore': 1.0, 'exploit': 0.0, 'rescue': 0.0}, [decision], 'fixture', '{}', {'resolved_model_status': 'verified'}, [action(evidence, candidate)])
    monkeypatch.setattr(live_tick, 'call_planner', planner)
    monkeypatch.setattr(live_tick, 'call_supervisor', supervisor)
    live_tick.run_live_tick(adapter.archive, adapter.target, tick_id='tick019', tick_id_int=19, elapsed_wall_h=0.01, remaining_wall_h=1, available_slots_override=1)
    assert calls[role] == 2
    assert [r['code'] for r in load_rejections(adapter)] == [f'{role}_output_unparseable']
    assert len(list(adapter.archive.iter_records(LaunchDecision))) == 1

def test_target_frame_does_not_re_ask_on_parse_failure(campaign, monkeypatch):
    from trex import live_tick
    from trex.schemas import PlannerOutput
    (adapter, _) = campaign
    calls = []

    def planner(evidence, **kwargs):
        calls.append(1)
        return PlannerOutput(False, False,  'parse_fail', [], '', '{', {'resolved_model_status': 'verified'})
    monkeypatch.setattr(live_tick, 'call_planner', planner)
    from trex.schemas import SupervisorOutput
    monkeypatch.setattr(live_tick, 'call_supervisor', lambda *a, **k: SupervisorOutput(True, True,  'abstain', {}, [], '', '{}', {'resolved_model_status': 'verified'}))
    live_tick.run_live_tick(adapter.archive, adapter.target, tick_id='tick019', tick_id_int=19, elapsed_wall_h=0.01, remaining_wall_h=1, available_slots_override=1)
    assert calls == [1]

def _ranking(mixture, decisions):
    trace = 'Fixture observation; fixture uncertainty. Run this fixture candidate.'
    decisions = [{**d, 'reasoning_trace': trace} for d in decisions]
    return {'abstain': False, 'confidence': 0.5, 'mode_mixture': mixture, 'candidate_decisions': decisions, 'actions': [], 'rationale': ''}

def test_campaign_does_not_choose_between_conflicting_modes(monkeypatch, structural_rules):
    from trex import supervisor
    from trex.tests.fixtures.supervisor_duplicate_priority import _dec
    decisions = [{**_dec('a', 'exploit', 1), 'global_rank': 1}, {**_dec('b', 'explore', 1), 'global_rank': 3}, {**_dec('a', 'explore', 1), 'global_rank': 2}, {**_dec('c', 'explore', 1), 'global_rank': 4}]
    obj = _ranking({'exploit': 0.5, 'explore': 0.2}, decisions)
    assert supervisor._validate_schema(obj, {'a', 'b', 'c'})[1].startswith('duplicate_candidate_across_modes')
    assert obj['mode_mixture'] == {'exploit': 0.5, 'explore': 0.2}
    assert len(obj['candidate_decisions']) == 4
    noncontiguous = _ranking({'exploit': 1, 'rescue': 0, 'explore': 0}, [{**_dec('a', 'exploit', 1), 'global_rank': 2}])
    assert supervisor._validate_schema(noncontiguous, {'a'})[1] == 'noncontiguous_global_rank'

def test_target_frame_uses_global_rank_without_mixture(monkeypatch):
    from trex import supervisor
    from trex.tests.fixtures.supervisor_duplicate_priority import _dec
    (ok, why) = supervisor._validate_schema(_ranking({'exploit': 0.5, 'rescue': 0, 'explore': 0.2}, [_dec('a', 'exploit')]), {'a'})
    assert ok and why == ''
    dup = [{**_dec('a', 'exploit', 1)}, {**_dec('a', 'explore', 1), 'global_rank': 2}]
    (ok, why) = supervisor._validate_schema(_ranking({'exploit': 1, 'rescue': 0, 'explore': 0}, dup), {'a'})
    assert not ok and why.startswith('duplicate_candidate_across_modes')

def test_due_review_folds_into_planning_only_when_this_loop_plans(monkeypatch):
    from types import SimpleNamespace
    from trex import controller
    (free, busy) = (SimpleNamespace(busy=False), SimpleNamespace(busy=True))
    ok = dict(pool=[busy, free], pending=[], barrier={'blocks_planning': False}, mode='adaptive_production', task_barrier_active=False)
    monkeypatch.setattr(decision_rule_profiles, 'a5x_decision_rules', lambda : False)
    assert not controller._fold_review_into_planning(**ok)
    monkeypatch.setattr(decision_rule_profiles, 'a5x_decision_rules', lambda : True)
    assert controller._fold_review_into_planning(**ok)
    for change in ({'pool': [busy, busy]}, {'pending': ['queued']}, {'barrier': {'blocks_planning': True}}, {'mode': 'fixed_qualification'}, {'task_barrier_active': True}):
        assert not controller._fold_review_into_planning(**{**ok, **change}), change

def test_lookahead_queue_wait_moves_the_lease_to_dispatch(campaign, structural_rules):
    """The approved duration starts at dispatch; queue wait is recorded."""
    (adapter, evidence, candidate) = _started(campaign)
    bid = candidate.candidate_id
    approved = adapter.ledger.read()['batches'][bid]
    assert 'approved_at' in approved and 'queue_wait_s' not in approved
    assert approved['lease_set_at'] <= approved['approved_at']
    adapter.ledger.dispatch_generation(bid, token='t1')
    dispatched = adapter.ledger.read()['batches'][bid]
    assert dispatched['queue_wait_s'] >= 0
    assert dispatched['lease_expires_at'] == pytest.approx(approved['lease_expires_at'] + dispatched['lease_queue_shift_s'])
    assert dispatched['lease_remaining_at_dispatch_s'] == pytest.approx(approved['lease_expires_at'] - approved['lease_set_at'])

def test_lookahead_lease_does_not_expire_while_queued(campaign, structural_rules):
    (adapter, evidence, candidate) = _started(campaign)
    bid = candidate.candidate_id
    lease = adapter.ledger.read()['batches'][bid]['lease_expires_at']
    assert adapter.ledger.release_undispatchable(now=lease + 1) == {}
    assert adapter.ledger.read()['batches'][bid]['dispatch_state'] == 'reserved'

def _extended_case():
    from types import SimpleNamespace
    from trex.tests.fixtures.supervisor_duplicate_priority import _dec
    cand = SimpleNamespace(candidate_id='a', estimated_cost_class='standard', hypothesis_ids=[])
    obj = _ranking({'exploit': 1, 'rescue': 0, 'explore': 0}, [{**_dec('a', 'exploit'), 'resource_class': 'extended'}])
    return (obj, {'a': cand})

def test_modern_resource_class_is_not_silently_rewritten(monkeypatch, structural_rules):
    from trex import supervisor
    (obj, by_id) = _extended_case()
    assert supervisor._validate_schema(obj, {'a'}, candidate_by_id=by_id, hypothesis_by_id={}) == (True, '')
    assert obj['candidate_decisions'][0]['resource_class'] == 'extended'

def test_raw_extra_resource_label_does_not_rewrite_current_decision(monkeypatch):
    from trex import supervisor
    (obj, by_id) = _extended_case()
    assert supervisor._validate_schema(obj, {'a'}, candidate_by_id=by_id, hypothesis_by_id={}) == (True, '')
    assert obj['candidate_decisions'][0]['resource_class'] == 'extended'



def test_repeat_observation_request_is_reported_as_merged(obs, structural_rules):
    """A repeated observation request is reported as merged into the existing one."""
    from trex.decision_memory import episodes
    (adapter, evidence) = obs
    ref = ref_of(evidence)
    apply_actions(adapter, evidence.task_context, [request(evidence, [item(ref, rid='first')], 'o1')], [], decision_id='d1')
    apply_actions(adapter, evidence.task_context, [request(evidence, [item(ref, rid='again')], 'o2')], [], decision_id='d2')
    state = adapter.ledger.read()
    (capsules, _) = episodes(adapter.origin, state, adapter.ledger.summary(), [], target_profile=adapter.target_profile, evaluator=adapter.evaluator)
    actions = {c['decision_id']: c['actions'][0] for c in capsules}
    assert 'observation_outcomes' not in actions['d1']
    (merged,) = actions['d2']['observation_outcomes']
    oid = next(iter(state['advisory_observations']))
    assert merged == {'request_id': 'again', 'outcome': 'merged_into_existing', 'observation_id': oid, 'status': state['advisory_observations'][oid]['status']}

def test_target_frame_episode_actions_unchanged(obs):
    from trex.decision_memory import episodes
    (adapter, evidence) = obs
    ref = ref_of(evidence)
    for (rid, dec) in (('o1', 'd1'), ('o2', 'd2')):
        apply_actions(adapter, evidence.task_context, [request(evidence, [item(ref, rid=rid)], rid)], [], decision_id=dec)
    (capsules, _) = episodes(adapter.origin, adapter.ledger.read(), adapter.ledger.summary(), [], target_profile=adapter.target_profile, evaluator=adapter.evaluator)
    assert all((set(a) == {'action', 'subject_ref', 'reason', 'reason_refs'} for c in capsules for a in c['actions']))
