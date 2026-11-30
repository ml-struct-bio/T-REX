"""One action reason; exact old requests and execution authority remain."""
from copy import deepcopy
from dataclasses import replace
import json
from unittest.mock import MagicMock
import pytest
from trex import supervisor
from trex.decision_context import BATCH_CONDITIONS, compact_episode, core_view, prompt_view
from trex.decision_memory import episodes, outcome_contexts
from trex.execution.control_actions import ACTION_SCHEMA, ActionRejected, action_schema, apply_actions, semantic_action, validate_shape
from trex.identity import RecordRef, digest
from trex.reporting.decisions import decision_view
from trex.schemas import SupervisorOutput, to_jsonable
from trex.tests.fixtures.candidate_decision_rank_schema import current
from trex.tests.fixtures.campaign_control import campaign, bridge, built, action, launch
from trex.tests.fixtures.output_contract_v2 import response
from trex.tests.fixtures.observations_request_lifecycle import obs, request, item, ref_of
PROFILES = ['structural_campaign', 'target_frame_campaign']
ORIGIN = '11111111-1111-4111-8111-111111111111'

def shape(verb='stop'):
    # The four action verbs and their subject kinds.
    kinds = {'continue': 'candidate', 'extend': 'batch', 'stop': 'batch', 'evaluate_more': 'batch'}
    obj = {'request_id': 'request', 'action': verb, 'snapshot_id': 'snapshot', 'subject_ref': {'archive_id': ORIGIN, 'kind': kinds[verb], 'local_id': 'subject'}, 'reason_refs': [RecordRef(ORIGIN, 'receipt', 'evidence', 'a' * 64).to_dict()], 'reason': 'Observed uncertainty motivates this action; inspect the next recorded outcome.'}
    if verb in {'continue', 'extend'}:
        obj['resource_increment'] = {'gpu_h': 0.1, 'lease_expires_at': 2000000000, 'next_review_after_s': 60}
    return obj

def merged(obj, text):
    row = deepcopy(obj)
    row.pop('expected_information', None)
    row['reason'] = text
    return row

@pytest.mark.parametrize('profile', PROFILES)
@pytest.mark.parametrize('verb', list(ACTION_SCHEMA['action_enum']))
def test_all_current_verbs_need_one_reason_and_keep_execution_fields(monkeypatch, profile, verb):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', profile)
    obj = shape(verb)
    before = deepcopy(obj)
    validate_shape(obj)
    assert len(action_schema()['required']) == 6 and 'expected_information' not in action_schema()['required']
    assert obj == before and 'expected_information' not in obj
    for compact in [False, True]:
        prompt = supervisor.supervisor_system_prompt(compact_output=compact, output_profile='explicit_explanation')
        assert 'For each action, write one nonempty reason string' in prompt
        assert 'Do not emit a separate expected_information field.' in prompt

@pytest.mark.parametrize('reason', [None, False, 0, {}, [], '', '  '])
@pytest.mark.parametrize('profile', PROFILES)
def test_current_reason_must_still_be_nonblank_text_without_a_forecast_template(monkeypatch, reason, profile):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', profile)
    obj = shape()
    obj['reason'] = reason
    before = deepcopy(obj)
    with pytest.raises(ValueError, match='Empty action reason'):
        validate_shape(obj)
    assert obj == before



def test_new_control_only_call_commits_reason_without_candidate_and_replays(campaign, monkeypatch):
    (adapter, evidence) = campaign
    # A stop of a queued launch is the control-only action without a candidate, so the fixture
    # first approves one launch.
    from trex.execution import campaign_runtime as runtime
    (_, candidate) = built(evidence)
    apply_actions(adapter, evidence.task_context, [action(evidence, candidate)], [candidate], decision_id='start', selected_launches=[launch(candidate)])
    evidence = replace(evidence, task_context=runtime.project(adapter, replace(evidence, task_context={})))
    text = '  This route is waiting; pause it while comparing evidence from active routes.\n' + 'Ωμ reason. ' * 60
    command = merged(action(evidence, None, verb='stop', kind='batch', local=candidate.candidate_id), text)
    context = {**evidence.task_context, 'review_scope': 'existing_work_control_only'}
    context['context_sha256'] = digest({k: v for (k, v) in context.items() if k != 'context_sha256'})
    evidence = replace(evidence, task_context=context)
    obj = {'abstain': False, 'candidate_decisions': [], 'actions': [command], 'rationale': ''}
    before = deepcopy(obj)
    client = MagicMock()
    client.chat.return_value = response(obj)
    monkeypatch.setattr(supervisor, 'create_client', lambda *a, **k: client)
    output = supervisor.call_supervisor(evidence, [], [])
    assert output.valid, output.fail_reason
    assert output.candidate_decisions == [] and output.actions == [command]
    assert json.loads(output.raw_text) == before and obj == before and (client.chat.call_count == 1)
    applied = apply_actions(adapter, context, output.actions, [], decision_id='control-only')
    assert applied.responses
    saved = adapter.ledger.read()
    assert saved['scientific_decisions']['control-only']['actions'] == [command]
    again = apply_actions(adapter, context, output.actions, [], decision_id='control-only')
    assert again.replayed and adapter.ledger.read() == saved
    (capsules, sources) = episodes(adapter.origin, saved, adapter.ledger.summary(), [], target_profile=adapter.target_profile, evaluator=adapter.evaluator)
    capsule = next((c for c in capsules if c['decision_id'] == 'control-only'))
    assert capsule['actions'][0]['reason'] == text and 'expected_information' not in capsule['actions'][0]
    assert compact_episode(capsule)['actions'][0]['reason'] == text
    assert 'expected_information' not in compact_episode(capsule)['actions'][0]
    changed = deepcopy(command)
    changed['action'] = 'extend'  # same request ID, other content
    changed['resource_increment'] = {'gpu_h': 0.1, 'lease_expires_at': 2000000000, 'next_review_after_s': 60}
    with pytest.raises(ActionRejected) as exc:
        apply_actions(adapter, context, [changed], [], decision_id='changed-execution')
    assert exc.value.code == 'request_id_reused' and adapter.ledger.read() == saved

def test_new_generation_action_and_review_keep_distinct_original_prose_in_packed_feedback(campaign, monkeypatch):
    from trex import campaign_contract
    from trex.llm import context_packing
    from trex.tests.fixtures.simple_controller_batch_conditions import _context
    (adapter, evidence) = campaign
    (h, c) = built(evidence)
    for entry in [h, c]:
        adapter.archive.append(entry)
    text = '  Fund this bounded redesign to check structural retention; its effect is uncertain.\n' + 'Ωμέ Δλ. ' * 90
    command = merged(action(evidence, c), text)
    review = to_jsonable(current(c.candidate_id, reasoning_trace='Compare this candidate with alternatives; inspect the resulting SU and cost.'))
    obj = {'abstain': False, 'candidate_decisions': [review], 'actions': [command], 'rationale': ''}
    client = MagicMock()
    client.chat.return_value = response(obj)
    monkeypatch.setattr(supervisor, 'create_client', lambda *a, **k: client)
    output = supervisor.call_supervisor(evidence, [h], [c])
    assert output.valid, output.fail_reason
    ([selected], _) = campaign_contract.select_launches(evidence, [c], output, slots=1, tick_id='generation', fallback_reason=None)
    apply_actions(adapter, evidence.task_context, output.actions, [c], decision_id='generation', selected_launches=[selected], candidate_decisions=output.candidate_decisions, ranked_candidate_ids=[c.candidate_id])
    state = adapter.ledger.read()
    stored = state['scientific_decisions']['generation']
    assert stored['actions'] == [command]
    expected = {'reasoning_trace': review['reasoning_trace'], 'evidence_refs': review['evidence_refs']}
    assert stored['launch_expectations'] == {c.candidate_id: expected}
    episode = {'decision_id': 'generation', 'source_decision': stored}
    ref = RecordRef(adapter.origin, 'receipt', 'episode', digest(episode))
    (batches, _) = outcome_contexts(state, [(ref, episode)])
    joined = batches[c.candidate_id][0]
    assert joined['reason'] == text and 'expected_information' not in joined and (joined['launch_expectation'] == expected)
    ctx = _context(campaign)
    for row in ctx['input_rows']:
        row['batch_id'] = c.candidate_id
        row['requested_interpretation'] = batches[c.candidate_id]
    view = prompt_view(ctx)
    for actual in [view, core_view(view, supervisor=True)]:
        body = {'task_context': deepcopy(actual)}
        context_packing._recount_transmitted(body)
        value = body['task_context'][BATCH_CONDITIONS][c.candidate_id][0]
        assert value['reason'] == text and 'expected_information' not in value
    row = decision_view({'response_text': json.dumps(obj)}, {}, [])['proposals'][-1]
    assert row['stated_reason'] == text and 'expected_information' not in row

def test_observation_request_without_candidate_keeps_current_reason_after_restart(obs, monkeypatch):
    (adapter, evidence) = obs
    from trex.execution.tranches import TrancheLedger
    text = 'Measure the same input with the registered predictor to compare the interface assessment.'
    command = request(evidence, [item(ref_of(evidence), rid='inner')], 'outer')
    command = merged(command, text)
    obj = {'abstain': False, 'candidate_decisions': [], 'actions': [command], 'rationale': ''}
    client = MagicMock()
    client.chat.return_value = response(obj)
    monkeypatch.setattr(supervisor, 'create_client', lambda *a, **k: client)
    output = supervisor.call_supervisor(evidence, [], [])
    assert output.valid, output.fail_reason
    apply_actions(adapter, evidence.task_context, output.actions, [], decision_id='observation')
    saved = adapter.ledger.read()
    assert TrancheLedger(adapter.ledger.root).read() == saved
    (capsules, sources) = episodes(adapter.origin, saved, adapter.ledger.summary(), [], target_profile=adapter.target_profile, evaluator=adapter.evaluator)
    (_, observations) = outcome_contexts(saved, sources)
    record = next(iter(saved['advisory_observations'].values()))
    [joined] = observations[record['observation_id']]
    assert joined['reason'] == text and 'expected_information' not in joined
    assert saved['scientific_decisions']['observation']['actions'] == [command]
    original = digest(saved['scientific_decisions']['observation'])
    repeated = apply_actions(adapter, evidence.task_context, output.actions, [], decision_id='observation')
    assert repeated.replayed and adapter.ledger.read() == saved
    assert digest(adapter.ledger.read()['scientific_decisions']['observation']) == original

def test_semantic_execution_hash_never_depends_on_prose():
    old = shape()
    old['expected_information'] = 'Separate old forecast'
    new = merged(old, 'Merged future-aware explanation')
    assert semantic_action(old) == semantic_action(new) and digest(old) != digest(new)
