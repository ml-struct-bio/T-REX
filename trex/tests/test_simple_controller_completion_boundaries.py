"""Failure isolation, unknown accounting, and exact feedback on the approved path."""

from trex.tests.fixtures.campaign_control import bridge
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock
import pytest
from trex.tests.fixtures.campaign_control import campaign, built, action, launch
from trex.tests.fixtures.decision_rule_profiles_shared_rules import structural_rules
from trex.tests.fixtures.tranche_loop_async import harness

@pytest.mark.parametrize('bad_field', ['reason_refs', 'action', 'subject_kind', 'observation_input_ref', 'observation_kind'])
def test_bad_reference_does_not_discard_independent_valid_launch(campaign, structural_rules, bad_field):
    from trex.execution.control_actions import apply_actions
    (adapter, evidence) = campaign
    (_, candidate) = built(evidence)
    bad = action(evidence, candidate, verb='hold', kind='campaign', local='campaign')
    bad['request_id'] = 'bad'
    if bad_field == 'subject_kind':
        bad['subject_ref']['kind'] = []
    elif bad_field.startswith('observation_'):
        bad = action(evidence, candidate, verb='evaluate_more', kind='batch')
        bad['request_id'] = 'bad'
        request = {'request_id': 'o1', 'kind': 'mouse_refold', 'protocol_id': 'p', 'input_ref': {'archive_id': evidence.task_context['archive_id'], 'kind': 'result', 'local_id': 'r1'}}
        if bad_field == 'observation_kind':
            request['kind'] = []
            request['input_ref']['row_sha256'] = 'a' * 64
        bad['observation_requests'] = [request]
    else:
        bad[bad_field] = [{}]
    good = action(evidence, candidate)
    out = apply_actions(adapter, evidence.task_context, [bad, good], [candidate], selected_launches=[launch(candidate)], decision_id='independent')
    assert list(out) == [candidate.candidate_id]
    assert len(out.rejected) == 1 and out.rejected[0].code == 'schema_invalid'

def test_committed_launch_conditions_reach_only_its_outcomes(campaign, structural_rules):
    from trex.execution.control_actions import apply_actions
    from trex.decision_memory import outcome_contexts
    from trex.identity import RecordRef, digest
    from trex.schemas import CandidateDecision
    (adapter, evidence) = campaign
    (_, candidate) = built(evidence)
    condition = 'Reconsider if canonical evaluation returns no strict structures.'
    decision = CandidateDecision(candidate_id=candidate.candidate_id, mode='explore', evidence_refs=[], global_rank=1, reasoning_trace=condition)
    apply_actions(adapter, evidence.task_context, [action(evidence, candidate)], [candidate], selected_launches=[launch(candidate)], candidate_decisions=[decision], decision_id='old')
    stored = adapter.ledger.read()['scientific_decisions']['old']
    row = {'decision_id': 'old', 'source_decision': stored}
    ref = RecordRef(adapter.origin, 'receipt', 'episode:old', digest(row))
    (by_batch, _) = outcome_contexts({}, [(ref, row)])
    assert list(by_batch) == [candidate.candidate_id]
    assert by_batch[candidate.candidate_id][0]['launch_expectation']['reasoning_trace'] == condition
    assert 'other' not in by_batch

@pytest.mark.parametrize('raw', ['{"cards": [ {"cards": []}', '[{"cards": []}]', 'Notes [brief]\n{"cards": [broken {"cards": []}', 'Answer [{"cards": []}]\n{"cards": []}'])
def test_prose_extraction_never_salvages_nested_decisions(raw):
    from trex.llm.response_objects import select
    assert select(raw, role='planner', validate=lambda x: True)[0] is None

def test_unknown_cost_propagates_but_measured_zero_stays_zero():
    from trex.evidence import route_ledger as rl
    from trex.tests.fixtures.decision_context_self_describing_view import _cand, _rec
    (a, b) = (_cand('a', 'rfd4_proteina'), _cand('b', 'pxdesign'))
    records = [_rec('a', a.method_family, 0.0), _rec('b', b.method_family, None)]
    out = rl.build(records, {'a': a, 'b': b}, {'a': a, 'b': b}, {})
    assert rl.ledger_row(out['route_ledger'], rl.candidate_route_id(a))['native_gpu_h'] == 0.0
    assert out['family_route_accounting'][b.method_family]['su_per_route_gpu_h'] is None
    assert rl.view(out['route_ledger'], 0)['omitted_routes']['native_gpu_h'] is None

@pytest.mark.parametrize('abstain', [True, False])
def test_supervisor_response_needs_no_confidence_or_repair(campaign, monkeypatch, abstain):
    from trex import supervisor
    from trex.tests.fixtures.output_contract_v2 import response
    (_, evidence) = campaign
    client = MagicMock()
    client.chat.return_value = response({'abstain': abstain, 'candidate_decisions': [], 'actions': [], 'rationale': 'Wait for evidence.'})
    monkeypatch.setattr(supervisor, 'create_client', lambda *a, **k: client)
    out = supervisor.call_supervisor(evidence, [], [])
    assert out.valid and not hasattr(out, "confidence") and (client.chat.call_count == 1)
    assert 'confidence' not in json.loads(out.raw_text)

def test_historical_cost_prior_retains_its_reference_basis(monkeypatch):
    from trex.evidence.refinement_cost import _per_final, NATIVE_GREEDY
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    (value, basis) = _per_final({}, {}, NATIVE_GREEDY)
    assert value > 0 and basis == 'reference'
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    (value, basis) = _per_final({}, {}, NATIVE_GREEDY)
    assert value > 0 and basis == 'reference'

def test_new_default_pool_matches_approved_authoring_fragment():
    from pathlib import Path
    import yaml
    from trex.campaign_profiles import SIMPLE_CONTROLLER_FAMILIES
    root = Path(__file__).resolve().parents[2]
    approved = yaml.safe_load((root / 'examples/publication_campaign/simple_controller.fields.yaml').read_text())
    assert list(SIMPLE_CONTROLLER_FAMILIES) == approved['run']['enabled_families']
    assert not {'boltzgen', 'rfdiffusion3'} & set(SIMPLE_CONTROLLER_FAMILIES)

def test_current_question_and_outcomes_survive_pressure_stubs():
    from trex.decision_context import compact_question, question_stub, compact_episode, episode_stub
    from trex.llm.context_packing import _hypotheses
    question = 'Compare the exact parent. ' * 30 + 'If the mouse result worsens, reconsider.'
    assert question_stub(compact_question({'description': question}))['description'] == question
    episode = {'decision_id': 'd', 'detail_ref': {}, 'status': 'unresolved', 'questions': [{'description': question}]}
    assert episode_stub(compact_episode(episode))['questions'][0]['description'] == question
    body = {'hypotheses': [{'description': question}]}
    _hypotheses(body)
    assert body['hypotheses'][0]['description'] == question

@pytest.mark.parametrize('prefix,suffix', [('', '\nSources [1]'), ('Sources [1]\n', ''), ('', '\nReferences [1, 2]')])
def test_numeric_prose_citations_do_not_turn_a_whole_object_into_an_array(prefix, suffix):
    from trex.llm.response_objects import select
    obj = {'cards': []}
    assert select(prefix + json.dumps(obj) + suffix, role='planner', validate=lambda x: True)[0] == obj

def test_shared_full_row_is_not_queried_or_inserted_twice(campaign, monkeypatch):
    from functools import partial
    from trex import planner, supervisor
    from trex.execution import campaign_runtime as runtime
    from trex.llm import lookup_dialogue
    from trex.tests.fixtures.lookup_dialogue import request, reply, final_card
    (adapter, ev) = campaign
    monkeypatch.setattr(lookup_dialogue, '_recovering', lambda : True)
    resolver = partial(runtime.resolve_context_refs, adapter, ev.task_context)
    (shared, planned, reviewed) = ({}, MagicMock(), MagicMock())
    planned.chat.side_effect = [reply(request(ev)), reply(final_card(ev))]
    monkeypatch.setattr(planner, 'create_client', lambda *a, **k: planned)
    assert planner.call_planner(ev, [], [], tick_id_int=1, context_resolver=resolver, shared_context=shared).valid
    reviewed.chat.side_effect = [reply(request(ev)), reply({'abstain': True, 'candidate_decisions': [], 'actions': [], 'rationale': 'Use the row already supplied.'})]
    monkeypatch.setattr(supervisor, 'create_client', lambda *a, **k: reviewed)
    out = supervisor.call_supervisor(ev, [], [], context_resolver=resolver, shared_context=shared)
    assert out.valid, out.fail_reason
    actual = json.loads(reviewed.chat.call_args_list[1].args[0][0]['content'])
    assert len(actual['context_expansions']) == 1
    assert out.usage['context_lookup_refusals'][0]['reason_code'] == 'repeated_request'

def test_preparation_charges_actual_cpu_work_when_core_gpu_is_committed(tmp_path):
    from trex.tests.fixtures.simple_controller_goal_budget import shared_ledger
    from trex.tests.fixtures.sequence_tranches import reserve
    from trex.proton.preparation import _budget_reason
    ledger = shared_ledger(tmp_path)
    reserve(ledger, 'core', native_cap_gpu_h=9.5, native_max_outputs=1)
    cfg = {'pilot_block_caps': {'native_gpu_h': 1.0, 'native_cpu_core_h': 0.1}, 'reservation': {'gpu_h': 0.0, 'cpu_core_h': 0.1}}
    assert _budget_reason(None, ledger.read(), cfg, new_blocks=1) is None

@pytest.mark.parametrize('trigger', ['new_evidence', 'timer'])
def test_supervisor_failure_hold_ends_on_normal_planning_trigger(harness, monkeypatch, trigger):
    import time
    from trex import controller
    from trex.tests.fixtures.tranche_loop_async import VALID
    harness.release.set()
    harness.calls['outcome'] = 'nothing'
    harness.calls['summary'] = {**VALID, 'supervisor': {'valid': False}, 'fallback_reason': 'schema_fail:fixture'}
    loop = harness.make('sync')
    loop._iteration()
    loop._iteration()
    assert loop.round_id == 1
    if trigger == 'new_evidence':
        monkeypatch.setattr(controller, '_tranche_planning_signature', lambda *a, **k: ('new',))
    else:
        loop.planning_hold['until'] = time.time() - 1
    loop._iteration()
    assert loop.round_id == 2
