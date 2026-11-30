"""Real role parsers with synthetic providers; no model-quality qualification."""
import copy
import json
from dataclasses import replace
from functools import partial
from unittest.mock import MagicMock
import pytest
from trex.candidate_hypotheses import candidate_intent_contracts, hypothesis_revision_index
from trex.tests.fixtures.candidate_hypothesis_runtime import assert_source_description_visible
from trex import campaign_contract, planner, supervisor
from trex.context_profiles import EXPLICIT_EXPLANATION, configured_output_profile
from trex.execution import campaign_runtime as runtime
from trex.identity import digest
from trex.llm.base import LLMResponse
from trex.tests.fixtures.campaign_control import bridge, campaign, card
from trex.tests.fixtures.output_compaction import compact_output
from trex.tests.fixtures import prompt_growth as growth

from trex.tests.fixtures.output_contract_v2 import profile, response, planner_call  # noqa: F401


@pytest.mark.parametrize('missing', ['description', 'evidence_refs', 'proposals'])
def test_compact_missing_choice_rejects_only_affected_card(campaign, monkeypatch, missing):
    (_, evidence) = campaign
    evidence = profile(evidence)
    monkeypatch.setattr(planner, '_a5x_rules', lambda : True)
    assert not hasattr(planner, '_a5x_normalize_cards')
    good = card(evidence)
    bad = copy.deepcopy(good)
    bad.pop(missing)
    (out, raw, _) = planner_call(evidence, [bad, good], monkeypatch)
    assert len(out.cards) == 1, out.fail_reason
    assert out.cards[0].description == good['description']
    assert json.loads(out.raw_text) == raw
    assert out.usage['output_contract']['scientific_policy_defaults_applied'] == []
    assert 'card_normalizations' not in out.usage

def test_unresolved_citation_is_dropped_with_a_recorded_reason(campaign, monkeypatch):
    """Only the invalid string is dropped, never silently: the drop and its reason are recorded."""
    (_, evidence) = campaign
    evidence = profile(evidence)
    good = card(evidence)
    bad = copy.deepcopy(good)
    bad['evidence_refs'].append('invented.nonexistent.measurement')
    (out, _, _) = planner_call(evidence, [bad, good], monkeypatch)
    assert len(out.cards) == 2, out.fail_reason
    assert out.cards[0].evidence_refs == good['evidence_refs']
    assert out.usage['evidence_reference_drops'] == [{'card_index': 0, 'dropped': ['invented.nonexistent.measurement'], 'kept': len(good['evidence_refs']), 'reasons': [{'ref': 'invented.nonexistent.measurement', 'code': 'unresolved_input_path'}]}]

def test_planner_exact_description_survives_materialization_and_build(campaign, monkeypatch):
    (_, evidence) = campaign
    evidence = profile(evidence)
    value = card(evidence)
    rationale = '  ' + 'Observed uncertainty. ' * 50 + 'Do not interpret pending as failure.\n'
    value['description'] = rationale
    (out, raw, _) = planner_call(evidence, [value], monkeypatch)
    assert out.valid, out.fail_reason
    assert out.cards[0].description == rationale
    assert json.loads(out.raw_text) == raw
    candidate = campaign_contract.build_candidates(out.cards, evidence)[0]
    assert candidate.parent_result_id == 'r'
    assert_source_description_visible(evidence, out.cards[0], candidate)
    assert 'description' not in candidate.intent_contract
    assert candidate_intent_contracts(candidate, hypothesis_revision_index(out.cards), archive_id=evidence.task_context['archive_id'])[0]['description'] == out.cards[0].description
    assert not {'claim', 'rationale'} & candidate.intent_contract.keys()
    assert out.usage['evidence_exposure']['inventory_valid'], out.usage['evidence_exposure']['invalid_locations']

@pytest.mark.parametrize('repair', [False, True])
def test_supervisor_exact_trace_survives_independent_action_failure(monkeypatch, repair):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.delenv('TREX_CROSS_CAMPAIGN_MEMORY', raising=False)
    context = growth.build_context(n_rows=100, n_decisions=8, n_failing=0, n_open=1, n_cards=2, n_groups=0, n_plans=0, n_admitted=0)
    evidence = profile(growth.evidence(context))
    (hypotheses, candidates) = growth.supervisor_inputs(context, families_per_card=1)
    obj = compact_output(candidates[0].candidate_id)
    trace = 'Evidence remains incomplete. ' * 40 + 'No retrospective success claim.'
    obj['candidate_decisions'][0]['reasoning_trace'] = trace
    responses = [response(obj)]
    if repair:
        bad = copy.deepcopy(obj)
        bad['actions'] = [{'action': 'continue'}]
        responses.insert(0, response(bad))
    client = MagicMock()
    client.chat.side_effect = responses
    monkeypatch.setattr(supervisor, 'create_client', lambda *a, **kw: client)
    out = supervisor.call_supervisor(evidence, hypotheses, candidates, cfg=supervisor.SupervisorCallConfig())
    assert out.valid, out.fail_reason
    assert out.candidate_decisions[0].reasoning_trace == trace
    from trex.tests.fixtures.decision_views import decision_reason
    assert not hasattr(out.candidate_decisions[0], 'why')
    assert decision_reason(out.candidate_decisions[0]) == trace
    assert json.loads(out.raw_text) == (bad if repair else obj)
    assert all((r['profile'] == EXPLICIT_EXPLANATION for r in out.usage['output_adapter_attempts']))
    assert out.actions == (bad['actions'] if repair else [])
    assert client.chat.call_count == 1 and 'schema_repair' not in out.usage
    exposure = out.usage['evidence_exposure']
    assert exposure['messages_sha256'] == digest(client.chat.call_args.args[0])

def test_lookup_produces_new_response_and_new_transmitted_manifest(campaign, monkeypatch):
    (adapter, evidence) = campaign
    evidence = profile(evidence)
    ctx = evidence.task_context
    ref = ctx['input_rows'][0]['ref']
    lookup = {'snapshot_id': ctx['snapshot_id'], 'needs_context_refs': [ref], 'rationale': 'Read exact row'}
    final = {'abstain': False, 'confidence': 0.8, 'cards': [card(evidence)], 'rationale': ''}
    client = MagicMock()
    client.chat.side_effect = [response(lookup), response(final)]
    monkeypatch.setattr(planner, 'create_client', lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1, context_resolver=partial(runtime.resolve_context_refs, adapter, ctx))
    assert out.valid, out.fail_reason
    assert client.chat.call_count == 2 and json.loads(out.raw_text) == final
    calls = out.usage['context_calls']
    (before, after) = [c['evidence_exposure'] for c in calls]
    assert before['manifest_sha256'] != after['manifest_sha256']
    assert out.usage['evidence_exposure'] == after
    occurrences = [o for r in after['records'] if r['ref'] == ref for o in r['occurrences']]
    assert any((o['representation'] == 'full_row' for o in occurrences))
    for call in client.chat.call_args_list:
        assert 'trex.evidence-exposure.v1' not in call.kwargs['system']
        assert 'trex.evidence-exposure.v1' not in call.args[0][0]['content']

def test_output_profile_is_explicit_and_legacy_remains_default():
    assert configured_output_profile({}) == 'legacy'
    assert configured_output_profile({'campaign': {'output_profile': EXPLICIT_EXPLANATION}}) == EXPLICIT_EXPLANATION
    with pytest.raises(ValueError):
        configured_output_profile({'campaign': {'output_profile': 'unknown'}})
