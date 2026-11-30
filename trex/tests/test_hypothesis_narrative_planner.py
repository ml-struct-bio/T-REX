"""Current description is lossless at planner, archive, and execution boundaries."""
from trex.candidate_hypotheses import candidate_intent_contracts, hypothesis_revision_index
from copy import deepcopy
from dataclasses import fields
import pytest
from trex.tests.fixtures.candidate_hypothesis_runtime import assert_source_description_visible
from trex import campaign_contract, planner
from trex.prompt_resources import text
from trex.schemas import AliasedHypothesisCard, HypothesisCard, to_jsonable
from trex.tests.fixtures.campaign_control import bridge, campaign, card
OLD_PROSE = {'reasoning_trace', 'decision_question', 'expected_information', 'outcomes'}

def current_card(evidence, rationale='The measured parent exists. Compare redesigned sequences before allocating more compute.'):
    value = card(evidence)
    for key in OLD_PROSE | {'card_profile', 'target_id', 'reference_origin'}:
        value.pop(key, None)
    value['description'] = rationale
    return value

def response(value):
    return {'abstain': False, 'confidence': 0.4, 'cards': [value], 'rationale': 'Compare the proposed route.'}

def test_current_observation_needs_no_redundant_prose_fields(campaign):
    (adapter, evidence) = campaign
    value = current_card(evidence)
    assert planner._validate_schema(response(value), allowed_evidence_refs={'evidence'}) == (True, '')
    hypothesis = planner._materialize_cards(response(value), target_id=evidence.target_id, tick_id=1)[0]
    assert len(fields(HypothesisCard)) == 8
    assert not OLD_PROSE & to_jsonable(hypothesis).keys()
    candidates = campaign_contract.build_candidates([hypothesis], evidence)
    assert len(candidates) == 1
    assert_source_description_visible(evidence, hypothesis, candidates[0])
    assert 'description' not in candidates[0].intent_contract
    assert candidate_intent_contracts(candidates[0], hypothesis_revision_index([hypothesis]), archive_id=adapter.origin)[0]['description'] == hypothesis.description
    assert hypothesis.description == value['description']
    assert not {'claim', 'rationale'} & candidates[0].intent_contract.keys()
    assert not OLD_PROSE & candidates[0].intent_contract.keys()
    assert candidates[0].config_delta == value['proposals'][0]['config_delta']

@pytest.mark.parametrize('bad', [None, '', '   ', 2, {}])
def test_current_description_validation_does_not_reintroduce_old_requirements(campaign, bad):
    (_, evidence) = campaign
    value = current_card(evidence)
    if bad is None:
        value.pop('description')
    else:
        value['description'] = bad
    (ok, reason) = planner._validate_schema(response(value), allowed_evidence_refs={'evidence'})
    assert not ok and 'description' in reason
    assert all((field not in reason for field in OLD_PROSE))

def test_new_strategy_and_contingent_feedback_are_preserved_verbatim(campaign):
    (adapter, evidence) = campaign
    rationale = 'Observation: the current scaffold repeats a structural cluster.\nHypothesis: combine a different supported generator setting with this redesign route.\nIf canonical observations do not improve diversity at acceptable cost, reconsider the parent.\n' + 'Tentative alternative; no new experimental result is claimed. ' * 40
    value = current_card(evidence, rationale)
    value['proposals'][0]['config_delta']['num_sequences'] = 7
    assert planner._validate_schema(response(value), allowed_evidence_refs={'evidence'}) == (True, '')
    hypothesis = planner._materialize_cards(response(value), target_id=evidence.target_id, tick_id=1)[0]
    adapter.archive.append(hypothesis)
    assert hypothesis.description == rationale
    candidate = campaign_contract.build_candidates([hypothesis], evidence)[0]
    assert candidate.config_delta['num_sequences'] == 7
    assert_source_description_visible(evidence, hypothesis, candidate)

def test_existing_alias_transport_preserves_current_narrative(campaign):
    (_, evidence) = campaign
    value = current_card(evidence)
    origin = {'reference_view_id': 'saved-view', 'bindings': {'R1': value['comparison_refs'][0]['ref']}}
    value['reference_origin'] = origin
    hypothesis = planner._materialize_cards(response(value), target_id=evidence.target_id, tick_id=1)[0]
    assert isinstance(hypothesis, AliasedHypothesisCard)
    assert hypothesis.description == value['description']
    raw = to_jsonable(hypothesis)
    assert raw['reference_origin'] == origin
    assert not (OLD_PROSE | {'target_id', 'card_profile'}) & raw.keys()



def test_structural_proposal_has_no_automatic_prediction_score_requirement(campaign):
    (_, evidence) = campaign
    value = current_card(evidence)
    value['intent'] = 'structural_improvement'
    (ok, reason) = planner._validate_schema(response(value), allowed_evidence_refs={'evidence'})
    assert ok, reason
    h = planner._materialize_cards(response(value), target_id=evidence.target_id, tick_id=1)[0]
    assert not hasattr(h, 'predicted_metric_changes')



@pytest.mark.parametrize('key', ['campaign_contract.PLANNER_RULES', 'campaign_contract.PLANNER_OUTPUT_TEMPLATE'])
def test_current_prompt_has_one_public_narrative_and_adaptive_choices(key):
    prompt = text(key)
    assert 'description' in prompt and 'one self-contained' in prompt
    assert 'primary:true' in prompt
    assert all((field not in prompt for field in OLD_PROSE))
    assert 'feedback' in prompt and 'native settings' in prompt.replace('methods/native', 'native')


