"""Description and comparison roles preserve exact executable bindings."""

from trex.tests.fixtures.campaign_control import bridge
from trex.candidate_comparisons import local_baseline_id
from copy import deepcopy
from dataclasses import fields, replace
import pytest
from trex.candidate_hypotheses import candidate_intent_contracts, hypothesis_revision_index
from trex.tests.fixtures.candidate_hypothesis_runtime import assert_source_description_visible
from trex import campaign_contract, planner
from trex.identity import RecordRef
from trex.schemas import HypothesisCard, ResultRecord, to_jsonable
from trex.tests.fixtures.campaign_control import campaign, card

def current(evidence):
    old = card(evidence)
    return {'description': 'Compare two declared redesign settings using completed observations and measured cost.\nIf distinct strict designs do not increase, reconsider the parent or route.', 'evidence_refs': ['evidence'], 'intent': old['intent'], 'proposals': [{'method_family': 'proteinmpnn_redesign', 'config_delta': {'num_sequences': 2}}], 'comparison_refs': deepcopy(old['comparison_refs']), 'requested_observations': deepcopy(old['requested_observations'])}

def response(value):
    return {'abstain': False, 'confidence': 0.5, 'cards': [value], 'rationale': 'Compare executable choices.'}

def materialize(evidence, value):
    (valid, reason) = planner._validate_schema(response(value), allowed_evidence_refs={'evidence'})
    assert valid, reason
    return planner._materialize_cards(response(value), target_id=evidence.target_id, tick_id=1)[0]

def two_results(adapter, evidence):
    from trex.execution import campaign_runtime
    original = next(adapter.archive.iter_records(ResultRecord))
    adapter.archive.append(replace(original, result_id='second-comparison'))
    evidence = replace(evidence, task_context=campaign_runtime.project(adapter, evidence))
    refs = {r['ref']['local_id']: r['ref'] for r in evidence.task_context['input_rows']}
    return (evidence, refs[original.result_id], refs['second-comparison'])

def test_new_description_remains_one_verbatim_string_through_candidate_build(campaign):
    (_, evidence) = campaign
    value = current(evidence)
    before = deepcopy(value)
    hypothesis = materialize(evidence, value)
    assert len(fields(HypothesisCard)) == 8
    assert hypothesis.description == value['description']
    assert not {'claim', 'rationale', 'primary_comparison_ref'} & to_jsonable(hypothesis).keys()
    candidate = campaign_contract.build_candidates([hypothesis], evidence)[0]
    assert_source_description_visible(evidence, hypothesis, candidate)
    assert 'description' not in candidate.intent_contract
    assert candidate_intent_contracts(candidate, hypothesis_revision_index([hypothesis]), archive_id=evidence.task_context['archive_id'])[0]['description'] == value['description']
    assert not {'claim', 'rationale'} & candidate.intent_contract.keys()
    assert value == before

@pytest.mark.parametrize('extra', [{'claim': 'Another claim'}, {'rationale': 'Another explanation'}, {'primary_comparison_ref': None}])
def test_new_and_historical_narrative_or_primary_owners_cannot_mix(campaign, extra):
    (_, evidence) = campaign
    value = {**current(evidence), **extra}
    before = deepcopy(value)
    (valid, _) = planner._validate_schema(response(value), allowed_evidence_refs={'evidence'})
    assert not valid and value == before

@pytest.mark.parametrize('bad', [None, '', ' ', 7, {}])
def test_description_must_be_a_nonempty_string(campaign, bad):
    (_, evidence) = campaign
    value = current(evidence)
    value['description'] = bad
    (valid, reason) = planner._validate_schema(response(value), allowed_evidence_refs={'evidence'})
    assert not valid and 'description' in reason.lower()





def test_explicit_second_primary_never_rebinds_an_explicit_first_parent(campaign):
    (adapter, evidence) = campaign
    (evidence, first, second) = two_results(adapter, evidence)
    value = current(evidence)
    value['comparison_refs'] = [{'ref': first}, {'ref': second, 'primary': True}]
    value['proposals'][0]['execution_parent_ref'] = first
    before = deepcopy(value)
    hypothesis = materialize(evidence, value)
    candidate = campaign_contract.build_candidates([hypothesis], evidence)[0]
    assert candidate.parent_result_id == first['local_id']
    assert local_baseline_id(candidate, archive_id=evidence.task_context['archive_id']) == second['local_id']
    assert candidate.intent_contract['execution_parent_ref'] == first
    assert candidate.intent_contract['primary_comparison_ref'] == second
    assert value == before
    assert RecordRef.from_json(second).to_dict() == second
    assert 'primary' not in candidate.intent_contract['primary_comparison_ref']

def test_multiple_unmarked_comparisons_do_not_infer_an_execution_parent(campaign):
    (adapter, evidence) = campaign
    (evidence, first, second) = two_results(adapter, evidence)
    value = current(evidence)
    value['comparison_refs'] = [{'ref': first}, {'ref': second}]
    hypothesis = materialize(evidence, value)
    (built, rejected) = campaign_contract.build_with_rejections([hypothesis], evidence)
    assert not built and rejected[0].code == 'execution_parent_ambiguous'
    assert campaign_contract.primary_comparison_ref(value) is None
    assert campaign_contract.primary_comparison_ref({**value, 'comparison_refs': []}) is None
    assert campaign_contract.primary_comparison_ref({**value, 'comparison_refs': [{'ref': first}]}) == first

@pytest.mark.parametrize('damage', ['duplicate', 'two-primary', 'primary-number', 'primary-string', 'bare-ref', 'extra-key'])
def test_invalid_comparison_metadata_is_not_silently_repaired(campaign, damage):
    (_, evidence) = campaign
    value = current(evidence)
    first = value['comparison_refs'][0]['ref']
    if damage == 'duplicate':
        value['comparison_refs'] = [{'ref': first}, {'ref': first, 'primary': True}]
    elif damage == 'two-primary':
        value['comparison_refs'] = [{'ref': first, 'primary': True}, {'ref': {**first, 'local_id': 'another'}, 'primary': True}]
    elif damage in {'primary-number', 'primary-string'}:
        value['comparison_refs'][0]['primary'] = 1 if damage == 'primary-number' else 'true'
    elif damage == 'bare-ref':
        value['comparison_refs'] = [first]
    else:
        value['comparison_refs'][0]['rank'] = 1
    before = deepcopy(value)
    (valid, _) = planner._validate_schema(response(value), allowed_evidence_refs={'evidence'})
    assert not valid and value == before

def test_marked_wrong_hash_comparison_is_rejected_instead_of_falling_back(campaign):
    (_, evidence) = campaign
    value = current(evidence)
    value['comparison_refs'][0]['ref']['row_sha256'] = 'f' * 64
    value['comparison_refs'][0]['primary'] = True
    hypothesis = materialize(evidence, value)
    (built, rejected) = campaign_contract.build_with_rejections([hypothesis], evidence)
    assert not built and rejected[0].code == 'card_contract_invalid'
    assert 'hash' in rejected[0].reason
