"""Exact source-owned intent semantics with unchanged native execution bindings."""

from trex.tests.fixtures.campaign_control import bridge
from trex.candidate_comparisons import local_baseline_id
from copy import deepcopy
from dataclasses import fields, replace
import pytest
from trex import campaign_contract
from trex.archive import Archive
from trex.candidate_hypotheses import candidate_intent_contracts, hypothesis_ref, hypothesis_revision_index
from trex.schemas import ActionCandidate, AliasedHypothesisCard, HypothesisCard, hypothesis_comparison_refs, to_jsonable
from trex.tests.fixtures.candidate_hypothesis_runtime import compiled
from trex.tests.fixtures.campaign_control import campaign
ORIGIN = '11111111-1111-4111-8111-111111111111'
SOURCE_FIELDS = {'description', 'intent', 'comparison_refs', 'requested_observations'}
RUNTIME_FIELDS = {'snapshot_id', 'execution_parent_ref', 'primary_comparison_ref', 'frozen_parent', 'frozen_metric_reference'}

def source(description='Original exact scientific question', **changes):
    return replace(HypothesisCard('same-source-id', 1, description, ['evidence'], proposals=[{'method_family': 'proteinmpnn_redesign', 'config_delta': {'num_sequences': 2}}]), **changes)

def binding():
    """Current frozen execution input and comparison bindings."""
    parent = {'archive_id': ORIGIN, 'kind': 'result', 'local_id': 'parent', 'row_sha256': 'b' * 64}
    return {'snapshot_id': 'a' * 64, 'execution_parent_ref': parent, 'primary_comparison_ref': deepcopy(parent), 'frozen_parent': {'path': '/frozen/design-input.pdb', 'sha256': 'c' * 64}, 'frozen_metric_reference': {'path': '/frozen/metric-reference.pdb', 'sha256': 'd' * 64}}

def candidate(cards, contract=None):
    return ActionCandidate('source-candidate', [hypothesis_ref(h, archive_id=ORIGIN) for h in cards], 'parent', 'proteinmpnn_redesign', {'num_sequences': 2}, intent_contract=binding() if contract is None else contract)

def test_new_ordinary_builder_removes_only_source_four(campaign):
    (adapter, _, card, action) = compiled(campaign)
    before = to_jsonable(card)
    assert set(action.intent_contract) == RUNTIME_FIELDS
    assert not SOURCE_FIELDS.intersection(action.intent_contract)
    [view] = candidate_intent_contracts(action, hypothesis_revision_index([card]), archive_id=adapter.origin)
    expected = to_jsonable(card)
    assert {k: view[k] for k in SOURCE_FIELDS} == {k: expected[k] for k in SOURCE_FIELDS}
    assert {k: view[k] for k in RUNTIME_FIELDS} == action.intent_contract
    assert to_jsonable(card) == before
    assert set(campaign_contract.intent_fields(card)) == SOURCE_FIELDS

def test_alias_source_builder_keeps_origin_and_same_execution_identity(campaign):
    (adapter, evidence, card, original) = compiled(campaign)
    aliased = AliasedHypothesisCard(**{f.name: getattr(card, f.name) for f in fields(HypothesisCard)}, reference_origin={'source': 'alias-fixture'})
    adapter.archive.append(aliased)
    ([action], rejected) = campaign_contract.build_with_rejections([aliased], evidence)
    assert rejected == []
    assert action.candidate_id == original.candidate_id
    assert action.config_delta == original.config_delta
    assert action.parent_result_id == original.parent_result_id
    assert action.intent_contract == {**original.intent_contract, 'reference_origin': aliased.reference_origin}
    [view] = candidate_intent_contracts(action, hypothesis_revision_index([aliased]), archive_id=adapter.origin)
    assert view['description'] == aliased.description
    assert view['reference_origin'] == aliased.reference_origin





@pytest.mark.parametrize('contract', [{}, {'qualification_authority': 'operator'}, {'proton_execution': {'request': {'cpu_threads': 8}}}, {'snapshot_id': 'a' * 64}, {'execution_parent_ref': None}])
def test_source_free_system_and_operator_contracts_gain_no_source_obligation(contract):
    action = candidate([], contract=contract)
    assert candidate_intent_contracts(action) == [contract]

def test_whole_null_contract_preserves_raw_null_without_source_fallback():
    action = replace(candidate([]), intent_contract=None)
    assert candidate_intent_contracts(action) == [None]
    assert to_jsonable(action)['intent_contract'] is None

def test_multiple_exact_revisions_preserve_all_contexts_in_reference_order():
    first = source('First recorded question')
    second = replace(first, description='Later independent question', intent='evidence_acquisition', requested_observations=[{'request_id': 'comparison', 'kind': 'target_panel'}])
    action = candidate([second, first, second])
    views = candidate_intent_contracts(action, hypothesis_revision_index([first, second]), archive_id=ORIGIN)
    assert [view['description'] for view in views] == [second.description, first.description]
    assert [view['intent'] for view in views] == [second.intent, first.intent]
    assert views[0]['requested_observations'] == second.requested_observations
    assert views[1]['requested_observations'] == first.requested_observations
    assert len(action.hypothesis_refs) == 3

@pytest.mark.parametrize('damage', ['missing', 'foreign', 'missing_origin', 'empty_sources', 'wrong_index_value'])
def test_unavailable_source_is_explicit_not_an_empty_eligible_contract(damage):
    card = source()
    action = candidate([card])
    index = hypothesis_revision_index([card])
    origin = ORIGIN
    if damage == 'missing':
        index = hypothesis_revision_index([replace(card, description='Another same-ID revision')])
    elif damage == 'foreign':
        action = replace(action, hypothesis_refs=[replace(action.hypothesis_refs[0], archive_id='22222222-2222-4222-8222-222222222222')])
    elif damage == 'missing_origin':
        origin = None
    elif damage == 'empty_sources':
        action = replace(action, hypothesis_refs=[])
    else:
        index[next(iter(index))] = replace(card, description='Mutated indexed source')
    with pytest.raises(ValueError, match='Exact source intent unavailable'):
        candidate_intent_contracts(action, index, archive_id=origin)

def test_one_available_and_one_missing_source_never_returns_a_partial_semantic_result():
    (first, second) = (source(), source('Second question'))
    action = candidate([first, second])
    with pytest.raises(ValueError, match='revision missing'):
        candidate_intent_contracts(action, hypothesis_revision_index([first]), archive_id=ORIGIN)

def test_source_view_is_private_and_preserves_native_runtime_payload():
    card = source(comparison_refs=[{'ref': binding()['execution_parent_ref']}])
    authority = {'request': {'cpu_threads': 8, 'conditions': {'count': 3}}, 'python': '/frozen/python'}
    contract = {**binding(), 'proton_execution': authority, 'reference_origin': {'source': 'alias'}}
    action = candidate([card], contract)
    (before_action, before_card) = (to_jsonable(action), to_jsonable(card))
    [view] = candidate_intent_contracts(action, hypothesis_revision_index([card]), archive_id=ORIGIN)
    assert view['proton_execution'] == authority
    view['proton_execution']['request']['cpu_threads'] = 99
    view['comparison_refs'][0]['ref']['local_id'] = 'changed'
    view['frozen_parent']['path'] = 'changed'
    assert to_jsonable(action) == before_action and to_jsonable(card) == before_card

def test_supplied_bulk_index_never_causes_per_candidate_archive_reads(monkeypatch):
    card = source()
    action = candidate([card])
    index = hypothesis_revision_index([card])

    def forbidden(*args, **kwargs):
        raise AssertionError('Source reader must reuse the supplied bulk index')
    monkeypatch.setattr(Archive, 'iter_records', forbidden)
    for i in range(20):
        [view] = candidate_intent_contracts(replace(action, candidate_id=f'candidate-{i}'), index, archive_id=ORIGIN)
        assert view['description'] == card.description

@pytest.mark.parametrize('raw_source',[False,True])
def test_external_current_source_resolves_equally_as_typed_record_or_raw_row(raw_source):
    parent=binding()['execution_parent_ref']
    card=HypothesisCard('external-exact-source',1,'An externally supplied current source.', ['evidence'],proposals=[],comparison_refs=[{'ref':parent}])
    action=candidate([card]);source_row=to_jsonable(card) if raw_source else card
    before=to_jsonable(card)
    [view]=candidate_intent_contracts(action,hypothesis_revision_index([source_row]),archive_id=ORIGIN)
    assert view['description']==card.description and view['comparison_refs']==[{'ref':parent}]
    assert view['execution_parent_ref']==binding()['execution_parent_ref']
    assert not {'claim','rationale'} & view.keys()
    assert to_jsonable(card)==before

@pytest.mark.parametrize('multiple', [False, True])
def test_core_candidate_view_preserves_every_source_intent_and_actual_bindings(multiple):
    from trex.llm.context_packing import _core_candidates
    first = {**binding(), 'intent': 'structural_improvement'}
    second = {**binding(), 'intent': 'evidence_acquisition'}
    payload = {'candidates': [{'candidate_id': 'core-source', 'method_family': 'proteinmpnn_redesign', 'hypothesis_refs': [], 'config_delta': {}, 'intent_contract': [first, second] if multiple else first}]}
    _core_candidates(payload)
    projected = payload['candidates'][0]['intent_contract']
    views = projected if multiple else [projected]
    assert [view['intent'] for view in views] == ([first['intent'], second['intent']] if multiple else [first['intent']])
    for view in views:
        assert view['execution_parent_ref'] == first['execution_parent_ref']
        assert view['frozen_parent'] == first['frozen_parent']
        assert view['frozen_metric_reference'] == first['frozen_metric_reference']
        assert view['primary_comparison_ref'] == first['primary_comparison_ref']
        assert 'primary_comparison_local_id' not in view

def test_core_candidate_view_preserves_source_unavailability_instead_of_omitting_it():
    from trex.llm.context_packing import _core_candidates
    unavailable = {**binding(), 'source_unavailable': 'Exact source hypothesis revision missing'}
    payload = {'candidates': [{'candidate_id': 'missing-source', 'intent_contract': unavailable}]}
    _core_candidates(payload)
    projected = payload['candidates'][0]['intent_contract']
    assert projected['source_unavailable'] == unavailable['source_unavailable']
    assert projected['execution_parent_ref'] == unavailable['execution_parent_ref']
    assert projected['intent'] is None
