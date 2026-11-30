"""Intent contracts without copied source fields keep historical and exact-source compatibility.

These synthetic CPU boundary cases exercise no predictor, provider or GPU.
"""

from trex.tests.fixtures.campaign_control import bridge
from trex.candidate_comparisons import local_baseline_id
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import pytest
from trex import campaign_contract
from trex.archive import Archive, _reconstruct
from trex.candidate_hypotheses import candidate_intent_contracts, hypothesis_ref, hypothesis_revision_index
from trex.identity import digest
from trex.schemas import ActionCandidate, AliasedHypothesisCard, HypothesisCard, to_jsonable
from trex.tests.fixtures.candidate_hypothesis_runtime import compiled
from trex.tests.fixtures.campaign_control import campaign
SOURCE_FIELDS = ('description', 'intent', 'comparison_refs', 'requested_observations')
BINDING_FIELDS = {'snapshot_id', 'primary_comparison_ref', 'execution_parent_ref', 'frozen_parent', 'frozen_metric_reference'}
FOREIGN_ARCHIVE = '22222222-2222-4222-8222-222222222222'

def contexts(candidate, card, adapter):
    return candidate_intent_contracts(candidate, hypothesis_revision_index([card]), archive_id=adapter.origin)

def with_source(candidate, card, adapter):
    return replace(candidate, hypothesis_refs=[hypothesis_ref(card, archive_id=adapter.origin)])

@pytest.mark.parametrize('alias', [False, True])
def test_current_and_alias_build_remove_only_four_copies_and_keep_actual_binding(campaign, alias):
    (adapter, evidence, card, _) = compiled(campaign)
    if alias:
        card = AliasedHypothesisCard(**to_jsonable(card), reference_origin={'profile': 'fixture-source-alias'})
    candidate = campaign_contract.build_candidates([card], evidence)[0]
    before = deepcopy(to_jsonable(candidate))
    assert type(candidate) is ActionCandidate
    assert not set(SOURCE_FIELDS).intersection(candidate.intent_contract)
    assert set(candidate.intent_contract) == BINDING_FIELDS | ({'reference_origin'} if alias else set())
    assert candidate.parent_result_id == local_baseline_id(candidate, archive_id=evidence.task_context['archive_id']) == 'r'
    assert candidate.config_delta == {'num_sequences': 2}
    assert candidate.intent_contract['snapshot_id'] == evidence.task_context['snapshot_id']
    assert candidate.intent_contract['execution_parent_ref'] == evidence.task_context['input_rows'][0]['ref']
    assert candidate.intent_contract['primary_comparison_ref'] == card.comparison_refs[0]['ref']
    assert candidate.intent_contract['frozen_parent'] and candidate.intent_contract['frozen_metric_reference']
    [view] = contexts(candidate, card, adapter)
    for field in SOURCE_FIELDS:
        assert view[field] == getattr(card, field)
    assert {key: view[key] for key in candidate.intent_contract} == candidate.intent_contract
    assert to_jsonable(candidate) == before

def test_earlier_source_revision_wins_over_later_same_id_without_changing_candidate_id(campaign):
    (adapter, evidence, card, candidate) = compiled(campaign)
    newer = replace(card, description='Later contradictory strategy', intent='evidence_acquisition', requested_observations=[{'request_id': 'later-valid-observation', 'kind': 'af2_refold', 'protocol_id': 'canonical_af2_target_aligned', 'input_role': 'generated_descendants'}])
    newer_candidate = campaign_contract.build_candidates([newer], evidence)[0]
    assert newer_candidate.candidate_id == candidate.candidate_id
    assert newer_candidate.hypothesis_refs != candidate.hypothesis_refs
    index = hypothesis_revision_index([newer, card])
    before = deepcopy(to_jsonable(candidate))
    [view] = candidate_intent_contracts(candidate, index, archive_id=adapter.origin)
    assert view['description'] == card.description and view['intent'] == card.intent
    assert view['description'] != newer.description and view['intent'] != newer.intent
    assert to_jsonable(candidate) == before

@pytest.mark.parametrize('damage', ['missing', 'latest_only', 'foreign', 'no_origin', 'no_refs', 'projected'])
def test_unavailable_exact_source_never_becomes_an_empty_eligible_context(campaign, damage):
    (adapter, _, card, candidate) = compiled(campaign)
    index = hypothesis_revision_index([card])
    origin = adapter.origin
    if damage == 'missing':
        index = {}
    elif damage == 'latest_only':
        index = hypothesis_revision_index([replace(card, description='Different latest revision')])
    elif damage == 'foreign':
        candidate = replace(candidate, hypothesis_refs=[replace(candidate.hypothesis_refs[0], archive_id=FOREIGN_ARCHIVE)])
    elif damage == 'no_origin':
        origin = None
    elif damage == 'no_refs':
        candidate = replace(candidate, hypothesis_refs=[])
    else:
        projected = {**to_jsonable(card), 'display_only_note': 'This is a UI projection'}
        index = hypothesis_revision_index([projected])
    before = deepcopy(to_jsonable(candidate))
    with pytest.raises(ValueError, match='source|hypothesis|archive|origin|revision'):
        candidate_intent_contracts(candidate, index, archive_id=origin)
    assert to_jsonable(candidate) == before

def test_original_index_key_cannot_authorize_changed_source_content(campaign):
    (adapter, _, card, candidate) = compiled(campaign)
    altered = {**to_jsonable(card), 'description': 'Changed after the revision index was created'}
    index = {(card.hypothesis_id, candidate.hypothesis_refs[0].row_sha256): altered}
    before = deepcopy(altered)
    with pytest.raises(ValueError, match='source|revision'):
        candidate_intent_contracts(candidate, index, archive_id=adapter.origin)
    assert altered == before

def test_all_exact_distinct_revisions_are_kept_in_reference_order(campaign):
    (adapter, _, card, candidate) = compiled(campaign)
    later = replace(card, description='Second question about the same parent', intent='mechanism_test', requested_observations=[{'request_id': 'later', 'kind': 'af2_refold', 'protocol_id': 'canonical_af2_target_aligned', 'input_role': 'generated_descendants'}])
    (first_ref, later_ref) = (hypothesis_ref(row, archive_id=adapter.origin) for row in (card, later))
    candidate = replace(candidate, hypothesis_refs=[later_ref, first_ref, later_ref])
    views = candidate_intent_contracts(candidate, hypothesis_revision_index([card, later]), archive_id=adapter.origin)
    assert len(views) == 2
    assert [view['description'] for view in views] == [later.description, card.description]
    assert [view['intent'] for view in views] == [later.intent, card.intent]
    assert views[0]['requested_observations'] == later.requested_observations
    assert views[1]['requested_observations'] == card.requested_observations
    assert all((view['execution_parent_ref'] == candidate.intent_contract['execution_parent_ref'] for view in views))

def test_one_missing_source_among_several_cannot_silently_drop_its_context(campaign):
    (adapter, _, card, candidate) = compiled(campaign)
    missing = replace(card, hypothesis_id='unavailable-second-source', description='Do not drop this question')
    candidate = replace(candidate, hypothesis_refs=[candidate.hypothesis_refs[0], hypothesis_ref(missing, archive_id=adapter.origin)])
    with pytest.raises(ValueError, match='source|revision'):
        candidate_intent_contracts(candidate, hypothesis_revision_index([card]), archive_id=adapter.origin)



@pytest.mark.parametrize('contract, family, config', [({}, 'structure_refilter', {'tranche_obligation_id': 'admitted-existing-obligation'}), ({}, 'structure_refilter', {'evaluator_canary_id': 'existing-canary'}), ({}, 'esmfold2_full', {}), ({'qualification_authority': 'operator'}, 'rfd4_proteina', {}), ({'proton_execution': {'parent_ref': {'local_id': 'registered'}, 'request': {'cpu_threads': 4}}}, 'proton_pottsmpnn_redesign', {})])
def test_system_and_bind_only_contracts_do_not_inherit_new_obligations(campaign, contract, family, config):
    (adapter, _, card, candidate) = compiled(campaign)
    card = replace(card, requested_observations=[{'request_id': 'must-not-be-reissued', 'kind': 'af2_refold', 'protocol_id': 'canonical_af2_target_aligned', 'input_role': 'generated_descendants'}])
    candidate = with_source(replace(candidate, method_family=family, config_delta=config, intent_contract=deepcopy(contract)), card, adapter)
    before = deepcopy(to_jsonable(candidate))
    [view] = candidate_intent_contracts(candidate, hypothesis_revision_index([card]), archive_id=adapter.origin)
    assert view == contract
    assert 'requested_observations' not in view and 'comparison_refs' not in view
    assert to_jsonable(candidate) == before

def test_runtime_and_proton_binding_values_remain_private_and_unmodified(campaign):
    (adapter, _, card, candidate) = compiled(campaign)
    authority = {'parent_ref': deepcopy(candidate.intent_contract['execution_parent_ref']), 'request': {'parent_sha256': 'a' * 64, 'cpu_threads': 4, 'native': {'solver': [1, 2, 3]}}}
    candidate = replace(candidate, intent_contract={**deepcopy(candidate.intent_contract), 'proton_execution': authority})
    (card_before, candidate_before) = (deepcopy(to_jsonable(card)), deepcopy(to_jsonable(candidate)))
    [view] = contexts(candidate, card, adapter)
    assert {key: view[key] for key in candidate.intent_contract} == candidate.intent_contract
    view['proton_execution']['request']['native']['solver'].append(99)
    view['frozen_parent']['sha256'] = 'b' * 64
    view['comparison_refs'][0]['ref']['local_id'] = 'do-not-mutate-source'
    assert to_jsonable(card) == card_before and to_jsonable(candidate) == candidate_before
    [repeated] = contexts(candidate, card, adapter)
    assert repeated['proton_execution'] == candidate.intent_contract['proton_execution']
    assert repeated['comparison_refs'] == card.comparison_refs

def test_raw_and_typed_candidate_views_have_equal_source_semantics(campaign):
    (adapter, _, card, candidate) = compiled(campaign)
    index = hypothesis_revision_index([card])
    raw = deepcopy(to_jsonable(candidate))
    assert candidate_intent_contracts(raw, index, archive_id=adapter.origin) == contexts(candidate, card, adapter)
    assert to_jsonable(_reconstruct(ActionCandidate, raw)) == raw

def test_exact_source_read_uses_supplied_index_without_archive_scans(campaign, monkeypatch):
    (adapter, _, card, candidate) = compiled(campaign)
    index = hypothesis_revision_index([card])

    def forbidden(*args, **kwargs):
        raise AssertionError('The shared source reader must use the already built revision index')
    monkeypatch.setattr(Archive, 'iter_records', forbidden)
    assert candidate_intent_contracts(candidate, index, archive_id=adapter.origin)[0]['description'] == card.description









def test_goal_view_keeps_dependencies_from_every_exact_wire_context():
    from trex.goal_working_view import select
    from trex.decision_dependencies import _visible_rows
    from trex.tests.fixtures.goal_working_view import body, row
    rows = [row(index) for index in range(8)]
    value = body(rows)
    value['candidates'] = [{'intent_contract': [{'description': 'First exact source', 'intent': 'structural_improvement', 'comparison_refs': [{'ref': rows[3]['ref']}], 'requested_observations': []}, {'description': 'Second exact source', 'intent': 'evidence_acquisition', 'comparison_refs': [{'ref': rows[4]['ref']}], 'execution_parent_ref': rows[6]['ref'], 'requested_observations': [{'input_ref': rows[5]['ref']}]}]}]
    before = deepcopy(value)
    receipt = select(value)
    assert receipt and receipt['demoted_to_stubs'] > 0
    for index in (3, 4, 5, 6):
        assert value['task_context']['input_rows'][index] == rows[index]
        assert not value['task_context']['input_rows'][index].get('stub')
    assert value['task_context']['input_rows'][2].get('stub')
    assert [item['ref'] for item in value['task_context']['input_rows']] == [item['ref'] for item in rows]
    assert value['evidence'] == before['evidence']
    assert value['candidates'] == before['candidates']
    assert list(_visible_rows(value)) == list(_visible_rows(before))

@pytest.mark.parametrize('retained_binding', [False, True])
def test_goal_view_does_not_invent_dependencies_from_unavailable_source_feedback(retained_binding):
    from trex.goal_working_view import select
    from trex.tests.fixtures.goal_working_view import body, row
    rows = [row(index) for index in range(8)]
    value = body(rows)
    feedback = {'source_unavailable': 'Exact hypothesis revision missing'}
    if retained_binding:
        feedback.update(primary_comparison_ref=rows[4]['ref'], execution_parent_ref=rows[3]['ref'])
    value['candidates'] = [{'intent_contract': deepcopy(feedback)}]
    receipt = select(value)
    assert receipt and receipt['detailed'] == (4 if retained_binding else 2)
    if retained_binding:
        assert value['task_context']['input_rows'][3] == rows[3]
        assert value['task_context']['input_rows'][4] == rows[4]
    else:
        assert value['task_context']['input_rows'][3].get('stub')
    assert value['task_context']['input_rows'][5].get('stub')
    assert value['candidates'][0]['intent_contract'] == feedback

@pytest.mark.parametrize('form', ['full', 'compact', 'core'])
def test_supervisor_wire_keeps_all_exact_intents_using_raw_source_hashes(campaign, form):
    from trex import supervisor
    from trex.llm.context_packing import _candidates, _core_candidates, _core_hypotheses, _hypotheses
    (adapter, evidence, card, candidate) = compiled(campaign)
    later = replace(card, description='Later separate scientific question', intent='mechanism_test', requested_observations=[{'request_id': 'later-question', 'kind': 'af2_refold', 'protocol_id': 'canonical_af2_target_aligned', 'input_role': 'generated_descendants'}])
    candidate = replace(candidate, hypothesis_refs=[hypothesis_ref(card, archive_id=adapter.origin), hypothesis_ref(later, archive_id=adapter.origin)])
    raw_before = deepcopy(to_jsonable(candidate))
    value = json.loads(supervisor.build_user_prompt(evidence, [later, card], [candidate]))
    if form in {'compact', 'core'}:
        _candidates(value)
        _hypotheses(value)
    if form == 'core':
        _core_candidates(value)
        _core_hypotheses(value)
    contracts = value['candidates'][0]['intent_contract']
    assert isinstance(contracts, list) and len(contracts) == 2
    assert [item['intent'] for item in contracts] == [card.intent, later.intent]
    assert all(('source_unavailable' not in item for item in contracts))
    sources = {item['ref']['row_sha256']: item for item in value['hypotheses']}
    for source in (card, later):
        original_ref = hypothesis_ref(source, archive_id=adapter.origin)
        shown = sources[original_ref.row_sha256]
        assert shown['ref'] == original_ref.to_dict()
        assert shown['description'] == source.description
    assert to_jsonable(candidate) == raw_before

@pytest.mark.parametrize('form', ['full', 'core'])
def test_supervisor_wire_missing_source_keeps_unknown_and_actual_binding(campaign, form):
    from trex import supervisor
    from trex.llm.context_packing import _candidates, _core_candidates
    (_, evidence, card, candidate) = compiled(campaign)
    later = replace(card, description='This latest card cannot replace the missing original')
    value = json.loads(supervisor.build_user_prompt(evidence, [later], [candidate]))
    if form == 'core':
        _candidates(value)
        _core_candidates(value)
    contract = value['candidates'][0]['intent_contract']
    assert isinstance(contract, dict) and contract['source_unavailable']
    assert contract['execution_parent_ref'] == candidate.intent_contract['execution_parent_ref']
    assert contract['frozen_parent']['sha256'] == candidate.intent_contract['frozen_parent']['sha256']
    assert 'requested_observations' not in contract
