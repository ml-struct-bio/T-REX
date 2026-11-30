"""Existing schema, better bounded feedback; no model choices or retries added."""
import copy
import json
from unittest.mock import MagicMock
import pytest
from trex import campaign_contract, planner
from trex.tests.fixtures.campaign_control import bridge, campaign, card

def response(card_value):
    return {'abstain': False, 'confidence': 0.7, 'cards': [card_value], 'rationale': 'initial exploration'}

def initial_card(evidence):
    value = card(evidence)
    value.update(comparison_refs={}, evidence_refs=[])
    return value

def test_two_observed_defects_in_one_existing_repair_message(campaign):
    (_, evidence) = campaign
    obj = response(initial_card(evidence))
    before = copy.deepcopy(obj)
    first = planner._validate_schema(obj, allowed_evidence_refs={'evidence'})
    (ok, why) = planner._validate_schema_with_feedback(obj, allowed_evidence_refs={'evidence'})
    assert not ok and first == (False, 'card[0]:intent:comparison_refs must be a list')
    assert why == first[1] + '; also:evidence_refs_empty'
    assert obj == before

def test_retry_fixing_only_one_defect_remains_rejected(campaign):
    (_, evidence) = campaign
    value = initial_card(evidence)
    value['comparison_refs'] = []
    obj = response(value)
    assert planner._validate_schema_with_feedback(obj) == planner._validate_schema(obj)
    assert planner._validate_schema(obj) == (False, 'card[0]:evidence_refs_empty')
    value['evidence_refs'] = ['evidence']
    assert planner._validate_schema_with_feedback(obj, allowed_evidence_refs={'evidence'}) == (True, '')

def test_independent_missing_fields_reported_without_filling_any(campaign):
    (_, evidence) = campaign
    value = initial_card(evidence)
    del value['description'], value['proposals']
    obj = response(value)
    before = copy.deepcopy(obj)
    (ok, why) = planner._validate_schema_with_feedback(obj)
    assert not ok
    assert 'missing:description' in why and 'missing:proposals' in why and ('evidence_refs_empty' in why)
    assert obj == before

@pytest.mark.parametrize('refs', [None, 7, {}, [7], ['missing_input']])
def test_bad_reference_types_or_unknown_paths_do_not_escape(campaign, refs):
    (_, evidence) = campaign
    value = initial_card(evidence)
    value['evidence_refs'] = refs
    obj = response(value)
    before = copy.deepcopy(obj)
    (ok, why) = planner._validate_schema_with_feedback(obj, allowed_evidence_refs={'evidence'})
    assert not ok and why.startswith('card[0]:intent:')
    assert obj == before

def test_valid_sibling_and_original_indices_preserved(campaign):
    (_, evidence) = campaign
    (good, bad) = (card(evidence), initial_card(evidence))
    obj = {**response(good), 'cards': [good, bad]}
    before = copy.deepcopy(obj)
    (kept, rejected) = campaign_contract.isolate_cards(obj, lambda item: planner._validate_schema_with_feedback(item, allowed_evidence_refs={'evidence'}))
    assert kept['cards'] == [good] and len(rejected) == 1
    assert rejected[0]['index'] == 1 and rejected[0]['reason'].startswith('card[1]:intent:')
    assert 'evidence_refs_empty' in rejected[0]['reason'] and 'card[0]' not in rejected[0]['reason']
    assert rejected[0]['card_sha256'] == campaign_contract.digest(bad)
    assert obj == before

def test_batch_observation_feedback_distinguishes_result_and_preserves_sibling(campaign):
    from trex.decision_context import bounded_text

    _, evidence = campaign
    good = card(evidence)
    bad = copy.deepcopy(good)
    observation = bad['requested_observations'][0]
    del observation['input_role']
    ref = good['comparison_refs'][0]['ref']
    observation['input_ref'] = {'archive_id': ref['archive_id'], 'kind': 'batch', 'local_id': 'candidate_1'}
    reply = {**response(bad), 'cards': [bad, good]}
    kept, rejected = campaign_contract.isolate_cards(reply, planner._validate_schema_with_feedback)
    assert kept['cards'] == [good]
    assert len(rejected) == 1 and rejected[0]['index'] == 0
    reason = rejected[0]['reason']
    assert reason == 'card[0]:intent:obs[0]: batch is not a result. Copy the shown result ref for an existing output.'
    assert bounded_text(reason, 120) == reason

    observation['input_ref'] = {k: v for k, v in ref.items() if k != 'row_sha256'}
    assert "missing ['row_sha256']" in planner._validate_schema(response(bad))[1]
    observation['input_ref'] = ref
    assert planner._validate_schema(response(bad)) == (True, '')

@pytest.mark.parametrize('obj', [None, {}, {'cards': 5}, {'cards': [None]}, {'cards': []}])
def test_top_level_failure_stays_unchanged(obj):
    assert planner._validate_schema_with_feedback(obj) == planner._validate_schema(obj)

def test_diagnostic_failure_cannot_discard_valid_sibling(campaign, monkeypatch):
    (_, evidence) = campaign
    obj = response(initial_card(evidence))
    original = planner._validate_schema(obj)
    monkeypatch.setattr(planner, '_card_header_errors', lambda *a: (_ for _ in ()).throw(TypeError('diagnostic')))
    assert planner._validate_schema_with_feedback(obj) == original

def test_real_planner_records_both_errors_without_extra_call(campaign, monkeypatch):
    from trex.tests.fixtures.dependency_local_failure import modern_view
    from trex.tests.test_dependency_redecision import gated, final
    from trex.tests.fixtures.output_contract_v2 import response as provider_response
    (_, evidence) = campaign
    evidence = gated(modern_view(evidence, monkeypatch))
    (good, bad) = (card(evidence), initial_card(evidence))
    obj = final(good)
    obj['cards'].append(bad)
    before = copy.deepcopy(obj)
    client = MagicMock()
    client.chat.return_value = provider_response(obj)
    monkeypatch.setattr(planner, 'create_client', lambda *a, **k: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert out.valid and len(out.cards) == 1
    assert client.chat.call_count == 1 and json.loads(out.raw_text) == before
    rejection = out.usage['card_rejections'][0]
    assert rejection['index'] == 1
    assert 'comparison_refs must be a list' in rejection['reason']
    assert 'evidence_refs_empty' in rejection['reason']
