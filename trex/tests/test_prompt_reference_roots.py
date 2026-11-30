"""Citations resolve against data in the actual role input, including metadata."""
import json
from unittest.mock import Mock

import pytest

from trex import planner, supervisor
from trex.tests.fixtures.campaign_control import campaign, bridge, card as current_card
from trex.evidence_refs import normalize_input_references
from trex.llm.base import LLMResponse
from trex.tests.fixtures.planner_parsing import _valid_card
from trex.tests.fixtures.reference_call_paths import _supervisor_case
from trex.tests.fixtures.supervisor_duplicate_priority import _dec


def call(monkeypatch, campaign, role, refs):
    ev, h, c = _supervisor_case(campaign)
    obj = {'abstain': False, 'rationale': 'fixture'}
    if role == 'planner':
        card = current_card(ev)
        card['evidence_refs'] = refs
        obj['cards'] = [card]
    else:
        obj.update(mode_mixture={'exploit': 1., 'rescue': 0., 'explore': 0.},
                   candidate_decisions=[{**_dec(c.candidate_id, 'exploit', 1),
                                         'evidence_refs': refs}],actions=[])
    raw = json.dumps(obj)
    client = Mock()
    client.chat.return_value = LLMResponse(text=raw, usage={})
    monkeypatch.setattr(planner if role == 'planner' else supervisor, 'create_client',
                        lambda *a, **kw: client)
    result = (planner.call_planner(ev, [], [], tick_id_int=1) if role == 'planner'
              else supervisor.call_supervisor(ev, [h], [c]))
    assert result.raw_text == raw
    return result, client


@pytest.mark.parametrize('field', [
    'evidence', 'task_context', 'active_hypotheses',
])
@pytest.mark.parametrize('prefix', ['', 'EvidenceSummary.'])
def test_planner_resolves_unique_metadata_alias_and_rejects_ambiguous_wrapper_alias(monkeypatch, field, prefix, campaign):
    result, client = call(monkeypatch, campaign, 'planner', [prefix + field])
    assert client.chat.call_count == 1
    if prefix and field in {"evidence", "active_hypotheses"}:
        # These wrapper names also occur nested in the supplied data. An
        # EvidenceSummary alias must never guess among multiple matching paths.
        assert not result.valid and "unresolved_input_evidence_refs" in result.fail_reason
    else:
        assert result.valid, result.fail_reason
        assert result.cards[0].evidence_refs == [field]


@pytest.mark.parametrize('prefix', ['', 'input:'])
@pytest.mark.parametrize('role', ['planner', 'supervisor'])
def test_every_actual_data_path_survives_the_full_role_validator(monkeypatch, role, prefix, campaign):
    ev, h, c = _supervisor_case(campaign)
    prompt = (planner.build_user_prompt(ev, [], []) if role == 'planner'
              else supervisor.build_user_prompt(ev, [h], [c]))
    from trex.llm.context_packing import pack_request
    system = (planner.planner_system_prompt(campaign_context=ev.task_context) if role == 'planner'
              else supervisor.supervisor_system_prompt(campaign_context=ev.task_context))
    payload = json.loads(pack_request(json.loads(prompt), system, role=role)['validation_payload'])
    payload.pop('instructions', None)
    refs = []
    def visit(value, path=''):
        if path:
            refs.append(path)
        if isinstance(value, dict):
            for key, child in value.items():
                visit(child, f'{path}.{key}' if path else key)
        elif isinstance(value, list):
            for i, child in enumerate(value):
                visit(child, f'{path}[{i}]')
    visit(payload)
    result, client = call(monkeypatch, campaign, role, [prefix + ref for ref in refs])
    assert result.valid, result.fail_reason
    assert client.chat.call_count == 1
    item = result.cards[0] if role == 'planner' else result.candidate_decisions[0]
    assert item.evidence_refs == refs


@pytest.mark.parametrize('ref', [
    'input:evidence.missing', 'input:task_context.input_rows[1]',
    'input:input:evidence.axis_stats', 'input:axis_stats', 'input:instructions',
])
def test_input_navigation_prefix_requires_exact_supplied_data_path(ref):
    payload = {'evidence': {'axis_stats': None}, 'task_context': {'input_rows': [{}]},
               'instructions': 'not scientific data'}
    _, repairs, invalid = normalize_input_references(
        {'evidence_refs': [ref]}, json.dumps(payload), {'evidence', 'task_context'})
    assert invalid == [ref] and not repairs


@pytest.mark.parametrize('value', [None, False, 0, {'status': 'unknown'}])
def test_input_navigation_preserves_unknown_zero_and_unmodified_scientific_text(value):
    ref = 'input:evidence.axis_stats'
    payload = {'evidence': {'axis_stats': value}}
    response = {'evidence_refs': [ref], 'claim': 'Keep input:evidence.axis_stats literal here',
                'comparison_refs': [{'local_id': 'input:evidence.axis_stats'}]}
    fixed, repairs, invalid = normalize_input_references(response, json.dumps(payload), {'evidence'})
    assert not invalid and fixed['evidence_refs'] == ['evidence.axis_stats']
    assert fixed['claim'] == response['claim'] and fixed['comparison_refs'] == response['comparison_refs']
    assert response['evidence_refs'] == [ref]
    assert repairs == [{'from': ref, 'to': 'evidence.axis_stats', 'kind': 'verified_input_navigation_path'}]


@pytest.mark.parametrize('value', [None, 0, {'roots': {'count': 5}}])
def test_navigation_prefix_keeps_existing_unique_block_root_repair(value):
    payload = {'evidence': {}, 'task_context': {'supply_signals': value}}
    ref = 'input:evidence.supply_signals'
    original = {'evidence_refs': [ref], 'claim': ref}
    fixed, repairs, invalid = normalize_input_references(original, json.dumps(payload), set(payload))
    plain, _, plain_invalid = normalize_input_references(
        {'evidence_refs': ['evidence.supply_signals']}, json.dumps(payload), set(payload))
    assert not invalid and not plain_invalid
    assert fixed['evidence_refs'] == plain['evidence_refs'] == ['task_context.supply_signals']
    assert fixed['claim'] == original['claim'] and original['evidence_refs'] == [ref]
    assert repairs[0]['from'] == ref


@pytest.mark.parametrize('payload', [
    {'evidence': {}, 'task_context': {}},
    {'evidence': {}, 'task_context': {'supply_signals': {}}, 'other': {'supply_signals': {}}},
    {'evidence': {'supply_signals': {}}, 'task_context': {'supply_signals': {'invented': 1}}},
])
def test_prefixed_root_repair_never_invents_or_selects_ambiguous_evidence(payload):
    ref = 'input:evidence.supply_signals' + ('.invented' if 'supply_signals' in payload['evidence'] else '')
    _, repairs, invalid = normalize_input_references({'evidence_refs': [ref]}, json.dumps(payload), set(payload))
    assert invalid == [ref] and not repairs


@pytest.mark.parametrize('ref', [
    'EvidenceSummary.family_role_table.nonexistent',
    'family_role_table.nonexistent', 'EvidenceSummary.nonexistent',
    'family_role_table.nonexistent-field',
    'EvidenceSummary.family_role_table.nonexistent-field',
])
def test_nonexistent_metadata_is_rejected(monkeypatch, ref, campaign):
    result, _ = call(monkeypatch, campaign, 'planner', [ref])
    # The only card is rejected, so the whole reply is rejected and names the bad reference.
    assert not result.valid and not result.cards
    assert ref in result.fail_reason and ('unresolved_input_evidence_refs' in result.fail_reason
                                          or 'unknown_evidence_refs' in result.fail_reason), result.fail_reason


def test_ambiguous_metadata_alias_is_not_guessed():
    ref = 'EvidenceSummary.family_role_table'
    payload = {'evidence': {}, 'family_role_table': {},
               'selector_context': {'family_role_table': {}}}
    _, repairs, invalid = normalize_input_references(
        {'evidence_refs': [ref]}, json.dumps(payload), set(payload))
    assert invalid == [ref] and not repairs


@pytest.mark.parametrize('ref', ['evidence.missing', 'candidates[99].missing'])
def test_nonexistent_absolute_input_path_cannot_borrow_another_root(ref):
    payload = {'evidence': {}, 'candidates': [], 'selector_context': {
        'evidence': {'missing': 1}, 'candidates': [{'missing': 1}] * 100}}
    _, repairs, invalid = normalize_input_references(
        {'evidence_refs': [ref]}, json.dumps(payload), set(payload))
    assert invalid == [ref] and not repairs


@pytest.mark.parametrize('ref', ['evidence.missing-field', 'candidates[99].missing-field'])
def test_nonidentifier_field_does_not_bypass_absolute_path_validation(ref):
    payload = {'evidence': {}, 'candidates': []}
    _, repairs, invalid = normalize_input_references(
        {'evidence_refs': [ref]}, json.dumps(payload), set(payload))
    assert invalid == [ref] and not repairs


@pytest.mark.parametrize('root', ['hypotheses', 'active_hypotheses'])
@pytest.mark.parametrize('exists', [True, False])
def test_hypothesis_alias_with_nonidentifier_id_is_checked(exists, root):
    ref = 'hypotheses.h-real' if exists else 'hypotheses.h-missing'
    payload = {root: [{'hypothesis_id': 'h-real'}]}
    fixed, repairs, invalid = normalize_input_references(
        {'evidence_refs': [ref]}, json.dumps(payload), {'hypotheses', 'h-real'})
    assert invalid == ([] if exists else [ref])
    if exists:
        assert fixed['evidence_refs'] == ['h-real'] and repairs


@pytest.mark.parametrize('exists', [True, False])
def test_candidate_alias_with_nonidentifier_id_is_checked(exists):
    ref = 'c-real.score' if exists else 'c-real.missing-field'
    payload = {'candidates': [{'candidate_id': 'c-real', 'score': 1}]}
    fixed, repairs, invalid = normalize_input_references(
        {'evidence_refs': [ref]}, json.dumps(payload), {'candidates', 'c-real'})
    assert invalid == ([] if exists else [ref])
    if exists:
        assert fixed['evidence_refs'] == ['candidates[0].score'] and repairs


@pytest.mark.parametrize('ref', ['EvidenceSummary[missing]', 'hypotheses[missing]'])
def test_virtual_object_alias_cannot_bypass_path_validation(ref):
    payload = {'evidence': {}, 'active_hypotheses': []}
    _, repairs, invalid = normalize_input_references(
        {'evidence_refs': [ref]}, json.dumps(payload), {'evidence', 'hypotheses'})
    assert invalid == [ref] and not repairs
