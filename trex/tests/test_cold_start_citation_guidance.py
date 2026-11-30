"""Copyable current-view citations, without selecting model evidence or repairing it."""
import copy
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from trex.evidence_refs import normalize_input_references
from trex.llm import planner_repair as repair_module
from trex.llm.context_packing import pack_request, request_bytes
from trex.prompt_resources import text
from trex.tests.fixtures.campaign_control import bridge, campaign


def cold_start():
    # Relevant field names and values from a failed provider response.
    return {'evidence': {'tick_id': 'multi001', 'state_label': 'low_evidence',
                         'strict_count': 0, 'run_su_count': 0}}


def rejected(reason='card[0]:evidence_refs_empty'):
    return repair_module.repair_context(
        SimpleNamespace(raw_text='{"cards":[{"evidence_refs":[]}]}'),
        [{'stage': 'schema', 'code': 'card_schema_invalid', 'reason': reason}],
        {'snapshot_id': 'old', 'reference_profile': 'full_refs'})


def test_common_and_modern_examples_name_existing_input_fields(monkeypatch):
    # One shared citation block (with the concrete field example and the cold-start
    # summary_ref) in every Planner prompt; the card skeleton carries no literal citation.
    from trex import campaign_contract
    block = text('campaign_contract.PLANNER_CITATION_RULES')
    assert 'evidence.run_su_count' in block and 'task_context.summary_ref' in block
    assert '"evidence_refs":[...]' in text('campaign_contract.PLANNER_OUTPUT_TEMPLATE')
    words = ' '.join(block.split())
    for profile in ('target_frame_campaign', 'structural_campaign'):
        monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', profile)
        assert words in ' '.join(campaign_contract.system_prompt('planner').split()), profile


def test_citation_errors_expose_copyable_paths_without_replacing_prior_output():
    body, repair = cold_start(), rejected()
    before_body, before_repair = copy.deepcopy(body), copy.deepcopy(repair)
    request = repair_module.pack_with_repair(body, 'system', repair)
    marker = '"copyable_evidence_ref_examples": '
    assert marker in request['system']
    examples = ['evidence.' + key for key in ('state_label', 'strict_count', 'run_su_count')]
    assert 'evidence.tick_id' not in request['system']  # an identifier is not a justification
    for example in examples:
        assert example in request['system']
        fixed, _, invalid = normalize_input_references(
            {'evidence_refs': [example]}, request['payload'], {'evidence', 'state_label', 'strict_count', 'run_su_count', 'tick_id'})
        assert not invalid and fixed['evidence_refs'] == [example]
    assert body == before_body and repair == before_repair
    assert request['payload'] == pack_request(body, 'system')['payload']
    assert request['receipt']['planner_schema_repair']['citation_examples_status'] == 'included'


def test_unresolved_tick_value_is_not_rewritten_or_accepted():
    body = cold_start()
    request = repair_module.pack_with_repair(body, 'system', rejected(
        "card[0]:unresolved_evidence_refs:['evidence.multi001']"))
    assert '"copyable_evidence_ref_examples": ' in request['system']
    model = {'evidence_refs': ['evidence.multi001'], 'comparison_refs': []}
    fixed, _, invalid = normalize_input_references(model, request['payload'], {'evidence', 'multi001'})
    assert invalid == ['evidence.multi001'] and fixed == model


def test_missing_fields_are_not_advertised():
    body = {'evidence': {'run_su_count': 0}}
    request = repair_module.pack_with_repair(body, 'system', rejected())
    assert '"copyable_evidence_ref_examples": ["evidence.run_su_count"]' in request['system']
    assert 'evidence.strict_count' not in request['system']
    assert 'evidence.state_label' not in request['system']
    assert 'evidence.tick_id' not in request['system']


def test_examples_come_from_packed_input_not_untransmitted_body(monkeypatch):
    packed_body = {'evidence': {'state_label': 'low_evidence'}}
    monkeypatch.setattr(repair_module, 'pack_request',
                        lambda body, system, **_: pack_request(packed_body, system))
    request = repair_module.pack_with_repair(cold_start(), 'system', rejected())
    assert '"copyable_evidence_ref_examples": ["evidence.state_label"]' in request['system']
    assert 'evidence.strict_count' not in request['system']
    assert json.loads(request['payload']) == packed_body


def test_unrelated_errors_do_not_add_citation_guidance():
    request = repair_module.pack_with_repair(cold_start(), 'system', rejected('Missing decision_question'))
    assert 'copyable_evidence_ref_examples' not in request['system']


@pytest.mark.parametrize('body', [{}, {'evidence': None}, {'evidence': []},
                                  {'evidence': {'other': 'unknown'}}])
def test_no_paths_are_invented_for_other_input_shapes(body):
    request = repair_module.pack_with_repair(body, 'system', rejected())
    assert 'copyable_evidence_ref_examples' not in request['system']


@pytest.mark.parametrize('citations,accepted', [([], False),
    (['evidence.multi001'], False), (['evidence.run_su_count'], True)])
def test_real_planner_keeps_citation_validation(campaign, monkeypatch, citations, accepted):
    from trex import planner
    from trex.tests.fixtures.campaign_control import card
    from trex.tests.fixtures.dependency_local_failure import modern_view
    from trex.tests.test_dependency_redecision import gated, final
    from trex.tests.fixtures.output_contract_v2 import response

    _, evidence = campaign
    evidence = gated(modern_view(evidence, monkeypatch))
    proposal = card(evidence)
    proposal['evidence_refs'] = citations
    obj = {**final(proposal), 'state_label': 'low_evidence', 'rationale': 'No strict successes have been measured yet.'}
    client = MagicMock()
    client.chat.return_value = response(obj)
    monkeypatch.setattr(planner, 'create_client', lambda *a, **k: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1, repair_context=rejected())
    assert bool(out.cards) == accepted
    assert client.chat.call_count == 1
    assert json.loads(out.raw_text) == obj
    assert 'copyable_evidence_ref_examples' in client.chat.call_args.kwargs['system']


def test_optional_examples_yield_to_original_rejected_quote(monkeypatch):
    body, repair = cold_start(), rejected()
    baseline = pack_request(body, 'system')
    original_appendix = text('llm.planner_repair.pack_with_repair.39') + json.dumps(
        repair, ensure_ascii=True, sort_keys=True)
    ceiling = request_bytes(baseline['system'] + original_appendix, baseline['payload'])
    monkeypatch.setattr(repair_module, 'pack_request',
        lambda value, system, **_: pack_request(value, system, max_bytes=ceiling))
    request = repair_module.pack_with_repair(body, 'system', repair)
    assert request['receipt']['planner_schema_repair']['status'] == 'included'
    assert 'copyable_evidence_ref_examples' not in request['system']
    assert request['receipt']['planner_schema_repair']['citation_examples_status'] == 'omitted_to_preserve_quote'
    assert request['payload'] == baseline['payload']
    assert request_bytes(request['system'], request['payload']) <= ceiling
