"""Registered BC2 tools survive the complete Planner path."""
from trex.tests.fixtures.campaign_control import campaign, bridge
from copy import deepcopy
import json
from types import SimpleNamespace
import pytest
from trex import planner
from trex.llm.base import LLMResponse
from trex.backend_extensions import clear_backend_adapter_cache
from trex.tests.fixtures.planner_parsing import _valid_card, _empty_evidence

@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setenv('TREX_DISABLE_ENTRYPOINT_BACKENDS', '1')
    monkeypatch.setenv('TREX_BACKEND_PLUGINS', 'trex_bindcraft2.adapter:create_adapter')
    monkeypatch.setenv('TREX_OFFICIAL_BINDER_DEFAULTS', '1')
    clear_backend_adapter_cache()
    yield
    clear_backend_adapter_cache()

def response(family='bindcraft2'):
    card = _valid_card()
    card['evidence_refs'] = ['EvidenceSummary']
    card['proposals'] = [{'method_family': family, 'config_delta': {'number_of_final_designs': 1}}]
    return {'abstain': False, 'confidence': 0.8, 'rationale': 'A diagnostic family probe', 'cards': [card]}

def test_registered_family_is_valid(registered):
    assert planner._validate_schema(response()) == (True, '')

def test_repair_preserves_registered_family(registered):
    payload = response()
    (repaired, _) = planner._repair_planner_schema_drift(payload, allowed_evidence_refs=None)
    assert repaired['cards'][0]['proposals'] == payload['cards'][0]['proposals']
    assert planner._validate_schema(repaired) == (True, '')

def test_unknown_family_still_rejected(registered):
    assert planner._validate_schema(response('not_registered')) == (False, 'card[0]:bad_family:not_registered')

def test_unregistered_plugin_is_rejected(registered, monkeypatch):
    monkeypatch.setenv('TREX_BACKEND_PLUGINS', '')
    clear_backend_adapter_cache()
    assert planner._validate_schema(response()) == (False, 'card[0]:bad_family:bindcraft2')

def test_full_planner_and_prepared_candidate_path_then_availability_filter(registered, monkeypatch, campaign):
    from dataclasses import replace
    from trex import campaign_contract
    from trex.identity import digest
    (adapter, evidence) = campaign
    context = deepcopy(evidence.task_context)
    context['capabilities'] = {'bindcraft2': {'executable': True, 'requires_parent_pdb': False, 'runtime_bucket_id': 'unit-native-binding', 'native_parameters': {'number_of_final_designs': {'type': 'integer', 'minimum': 1, 'maximum': 100}}}}
    context['context_sha256'] = digest({k: v for (k, v) in context.items() if k != 'context_sha256'})
    evidence = replace(evidence, task_context=context)
    payload = response()
    client = SimpleNamespace(chat=lambda *args, **kwargs: LLMResponse(text=json.dumps(deepcopy(payload)), usage={}))
    monkeypatch.setattr(planner, 'create_client', lambda *args, **kwargs: client)
    output = planner.call_planner(evidence, [], [], tick_id_int=1, available_families=['bindcraft2', 'structure_refilter'])
    assert output.valid and len(output.cards) == 1, output.fail_reason
    assert output.cards[0].proposals == payload['cards'][0]['proposals']
    candidates = campaign_contract.build_candidates(output.cards, evidence)
    assert len(candidates) == 1 and candidates[0].method_family == 'bindcraft2'
    assert candidates[0].config_delta == {'number_of_final_designs': 1}
    assert not hasattr(candidates[0], 'feasibility')
    from trex.execution import campaign_runtime as runtime
    unavailable = deepcopy(context['capabilities'])
    unavailable['bindcraft2'].update(executable=False, unavailable_reason='fixture backend unavailable')
    with monkeypatch.context() as changed:
        changed.setattr(runtime, 'capabilities', lambda _adapter: unavailable)
        unavailable_evidence = runtime.project_evidence(adapter, replace(evidence, task_context={}),
            actions=[], classified_results=[], spawning_actions={}, slots=1)
    filtered = planner.call_planner(unavailable_evidence, [], [], tick_id_int=2, available_families=['complexa_beam'])
    assert filtered.valid and len(filtered.cards) == 1
    assert filtered.cards[0].proposals == payload['cards'][0]['proposals']
    built, rejections = campaign_contract.build_with_rejections(filtered.cards, unavailable_evidence)
    assert built == [] and len(rejections) == 1
    assert rejections[0].code == 'method_unavailable'
