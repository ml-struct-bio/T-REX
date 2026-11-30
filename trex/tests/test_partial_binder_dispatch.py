"""A bounded smoke can start native binder work without promising completion."""
from pathlib import Path
import pytest
from trex.campaign.execution_policy import ExecutionConfig
from trex.tests.fixtures.campaign_control import campaign, bridge  # pytest fixture dependencies

def test_partial_binder_policy_is_explicit_and_serialized():
    base = {"tranche_config_path": str(Path(__file__).resolve().parents[2] / "config/campaigns/structural.template.json")}
    assert ExecutionConfig.parse(base).allow_partial_binder_dispatch is False
    policy = ExecutionConfig.parse({**base, 'allow_partial_binder_dispatch': True})
    assert policy.environment()['TREX_ALLOW_PARTIAL_BINDER_DISPATCH'] == '1'
    with pytest.raises(ValueError):
        ExecutionConfig.parse({**base, 'allow_partial_binder_dispatch': 'true'})

def test_partial_binder_policy_survives_yaml_resolution(tmp_path):
    from trex.tests.fixtures.campaign_interface import _campaign_file
    from trex.campaign.config import load_campaign
    path = _campaign_file(tmp_path, families=['complexa_beam'], extra={'execution': {'tranche_config_path': str(Path(__file__).resolve().parents[2] / "config/campaigns/structural.template.json"), 'allow_partial_binder_dispatch': True}})
    campaign = load_campaign(path)
    assert campaign.as_dict()['execution']['allow_partial_binder_dispatch'] is True
    assert campaign.environment()['TREX_ALLOW_PARTIAL_BINDER_DISPATCH'] == '1'


@pytest.mark.parametrize('family', ['proteinmpnn_redesign', 'complexa_beam'])
def test_partial_dispatch_cannot_bypass_current_backend_availability(campaign, monkeypatch, family):
    from copy import deepcopy
    from dataclasses import replace
    from trex import campaign_contract, planner
    from trex.identity import digest
    from trex.tests.fixtures.campaign_control import card
    monkeypatch.setenv('TREX_ALLOW_PARTIAL_BINDER_DISPATCH', '1')
    _, evidence = campaign
    context = deepcopy(evidence.task_context)
    if family in context['capabilities']:
        context['capabilities'][family]['executable'] = False
    context['context_sha256'] = digest({k:v for k,v in context.items() if k != 'context_sha256'})
    evidence = replace(evidence, task_context=context)
    value = card(evidence)
    value['requested_observations'] = []  # Original isolated generator-availability scenario.
    value['intent'] = 'structural_improvement'  # Existing current-card default, with no observation request.
    value['proposals'] = [{'method_family':family, 'config_delta':{}}]
    hypothesis = planner._materialize_cards({'cards':[value]},target_id=evidence.target_id,tick_id=1)[0]
    built, rejected = campaign_contract.build_with_rejections([hypothesis], evidence)
    assert built == [] and len(rejected) == 1
    assert rejected[0].code == 'method_unavailable'
    assert rejected[0].details['method_family'] == family
