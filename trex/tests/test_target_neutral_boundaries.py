"""Contracts at the existing boundaries; CPU fixtures do not qualify tools/models."""
import copy

import pytest

from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa:F401
from trex.tests.fixtures.binder_aligned_report import report  # noqa:F401
from trex.tests.fixtures.campaign_control import campaign, bridge  # noqa:F401


def test_metric_identity_includes_generic_binder_alignment(report):
    from trex.execution.tranche_controller import evaluator_profile
    legacy = copy.deepcopy(report)
    legacy['observation_profile'] = 'canonical_af2_target_aligned'
    neutral = copy.deepcopy(report)
    neutral['observation_profile'] = 'canonical_af2_binder_aligned'
    assert evaluator_profile(legacy) != evaluator_profile(neutral)


@pytest.mark.parametrize('field,value', [
    ('scope', 'different_assembly'), ('target_chains', ['X']),
    ('sequence_sha256', '0'*64), ('mapping_sha256', '0'*64),
])
def test_optional_tool_scope_drift_blocks_visibility_and_dispatch(campaign,tmp_path,monkeypatch,field,value):
    from trex.observations import protocols
    from trex.tests.fixtures.observations_request_lifecycle import qualify, R_ID, campaign_agnostic
    from trex.campaign_contract import observation_protocol_view
    adapter, _ = campaign
    campaign_agnostic(monkeypatch)
    monkeypatch.setattr(protocols,'_adapter_registered',lambda family: True)
    config = {**qualify(adapter,tmp_path,R_ID), 'attempt_cap_s':600}
    adapter.config['campaign']['observation_protocols'][R_ID] = config
    assert protocols.entry(adapter,R_ID,config)['executable']
    adapter.target_profile = {**adapter.target_profile,field:value}
    entry = protocols.entry(adapter,R_ID,config)
    assert not entry['qualified'] and not entry['executable']
    assert 'target_profile_sha256 mismatch' in entry['unavailable_reason']
    table = observation_protocol_view({'observation_protocols':{R_ID:entry}})
    assert set(table) == {R_ID} and table[R_ID]['executable'] is False
    assert 'target_profile_sha256 mismatch' in table[R_ID]['unavailable_reason']
    with pytest.raises(protocols.ProtocolUnavailable,match='unqualified'):
        protocols.require_executable(adapter,R_ID,'complex_prediction')


def test_optional_metric_scope_drift_is_not_goal_permission(campaign,tmp_path,monkeypatch):
    from trex.observations import protocols
    from trex.tests.fixtures.observations_request_lifecycle import qualify, R_ID
    adapter,_=campaign
    monkeypatch.setattr(protocols,'_adapter_registered',lambda family: True)
    config={**qualify(adapter,tmp_path,R_ID),'attempt_cap_s':600}
    adapter.evaluator={**adapter.evaluator,'settings_sha256':'0'*64}
    entry=protocols.entry(adapter,R_ID,config)
    assert not entry['executable']
    assert 'evaluator_profile_sha256 mismatch' in entry['unavailable_reason']


@pytest.mark.parametrize('role',['planner','supervisor'])
def test_general_instructions_preserved_without_species_rules(target_campaign,role):
    from trex import campaign_contract
    target_campaign()
    generic=campaign_contract.system_prompt(role)
    from trex.prompt_resources import text
    for key in ('evidence.labels', 'evidence.presentation'):
        assert text(key) in generic
    assert campaign_contract.decision_guidance() in generic
    for forbidden in ('all three chains are always','pH7.4 ON','two C3 images'):
        assert forbidden not in generic


def test_actual_capability_resolver_accepts_common_profile_but_requires_receipts(bridge,target_campaign,tmp_path):
    from trex.execution.campaign_runtime import capabilities
    from trex.methods.resolve import resolve_campaign, MethodAllowlistError
    from trex.methods.registry import MethodRegistry
    from trex.tests.fixtures.methods_registry_and_resolver import write_receipt
    adapter,_,_=bridge
    target_campaign(adapter.target.target_id)
    family='proteinmpnn_redesign'
    adapter.config['campaign']={'capabilities':{family:write_receipt(
        tmp_path,family,adapter.target_profile,adapter.evaluator)}}
    current=capabilities(adapter)
    assert current and all(c['executable'] for c in current.values())
    resolved=resolve_campaign(adapter)
    assert resolved.allowlist==frozenset(MethodRegistry.discover().specs)
    adapter.config['campaign']['capabilities'][family]['qualification_sha256']='0'*64
    assert not resolve_campaign(adapter).methods[family].snapshot_entry()['executable']
    adapter.config['campaign']['capabilities']['not_registered']={
        'qualification_receipt':'/missing','qualification_sha256':'0'*64}
    with pytest.raises(MethodAllowlistError,match='outside'):
        resolve_campaign(adapter)
