"""Live profile policy is current; historical evidence/spec records stay intact."""
import pytest

from trex import campaign_contract, planner, supervisor
from trex.execution import campaign_runtime as runtime
from trex.tests.fixtures.campaign_control import campaign
from trex.tests.fixtures.tranche_controller import bridge
from trex.tests.fixtures.target_neutral_campaign import target_campaign

FAMILY = 'proton_pottsmpnn_redesign'
REMOVED = ('separately qualified PH-P1 parent', 'Compare lambda > 0 with its matched',
           'Matched Proton blocks require every distinct comparison key', 'Unqualified methods cannot execute')


@pytest.mark.parametrize('role', ['planner', 'supervisor'])
@pytest.mark.parametrize('size', [8, 16])
@pytest.mark.parametrize('limits', [None, {'plddt_min': 82., 'ipae_max_A': 9., 'binder_ca_rmsd_max_A': 2.}])
def test_target_frame_current_default_and_configured_floor_reach_both_roles(monkeypatch, role, size, limits):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    context = {'goal': {'secondary_goals': [{'id': 'condition', 'description': 'Compare declared conditions.', 'tools': [FAMILY]}]}, 'capabilities': {FAMILY: {'parent_criteria': limits, 'operator_id': 'proton_independent_v1',
        'executable': True}}, 'evaluation_state': {'evaluation_tranche_size': size}}
    prompt = campaign_contract.system_prompt(role, campaign_context=context)
    p, i, r = (90, 7, 1.5) if limits is None else (82, 9, 2)
    assert f'floor: pLDDT >= {p}, iPAE <= {i} A,' in prompt
    assert f'binder CA RMSD < {r} A' in prompt
    assert 'A matched lambda-zero control is optional.' in prompt
    assert all(phrase not in prompt for phrase in REMOVED)
    assert f'admits up to {size} unique sequences' in prompt
    builder = planner.planner_system_prompt if role == 'planner' else supervisor.supervisor_system_prompt
    assert f'floor: pLDDT >= {p}, iPAE <= {i} A,' in builder(campaign_context=context)


@pytest.mark.parametrize('role', ['planner', 'supervisor'])
@pytest.mark.parametrize('context', [None, {}, {'capabilities': {}},
    {'goal': {'execution_scope': {'post_only_methods': [FAMILY]}}, 'capabilities': {}}])
def test_target_frame_no_context_or_unconfigured_tool_never_restores_old_gate(monkeypatch, role, context):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    prompt = campaign_contract.system_prompt(role, campaign_context=context)
    assert all(phrase not in prompt for phrase in REMOVED)
    assert 'Only methods marked executable can execute.' in prompt




def test_parent_floor_does_not_follow_custom_canonical_strict_policy(monkeypatch):
    from trex.evaluation_policy import resolve
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    policy = resolve('canonical_af2_target_aligned', {'pLDDT': 85., 'iPAE': 8./31, 'binder_scRMSD': 2.})
    for role in ('planner', 'supervisor'):
        prompt = campaign_contract.system_prompt(role, campaign_context={'resolved_evaluation_policy': policy.document(), 'goal': {'secondary_goals': [{'id': 'condition', 'description': 'Compare declared conditions.', 'tools': [FAMILY]}]}})
        assert 'default candidate-level structural success: pLDDT >= 85,' in prompt
        assert 'floor: pLDDT >= 90, iPAE <= 7 A,' in prompt
        assert 'binder CA RMSD < 1.5 A' in prompt


@pytest.mark.parametrize('role', ['planner', 'supervisor'])
def test_structural_profile_keeps_target_neutral_text(target_campaign, role):
    target_campaign(goals=[{'id': 'pH', 'description': 'pH selectivity'}])
    prompt = campaign_contract.system_prompt(role)
    assert all(phrase not in prompt for phrase in REMOVED)
    assert 'PH-P1' not in prompt
    assert 'ph_pilot' not in campaign_contract.specification()
