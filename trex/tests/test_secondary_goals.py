"""Goal transport/measurement boundaries, not a GLP1R design qualification."""
import hashlib
import json
from pathlib import Path

import pytest

pass

from trex.campaign_objective import PROFILE, secondary_goals, diagnostic_groups
from trex.target_context import load_context, prompt_view
from trex.tests.fixtures.su_primary_goal import goal  # noqa: F401


def endpoint(identity='activation', description='Confirmed activation of human GLP1R', **extra):
    return {'id': identity, 'description': description, **extra}


@pytest.mark.parametrize('goals', [[], [endpoint()],
    [endpoint('affinity', 'Affinity against human GLP1R on the declared assay construct'), endpoint()]])
@pytest.mark.parametrize('role', ['planner', 'supervisor'])
def test_final_roles_use_selected_endpoints_and_matching_background(goal, monkeypatch, goals, role):
    from trex.tests.fixtures.decision_context_self_describing_view import _final_requests
    data = json.loads(goal[0].read_text())
    data['objectives']['secondary_goals'] = goals
    data['claims'].append({'id': 'old_ph_goal', 'scope': 'official_specification',
                          'source_ids': ['fixture'], 'text': 'A reference fact relevant beyond the pH endpoint',
                          'goal_ids': ['ph_selectivity']})
    goal[0].write_text(json.dumps(data))
    monkeypatch.setenv('TREX_TARGET_CONTEXT_SHA256', hashlib.sha256(goal[0].read_bytes()).hexdigest())
    requests, _ = _final_requests(monkeypatch)
    body = json.loads(requests[role]['validation_payload'])
    assert body['task_context']['goal']['secondary_goals'] == goals
    assert body['task_context']['goal']['experimental_endpoints'] == 'unmeasured'
    assert body['task_context']['goal']['profile'] == (PROFILE)
    assert 'secondary_guidance' not in body['task_context']['goal']
    view = prompt_view(data, 'fixture')
    assert 'panel_review' not in view['objectives']
    assert 'secondary_goals' not in view['objectives']  # rendered once in task_context.goal
    assert 'old_ph_goal' not in {claim['id'] for claim in view['claims']}
    assert view['claims'] == [claim for claim in data['claims'] if not claim.get('goal_ids')]
    assert 'goal_claim_coverage' not in view
    assert all('goal_ids' not in claim for claim in view['claims'])
    assert 'functional assay endpoint' in requests[role]['system']


def test_activation_is_not_inferred_from_affinity_or_structural_success():
    goals = [endpoint('affinity', 'Affinity'), endpoint()]
    groups = diagnostic_groups({'objectives': {'secondary_goals': goals}})
    assert groups == set()


@pytest.mark.parametrize('groups', [[], ['ph_geometry'], ['mouse_conservation'], ['ph_geometry', 'mouse_conservation']])
def test_geometry_computation_follows_explicit_group_selection(tmp_path, groups):
    from trex.tests.fixtures.target_diagnostics_multichain import _context, _complex
    from trex.target_diagnostics import geometry
    context = _context(tmp_path)
    context['objectives'] = {'allocation': {'profile': PROFILE},
        'secondary_goals': [endpoint('test')] if groups else []}
    context.setdefault('diagnostics', {})['enabled_groups'] = groups
    _, metrics, detail = geometry(_complex(tmp_path / 'pose.pdb'), context)
    assert metrics['heavy_atom_pairs_5A'] > 0
    assert 'interchain_clash_pairs_below_2A' in metrics
    assert ('h27_min_binder_distance_A' in metrics) == ('ph_geometry' in groups)
    assert ('binder_interface_his_count' in metrics) == ('ph_geometry' in groups)
    assert ('histidine_protonation_assumptions' in detail) == ('ph_geometry' in groups)
    assert ('human_mouse_interface_identity' in metrics) == ('mouse_conservation' in groups)


@pytest.mark.parametrize('value', [None, {}, [endpoint(), endpoint()],
    [endpoint(required_for_biological_success=1)], [endpoint(required_evidence='')],
    [{**endpoint(), 'satisfied': True}]])
def test_invalid_or_self_certifying_configuration_is_rejected(value):
    with pytest.raises(ValueError):
        secondary_goals({'objectives': {'secondary_goals': value}})


def test_explicit_endpoint_updates_remain_hash_bound(goal, monkeypatch):
    from trex.campaign_objective import configured
    data = json.loads(goal[0].read_text())
    data['objectives']['secondary_goals'] = [endpoint()]
    goal[0].write_text(json.dumps(data))
    with pytest.raises(ValueError, match='changed'):
        configured()
