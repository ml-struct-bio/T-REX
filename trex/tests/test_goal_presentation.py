"""Goal view preserves evidence; tests do not grade a compulsory scientific action."""
from copy import deepcopy
import json
from unittest.mock import patch
import pytest
from trex import goal_presentation as goal, decision_dependencies as dep
from trex.context_profiles import GOAL_CONTEXT, resolve_preset, configured_profile
from trex.llm import context_packing as packing
from trex.tests.fixtures.diagnostic_view import make_body
from trex.tests.fixtures.campaign_control import bridge, campaign
from trex.tests import test_dependency_redecision as redecision

from trex.tests.fixtures.goal_presentation import sample  # noqa: F401


def test_exact_roundtrip_middle_success_pending_failure_missing_and_unknown_fields():
    body = sample()
    source = deepcopy(body)
    assert len(goal.compact(body)) == 2
    assert len(json.dumps(body)) < len(json.dumps(source))
    goal.expand(body)
    body['task_context'].pop('goal_table_legend')
    assert json.dumps(body, sort_keys=True) == json.dumps(source, sort_keys=True)

def test_common_does_not_equate_false_zero_or_invent_missing_fields():
    body = sample()
    goal.compact(body)
    table = body['evidence']['route_values']['items']
    assert 'typed' not in table['common']
    goal.expand(body)
    values = body['evidence']['route_values']['items']
    assert values[0]['typed'] is False and type(values[1]['typed']) is int
    assert values[2]['typed'] is None and 'typed' not in values[3]

def test_existing_windows_field_and_raw_lookups_never_reinterpreted():
    body = sample()
    item = body['task_context']['lineage_return_summaries']['items']['root0']
    item['windows'] = {'format': goal.PROFILE, 'opaque': 'source field'}
    body['context_expansions'] = [{'row': {'format': goal.PROFILE, 'opaque': 'raw record'}}]
    source = deepcopy(body)
    goal.compact(body)
    goal.expand(body)
    body['task_context'].pop('goal_table_legend')
    assert body == source

@pytest.mark.parametrize('profile', ['legacy', 'compact', 'shared_evidence'])
def test_prior_profiles_are_unchanged(profile):
    body = sample()
    body['task_context']['context_efficiency_profile'] = profile
    before = deepcopy(body)
    assert goal.compact(body) == []
    goal.expand(body)
    assert body == before

@pytest.mark.parametrize('role', ['planner', 'supervisor'])
@pytest.mark.parametrize('ceiling', [270000, 2000000])
def test_actual_wire_reconstruction_preserves_role_dependency_facts(role, ceiling, monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    (context, body, system) = make_body(role)
    body['task_context']['context_efficiency_profile'] = GOAL_CONTEXT
    body['task_context']['reference_profile'] = 'full_refs'
    example = sample()
    body['task_context']['lineage_return_summaries'] = example['task_context']['lineage_return_summaries']
    body['evidence']['route_values'] = example['evidence']['route_values']
    before = deepcopy(body)
    with patch.object(goal, 'compact', return_value=[]):
        baseline = packing.pack_request(body, system, max_bytes=ceiling)
    candidate = packing.pack_request(body, system, max_bytes=ceiling)
    (old, new) = (json.loads(x['validation_payload']) for x in (baseline, candidate))
    assert body == before
    assert new['evidence'] == old['evidence']
    assert new['task_context']['lineage_return_summaries'] == old['task_context']['lineage_return_summaries']
    assert list(dep._visible_rows(new)) == list(dep._visible_rows(old))
    assert candidate['system'] == baseline['system']
    assert candidate['evidence_exposure']['inventory_valid']
    assert candidate['receipt'].get('goal_returns_tables')
    assert candidate['receipt']['request_bytes'] <= baseline['receipt']['request_bytes']
    assert candidate['receipt']['request_bytes'] == packing.request_bytes(candidate['system'], candidate['payload'])

def test_preset_retains_all_v2_guards_and_independent_baseline():
    chosen = resolve_preset({'context_preset': 'goals'})
    assert configured_profile({'campaign': chosen}) == GOAL_CONTEXT
    assert dep.enabled({'context_efficiency_profile': GOAL_CONTEXT})
    assert chosen['reference_profile'] == 'full_refs' and chosen['assessment_profile'] == 'legacy'
    assert resolve_preset({'context_preset': 'core'})['context_profile'] == 'shared_evidence'

def test_planner_missing_evidence_still_requires_fresh_choice(campaign, monkeypatch):
    monkeypatch.setattr(redecision, 'SHARED_EVIDENCE', GOAL_CONTEXT)
    redecision.test_planner_reconsiders_partial_history_then_builds_new_choice(campaign, monkeypatch)

def test_supervisor_missing_evidence_still_requires_fresh_allocation(campaign, monkeypatch):
    monkeypatch.setattr(redecision, 'SHARED_EVIDENCE', GOAL_CONTEXT)
    redecision.test_supervisor_has_own_evidence_and_fresh_allocation_response(campaign, monkeypatch)

@pytest.mark.parametrize('role', ['planner', 'supervisor'])
def test_visible_table_citations_and_original_paths_both_resolve(role, monkeypatch):
    """Citations of visible table rows resolve, as do the original value paths."""
    from trex.evidence_refs import normalize_input_references
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    (_, body, system) = make_body(role)
    body['task_context']['context_efficiency_profile'] = GOAL_CONTEXT
    body['task_context']['reference_profile'] = 'full_refs'
    body['evidence']['route_values'] = sample()['evidence']['route_values']
    request = packing.pack_request(body, system, max_bytes=2000000)
    wire = request['wire_validation_payload']
    visible = 'evidence.route_values.items.rows[2]'
    original = 'evidence.route_values.items[2]'
    response = {'evidence_refs': [visible, original]}
    (_, _, old_invalid) = normalize_input_references(response, request['validation_payload'], {'evidence'})
    assert old_invalid == [visible]
    (fixed, _, invalid) = normalize_input_references(response, wire, {'evidence'})
    assert invalid == [] and fixed == response
    for missing in ('evidence.route_values.items.rows[99]', 'evidence.route_values.items[99]', 'evidence.route_values.items.rows[2].invented'):
        (_, _, invalid) = normalize_input_references({'evidence_refs': [missing]}, wire, {'evidence'})
        assert invalid == [missing]
