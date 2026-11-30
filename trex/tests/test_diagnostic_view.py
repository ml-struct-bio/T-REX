import copy
import json
import pytest
from trex import campaign_contract, planner, supervisor
from trex.context_profiles import SHARED_EVIDENCE, GOAL_CONTEXT
from trex.diagnostic_view import PROFILE, refresh, resolve
from trex.identity import digest
from trex.llm import context_packing as packing
from trex.reference_transport import AliasDialogue, PROFILE as ALIASES
from trex.tests.fixtures import prompt_growth as growth

def assert_references(body):
    index = body['diagnostics']
    refs = index['scope_refs'] + [ref for facet in index['facets'] for ref in facet['fact_refs']]
    assert refs
    for ref in refs:
        assert ref.startswith('input:')
        assert resolve(body, ref[6:]) is not None, ref

def test_overlapping_facets_preserve_values_status_scope_and_unknown_goals():
    body = {'task_context': {'context_efficiency_profile': SHARED_EVIDENCE, 'input_rows': [{'metrics': {'pLDDT': 89.123456789}, 'bins': {'evaluation_status': 'native_only', 'canonical_evaluation_class': None}}], 'parent_history_coverage': {'status': 'partial'}, 'ph_tau': {'status':'unmeasured'}, 'evaluation_state': {'pending': 3}, 'previous_rejections': [{'reason': 'wrong_protocol'}]}, 'evidence': {'duplicate_fraction': 0.0, 'strict_count': 0, 'axis_stats': {'pLDDT': {'n': 1}}, 'structural_label_conflicts': [{'label': 'strict', 'raw_value_conflict': True}]}}
    original = copy.deepcopy(body)
    refresh(body)
    facets = {f['facet']: f for f in body['diagnostics']['facets']}
    assert len(facets) == 8
    assert 'input:evidence.duplicate_fraction' in facets['novelty_lineage']['fact_refs']
    for facet in ('structural_confidence', 'novelty_lineage', 'pose_interface'):
        assert 'input:task_context.input_rows' in facets[facet]['fact_refs']
    assert 'input:evidence.structural_label_conflicts' in facets['information_consistency']['fact_refs']
    assert_references(body)
    assert {k: v for (k, v) in body.items() if k != 'diagnostics'} == original
    assert '89.123456789' not in json.dumps(body['diagnostics'])
    assert facets['conditional_goals']['signal'] == 'sources_shown'

def test_absence_is_not_failure_and_empty_inactive_conditional_blocks_are_omitted():
    body = {'task_context': {'context_efficiency_profile': SHARED_EVIDENCE}, 'evidence': {}}
    refresh(body)
    assert all((f['signal'] == 'not_in_view' for f in body['diagnostics']['facets']))
    assert 'conditional_goals' not in {f['facet'] for f in body['diagnostics']['facets']}
    for legacy in ({}, {'context_efficiency_profile': 'legacy'}, {'context_efficiency_profile': 'compact'}):
        body = {'task_context': legacy, 'evidence': {'strict_count': 0}}
        before = copy.deepcopy(body)
        refresh(body)
        assert body == before

@pytest.mark.parametrize('role', ['planner', 'supervisor'])
@pytest.mark.parametrize('ceiling', [2000000, 270000, 167600])
def test_goal_navigation_removal_preserves_facts_and_packing(role, ceiling, monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    (_, body, system) = make_body(role)
    body['task_context']['context_efficiency_profile'] = GOAL_CONTEXT
    original = copy.deepcopy(body)
    body['diagnostics'] = {'profile': 'goal_navigation_v1', 'sources': {}}
    refresh(body)
    assert body == original
    actual = packing.pack_request(body, system, max_bytes=ceiling)
    monkeypatch.setattr('trex.diagnostic_view.refresh', lambda out: None)
    baseline = packing.pack_request(original, system, max_bytes=ceiling)
    for request in (actual, baseline):
        request['receipt'].pop('packing_and_inventory_elapsed_s', None)
    assert actual == baseline
    assert 'diagnostics' not in json.loads(actual['validation_payload'])
    assert body == original

from trex.tests.fixtures.diagnostic_view import make_body  # noqa: F401


@pytest.mark.parametrize('role', ['planner', 'supervisor'])
def test_each_packing_tier_and_alias_transport_keep_only_real_fact_paths(role, monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.delenv('TREX_CROSS_CAMPAIGN_MEMORY', raising=False)
    (context, body, system) = make_body(role)
    before = copy.deepcopy(body)
    out = packing._fresh(body, system)
    assert_references(out)
    for (_, step) in packing.STEPS:
        step(out)
        packing._recount_transmitted(out)
        assert_references(out)
    assert body == before
    assert out['diagnostics']['profile'] == PROFILE
    assert not packing.retention_policy.unclassified(out)
    request = packing.pack_request(body, system, max_bytes=2000000)
    assert_references(json.loads(request['validation_payload']))
    aliased = AliasDialogue(context, role).encode(request)
    assert_references(json.loads(aliased['wire_validation_payload']))
    assert_references(json.loads(aliased['validation_payload']))
    assert not request['receipt'].get('unclassified_paths')

@pytest.mark.parametrize('role', ['planner', 'supervisor'])
@pytest.mark.parametrize('ceiling', [2000000, 270000, 167600])
def test_navigation_never_displaces_other_source_facts(role, ceiling, monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    (_, body, system) = make_body(role)
    with_index = packing.pack_request(body, system, max_bytes=ceiling)
    monkeypatch.setattr('trex.diagnostic_view.refresh', lambda out: None)
    without_index = packing.pack_request(body, system, max_bytes=ceiling)
    after = json.loads(with_index['validation_payload'])
    if 'diagnostics' in after:
        assert_references(after)
        after.pop('diagnostics')
    else:
        assert with_index['receipt']['layout']['diagnostic_navigation']['status'] == 'omitted_for_budget'
    assert after == json.loads(without_index['validation_payload'])

@pytest.mark.parametrize('role', ['planner', 'supervisor'])
@pytest.mark.parametrize('boundary', ['before_text_sharing', 'after_text_sharing'])
def test_policy_warning_near_ceiling_also_preserves_facts(role, boundary, monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    (_, body, system) = make_body(role)
    body['task_context']['new_unclassified_fact'] = {'pending': True}
    ample = packing.pack_request(body, system, max_bytes=2000000)
    before_sharing = packing._pack_unshared(body, system, 2000000)[2]
    ceiling = (before_sharing if boundary == 'before_text_sharing' else ample['receipt'])['request_bytes'] - 100
    current = packing.pack_request(body, system, max_bytes=ceiling)
    monkeypatch.setattr('trex.diagnostic_view.refresh', lambda out: None)
    baseline = packing.pack_request(body, system, max_bytes=ceiling)
    shown = json.loads(current['validation_payload'])
    if 'diagnostics' in shown:
        assert_references(shown)
        shown.pop('diagnostics')
    assert shown == json.loads(baseline['validation_payload'])
    if boundary == 'before_text_sharing':
        assert current['receipt']['layout']['diagnostic_navigation']['status'] == 'omitted_for_budget'
    assert current['receipt']['unclassified_paths'] == ['task_context.new_unclassified_fact']
