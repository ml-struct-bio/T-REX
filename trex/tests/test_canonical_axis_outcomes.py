"""Full failed-axis counts are distinct from the largest deficit; no new policy."""
import copy
import json
from dataclasses import replace
import pytest
from trex import planner, supervisor
from trex.context_profiles import GOAL_CONTEXT
from trex.evidence_reducer import ReducerConfig, build_strategy_feedback, _accumulate_canonical_axis_outcomes
from trex.identity import digest
from trex.llm.context_packing import pack_request
from trex.success_criteria import STRICT_SUCCESS
from trex.tests.fixtures.campaign_control import campaign, bridge
from trex.tests.fixtures.near_miss_yield_and_structural_progress import _rec
PROFILE = 'canonical_af2_binder_aligned'
PROTOCOL = 'a' * 64

@pytest.fixture(autouse=True)
def selected(structural_campaign_profile):
    """The structural campaign pair whose observation is PROFILE (structural_campaign <-> canonical_af2_binder_aligned)."""

def record(identity='r', *, bins=None, metrics=None, exit_status='ok'):
    return replace(_rec(identity, 'complexa_beam', metrics or {'pLDDT': 75.0, 'iPAE': 0.9, 'binder_scRMSD': 0.7}, bins={'observation_profile': PROFILE, 'scoring_protocol_sha256': PROTOCOL, 'canonical_primary': 'true', 'evaluation_status': 'complete', 'canonical_evaluation_class': 'valid_nonstrict', **(bins or {})}), exit_status=exit_status)

def feedback(records):
    return build_strategy_feedback(records, spawning_actions={}, cfg=ReducerConfig())

def summary(records):
    out = {'observation_profile': PROFILE, 'by_protocol': {}, 'excluded_records': {}}
    for row in records:
        _accumulate_canonical_axis_outcomes(out, row)
    return out

def test_all_failed_axes_and_largest_gap_are_different_counts():
    records = [record(str(i)) for i in range(8)]
    before = copy.deepcopy(records)
    group = summary(records)['by_protocol'][PROTOCOL]
    assert group == {'complete_records': 8, 'all_failed_axis_counts': {'pLDDT': 8, 'iPAE': 8, 'binder_scRMSD': 0}, 'largest_positive_deficit_counts': {'iPAE': 8}}
    assert records == before
    assert feedback(records)[0]['canonical_axis_outcomes'] == summary(records)

@pytest.mark.parametrize('changed,reason', [({'evaluation_status': 'pending'}, 'not_complete'), ({'evaluation_status': 'incomplete'}, 'not_complete'), ({'canonical_primary': 'false'}, 'nonprimary'), ({'observation_profile': 'canonical_af2_target_aligned'}, 'other_profile_or_native'), ({'observation_profile': 'boltz2_complex_prediction'}, 'other_profile_or_native'), ({'observation_profile': None}, 'other_profile_or_native'), ({'scoring_protocol_sha256': None}, 'missing_protocol_identity'), ({'canonical_evaluation_class': 'strict'}, 'label_value_conflict')])
def test_unmeasured_or_incompatible_records_are_not_failed_measurements(changed, reason):
    out = summary([record(bins=changed)])
    assert out['by_protocol'] == {}
    assert out['excluded_records'] == {reason: 1}

@pytest.mark.parametrize('metrics', [{'pLDDT': 75.0, 'iPAE': 0.9}, {'pLDDT': float('nan'), 'iPAE': 0.9, 'binder_scRMSD': 0.7}, {'pLDDT': 101.0, 'iPAE': 0.9, 'binder_scRMSD': 0.7}])
def test_invalid_or_missing_complete_metrics_remain_held(metrics):
    out = summary([record(metrics=metrics)])
    assert out['by_protocol'] == {}
    assert out['excluded_records'] == {'invalid_complete_metrics': 1}

def test_failed_execution_and_native_diagnostics_do_not_inflate_denominator():
    out = summary([record('ok'), record('bad', exit_status='timeout'), record('native', bins={'observation_profile': None})])
    assert out['by_protocol'][PROTOCOL]['complete_records'] == 1
    assert out['excluded_records'] == {'execution_not_ok': 1, 'other_profile_or_native': 1}

def test_different_scoring_protocols_keep_separate_denominators():
    out = summary([record('a'), record('b', bins={'scoring_protocol_sha256': 'b' * 64})])
    assert len(out['by_protocol']) == 2
    assert all((g['complete_records'] == 1 for g in out['by_protocol'].values()))

def test_strict_boundary_raw_metrics_and_zero_failures():
    metrics = {k: v[0] for (k, v) in STRICT_SUCCESS.items()}
    boundary = record(metrics=metrics)
    out = summary([boundary])['by_protocol'][PROTOCOL]
    assert out['all_failed_axis_counts'] == {'pLDDT': 0, 'iPAE': 0, 'binder_scRMSD': 1}
    assert out['largest_positive_deficit_counts'] == {}
    metrics['binder_scRMSD'] -= 0.01
    good = record(metrics=metrics, bins={'canonical_evaluation_class': 'strict'})
    out = summary([good])['by_protocol'][PROTOCOL]
    assert set(out['all_failed_axis_counts'].values()) == {0}
    assert out['complete_records'] == 1

@pytest.mark.native_library  # compares against the native_af2 reducer branch, which no campaign selects
def test_legacy_reducer_and_original_presentation_unchanged(monkeypatch):
    current = feedback([record()])[0]
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', 'native_af2')
    legacy = feedback([record()])[0]
    assert 'canonical_axis_outcomes' not in legacy
    assert {k: v for (k, v) in current.items() if k != 'canonical_axis_outcomes'} == legacy

@pytest.mark.parametrize('role', ['planner', 'supervisor'])
def test_both_actual_role_views_and_packing_keep_scoped_counts(target_frame_profile, campaign, monkeypatch, role):
    # The campaign fixture builds a target-frame campaign (its own valid pair); the role views
    # below are then rendered for the structural campaign pair of PROFILE.
    (_, evidence) = campaign
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', PROFILE)
    rows = feedback([record(str(i)) for i in range(8)])
    context = {**evidence.task_context, 'context_efficiency_profile': GOAL_CONTEXT, 'profile': 'structural_campaign'}
    context['context_sha256'] = digest({k: v for (k, v) in context.items() if k != 'context_sha256'})
    from trex.evidence_reducer import build_route_values
    from trex.route_feedback import attach_feedback
    values = build_route_values([record(str(i)) for i in range(8)], [], {}, ReducerConfig().state)
    evidence = replace(evidence, route_values=attach_feedback(values, rows), task_context=context)
    text = planner.build_user_prompt(evidence, [], []) if role == 'planner' else supervisor.build_user_prompt(evidence, [], [])
    request = pack_request(json.loads(text), 'Fixture system')
    body = json.loads(request['validation_payload'])
    assert 'strategy_feedback' not in body['evidence']
    assert 'route_values' in body['evidence']['presentation']['report_only_collections']
    assert 'strategy_feedback' not in body['evidence']['presentation']['report_only_collections']
    assert 'dominant_failure_axes' in rows[0]
