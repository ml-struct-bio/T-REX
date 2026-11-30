"""Tests for near-miss yield, normalized deficits, and marginal structural progress."""
from __future__ import annotations
from trex.schemas import ActionCandidate
from pathlib import Path
import pytest
from trex.tests.fixtures.fake_generator_plugin import fake_generator  # noqa: F401
from unittest.mock import patch
from trex.archive import Archive
from trex.evidence_reducer import ReducerConfig, build_strategy_feedback, _family_signals, reduce_evidence
from trex.refilter_roles import CANONICAL_SCORE_CONVERSION, PARENT_MODEL_REFOLD
from trex.live_tick import FoldseekConfig, LiveTickConfig, _charged_gpu_count_from_env
from trex.tests.fixtures.evidence_quality import _record_evidence_tick as run_live_tick
from trex.schemas import ActionCandidate, AxisStat, EvidenceSummary, PlannerOutput, ResultRecord, SupervisorOutput, TargetConstraint

from trex.tests.fixtures.near_miss_yield_and_structural_progress import _rec  # noqa: F401


# Bins of a complete, primary canonical L row under structural_campaign_profile's observation.
def _canonical(evaluation_class='strict', **bins):
    return {'observation_profile': 'canonical_af2_binder_aligned', 'evaluation_status': 'complete', 'canonical_primary': 'true',
            'canonical_evaluation_class': evaluation_class, 'refilter_role': CANONICAL_SCORE_CONVERSION, **bins}

def _scored(gid, fam, metrics, *, gpu_h=0.5, **bins):
    """A generated design (no canonical metrics) and its complete canonical L row (0.05 GPU-h)."""
    from trex.success_criteria import is_strict_success
    gen = __import__('dataclasses').replace(_rec(gid, fam, {}), gpu_h=gpu_h)
    L = __import__('dataclasses').replace(_rec(f'L_{gid}', 'structure_refilter', metrics, parent_ids=[f'chain_{gid}', gid],
        bins=_canonical('strict' if is_strict_success(metrics) else 'valid_nonstrict', refilter_source=gid, **bins)), gpu_h=0.05)
    return [gen, L]

def _action(cid, fam, *, parent=None, op=None, config=None, refilter_role=None):
    feas = {'backend_healthy': True, 'runtime_bucket_id': 'rb1', 'compiler_ok': True, 'verifier_ok': True, 'route_cap_ok': True, 'cost_ok': True}
    return ActionCandidate(candidate_id=cid, parent_result_id=parent, method_family=fam, config_delta=dict(config or {}), refilter_role=refilter_role, hypothesis_refs=[])

@pytest.mark.usefixtures('fake_generator')
def test_near_miss_yield_is_populated_per_family():
    near = [_rec(f'n{i}', 'fake_generator', {'pLDDT': 95.0, 'iPAE': 0.5, 'binder_scRMSD': 1.0}) for i in range(3)]
    mh = _family_signals(near)
    assert 'fake_generator' in mh
    assert mh['fake_generator'].near_miss_yield == 3, 'near_miss_yield must count near-misses'
    assert mh['fake_generator'].strict_yield == 0

def test_coarse_near_miss_dedups_by_refilter_source(tmp_path):
    # The coarse helper uses same-source fallback; TM0.6 has a dedicated pool.
    near = [_rec(f'r{i}', 'structure_refilter', {'pLDDT': 95.0, 'iPAE': 0.5, 'binder_scRMSD': 1.0}, bins={'refilter_source': 'backboneX.pdb'}) for i in range(3)]
    with patch('trex.evidence_reducer.tm06_only', return_value=False):
        mh = _family_signals(near)
    assert mh['structure_refilter'].near_miss_yield == 1, '3 refolds of one near-miss basin (same refilter_source) must = 1'

def test_near_miss_yield_uses_exact_near_miss_cluster_map():
    """Use the full near-miss cluster map for cumulative family evidence."""
    near = [_rec(f'n{i}', 'complexa_beam', {'pLDDT': 95.0, 'iPAE': 0.5, 'binder_scRMSD': 1.0}) for i in range(3)]
    nm_map = {r.result_id: 'foldseek_nm:shared' for r in near}
    mh = _family_signals(near, near_miss_cluster_by_result_id=nm_map)
    assert mh['complexa_beam'].near_miss_yield == 1

def test_near_miss_only_family_not_misread_as_explore_trigger():
    """The planner's explore trigger is strict_yield==0 AND near_miss_yield==0.
    A near-miss-only family must NOT satisfy it."""
    near = [_rec('n0', 'complexa_fk_steering', {'pLDDT': 95.0, 'iPAE': 0.5, 'binder_scRMSD': 1.0})]
    mh = _family_signals(near)['complexa_fk_steering']
    explore_trigger = mh.strict_yield == 0 and mh.near_miss_yield == 0
    assert not explore_trigger

def test_strategy_feedback_includes_near_miss_and_failure_counts():
    recs = [_rec('near', 'complexa_beam', {'pLDDT': 95.0, 'iPAE': 0.5, 'binder_scRMSD': 1.0}), _rec('fail', 'complexa_beam', {'pLDDT': 60.0, 'iPAE': 0.8, 'binder_scRMSD': 3.0})]
    fb = build_strategy_feedback(recs, spawning_actions={}, cfg=ReducerConfig())
    row = next((x for x in fb if x['family'] == 'complexa_beam'))
    assert row['feedback_scope'] == 'exact_route_method_config'
    assert row['repeat_policy'] == 'not_a_ban_single_failure_is_insufficient'
    assert row['strategy_key'].startswith('route::unrecorded:complexa_beam:')
    assert row['near_miss_count'] == 1
    assert row['failure_count'] == 1
    assert row['joint_fail_count'] == 1
    assert row['representative_near_miss_ids'] == ['near']
    assert row['representative_failure_ids'] == ['fail']
    assert row['dominant_failure_axes']

def test_coarse_strategy_feedback_dedups_near_miss_by_source():
    recs = [_rec(f'near{i}', 'structure_refilter', {'pLDDT': 95.0, 'iPAE': 0.5, 'binder_scRMSD': 1.0}, bins={'refilter_source': 'same_parent'}) for i in range(3)]
    with patch('trex.evidence_reducer.tm06_only', return_value=False):
        fb = build_strategy_feedback(recs, spawning_actions={}, cfg=ReducerConfig())
    row = next((x for x in fb if x['family'] == 'structure_refilter'))
    assert row['near_miss_count'] == 1
    assert len(row['representative_near_miss_ids']) == 1
    assert row['result_count'] == 3

def test_strategy_feedback_refilter_success_has_no_direct_rate():
    recs = [_rec('strict', 'structure_refilter', {'pLDDT': 95.0, 'iPAE': 0.2, 'binder_scRMSD': 1.0}, bins={'foldseek_su': 'cluster_a'})]
    fb = build_strategy_feedback(recs, spawning_actions={}, cfg=ReducerConfig())
    row = next((x for x in fb if x['family'] == 'structure_refilter'))
    assert row['strict_su'] == 1
    assert row['su_per_gpu_h'] is None

def test_strategy_feedback_attempts_are_unique_candidate_launches():
    feas = {'backend_healthy': True, 'runtime_bucket_id': 'rb1', 'compiler_ok': True, 'verifier_ok': True, 'route_cap_ok': True, 'cost_ok': True}
    action = ActionCandidate(candidate_id='cand_multi', parent_result_id=None, method_family='complexa_beam', config_delta={}, hypothesis_refs=[])
    recs = [_rec('out1', 'complexa_beam', {'pLDDT': 70.0, 'iPAE': 0.8, 'binder_scRMSD': 3.0}, parent_ids=['cand_multi']), _rec('out2', 'complexa_beam', {'pLDDT': 71.0, 'iPAE': 0.7, 'binder_scRMSD': 2.8}, parent_ids=['cand_multi'])]
    fb = build_strategy_feedback(recs, spawning_actions={'out1': action, 'out2': action}, cfg=ReducerConfig())
    row = next((x for x in fb if x['family'] == 'complexa_beam'))
    assert row['attempts'] == 1
    assert row['result_count'] == 2

@pytest.mark.usefixtures('structural_campaign_profile')
@pytest.mark.usefixtures('fake_generator')
def test_advisory_refold_gpu_not_charged_to_chained_su_rate():
    parent = __import__('dataclasses').replace(_rec('bc_parent', 'fake_generator', {}), gpu_h=2.0)
    canonical = __import__('dataclasses').replace(_rec('af2_child', 'structure_refilter', {'pLDDT': 95.0, 'iPAE': 0.1, 'binder_scRMSD': 1.0}, bins=_canonical(foldseek_su='su_1', refilter_source='bc_parent'), parent_ids=['bc_parent']), gpu_h=0.1)
    advisory = __import__('dataclasses').replace(_rec('refold_child', 'structure_refilter', {}, bins={'refilter_role': PARENT_MODEL_REFOLD}, parent_ids=['bc_parent']), gpu_h=0.4)
    mh = _family_signals([parent, canonical, advisory], spawning_actions={'bc_parent': _action('bc_parent', 'fake_generator'), 'af2_child': _action('af2_child', 'structure_refilter', parent='bc_parent', refilter_role=CANONICAL_SCORE_CONVERSION), 'refold_child': _action('refold_child', 'structure_refilter', parent='bc_parent', refilter_role=PARENT_MODEL_REFOLD)})
    assert mh['fake_generator'].chained_strict_yield_su == 1
    assert abs(mh['fake_generator'].chained_su_per_gpu_h - 1.0 / 2.1) < 1e-09

@pytest.mark.usefixtures('fake_generator')
def test_strategy_feedback_diagnostic_lane_has_no_direct_su_rate():
    """strategy_feedback.su_per_gpu_h must mean direct generator SU rate.

    Diagnostic-only lanes receive their validated credit through
    private family chained_* fields, so exposing a direct su_per_gpu_h here
    would conflict with the planner's diagnostic-lane instructions.
    """
    parent = __import__('dataclasses').replace(_rec('bc_parent', 'fake_generator', {}), gpu_h=2.0)
    canonical = __import__('dataclasses').replace(_rec('af2_child', 'structure_refilter', {'pLDDT': 95.0, 'iPAE': 0.1, 'binder_scRMSD': 1.0}, bins={'foldseek_su': 'su_1', 'refilter_role': CANONICAL_SCORE_CONVERSION}, parent_ids=['bc_parent']), gpu_h=0.1)
    fb = build_strategy_feedback([parent, canonical], spawning_actions={'bc_parent': _action('bc_parent', 'fake_generator'), 'af2_child': _action('af2_child', 'structure_refilter', parent='bc_parent', refilter_role=CANONICAL_SCORE_CONVERSION)}, cfg=ReducerConfig())
    row = next((x for x in fb if x['family'] == 'fake_generator'))
    assert row['strict_su'] == 1
    assert row['su_per_gpu_h'] is None

def test_strategy_feedback_complexa_su_comes_from_direct_af2folding_scores():
    parent = __import__('dataclasses').replace(_rec('cx_parent', 'complexa_beam', {'pLDDT': 95.0, 'iPAE': 0.1, 'binder_scRMSD': 1.0, 'complexa_native_pLDDT': 95.0, 'complexa_native_iPAE': 0.1, 'complexa_native_binder_scRMSD': 1.0}, bins={'foldseek_su': 'su_cx', 'strict_score_source': 'complexa_af2folding_canonical'}, parent_ids=['cx_cand']), gpu_h=0.5)
    fb = build_strategy_feedback([parent], spawning_actions={'cx_parent': _action('cx_cand', 'complexa_beam')}, cfg=ReducerConfig())
    row = next((x for x in fb if x['family'] == 'complexa_beam'))
    assert row['strict_su'] == 1
    assert row['diagnostic_only_count'] == 0
    assert row['su_per_gpu_h'] == 2.0
    assert row.get('chained_su_per_gpu_h') is None


@pytest.mark.usefixtures('fake_generator')
def test_strategy_feedback_does_not_count_diagnostic_only_raw_record_as_failure():
    recs = [_rec('bc_raw', 'fake_generator', {'fake_generator_pLDDT': 92.0, 'fake_generator_iPAE': 0.2})]
    fb = build_strategy_feedback(recs, spawning_actions={}, cfg=ReducerConfig())
    row = next((x for x in fb if x['family'] == 'fake_generator'))
    assert row['diagnostic_only_count'] == 1
    assert row['failure_count'] == 0
    assert row['near_miss_count'] == 0

def _axis(deficit):
    return AxisStat(pass_count=0, near_pass_count=0, fail_count=5, median_raw=0.0, median_deficit=deficit, calibration_status='provisional', n=5)


def _planner_empty():
    return PlannerOutput(valid=True, abstain=False,  fail_reason=None, cards=[], rationale='x', raw_text='{}', usage={})

def _sup_ok():
    return SupervisorOutput(valid=True, abstain=False,  fail_reason=None, mode_mixture={'exploit': 0.5, 'rescue': 0.3, 'explore': 0.2}, candidate_decisions=[], rationale='y', raw_text='{}', usage={})

def _strict(rid, bin_id):
    """A strict complete canonical L row (the campaign's SU evidence) in Foldseek bin ``bin_id``."""
    return _rec(rid, 'structure_refilter', {'pLDDT': 95.0, 'iPAE': 0.1, 'binder_scRMSD': 1.0}, bins=_canonical(foldseek=bin_id, foldseek_su=bin_id))

def _run_tick(arc, tmp_path):
    # Test SU arithmetic after an explicit synthetic clustering phase.
    from trex.tests.fixtures.provided_clusters import provided_clustering

    target = TargetConstraint(target_id='t1', target_class='test')
    cfg = LiveTickConfig(window_size=3, foldseek=FoldseekConfig(enabled=True))
    with patch('trex.live_tick.cluster_evidence_results', side_effect=provided_clustering) as clusters, patch('trex.live_tick.call_planner', return_value=_planner_empty()), patch('trex.live_tick.call_supervisor', return_value=_sup_ok()):
        run_live_tick(arc, target, tick_id='t_001', tick_id_int=1, elapsed_wall_h=0.0, remaining_wall_h=48.0, cfg=cfg)
    clusters.assert_called_once()
    evs = list(arc.iter_records(EvidenceSummary))
    return evs[-1]


@pytest.mark.usefixtures('structural_campaign_profile')
@pytest.mark.parametrize('archive_name,last_bin,run_su_count,run_su_count_delta,message', [
    ('arc_dup', 'C', 3, 0, 're-discovering existing clusters is NOT new SU'),
    ('arc_new', 'D', 4, 1, 'a cluster first seen in the window IS new SU'),
], ids=['zero_when_only_rediscovering_clusters', 'counts_new_cluster_in_window'])
def test_run_su_count_delta(tmp_path: Path, archive_name, last_bin, run_su_count, run_su_count_delta, message):
    arc = Archive(tmp_path / archive_name)
    for (rid, b) in [('r0', 'A'), ('r1', 'B'), ('r2', 'C'), ('r3', 'A'), ('r4', 'B'), ('r5', last_bin)]:
        arc.append(_strict(rid, b))
    ev = _run_tick(arc, tmp_path)
    assert ev.run_su_count == run_su_count
    assert ev.run_su_count_delta == run_su_count_delta, message

def test_reduce_evidence_preserves_historical_charged_gpu_audit_rates():
    ev = reduce_evidence(tick_id='tick001', target_id='t1', target_class='test', elapsed_wall_h=2.0, remaining_wall_h=46.0, pending_children=0, recorded_gpu_h_total=1.0, all_results=[], window_results=[], run_su_count=4, run_su_count_delta=1, duplicate_fraction=None, near_miss_count=0, top_bin_share=None,    charged_gpu_count=4.0, charged_gpu_h_total=8.0, charged_gpu_h_recent=2.0, charged_gpu_h_scope='env:TREX_CHARGED_GPUS')
    assert ev.charged_gpu_count == 4.0
    assert ev.charged_gpu_h_total == 8.0
    assert ev.charged_gpu_h_recent == 2.0
    assert ev.charged_gpu_h_scope == 'env:TREX_CHARGED_GPUS'
    assert ev.run_su_per_recorded_gpu_h_total == 4.0
    assert ev.run_su_per_charged_gpu_h_total == 0.5
    assert ev.run_su_per_charged_gpu_h_recent == 0.5

def test_family_signals_recent_near_miss_is_marginal_not_rediscovered():
    old = _rec('old_nm', 'complexa_beam', {'pLDDT': 95.0, 'iPAE': 0.5, 'binder_scRMSD': 1.0})
    rediscovered = _rec('new_nm_same_basin', 'complexa_beam', {'pLDDT': 95.0, 'iPAE': 0.5, 'binder_scRMSD': 1.0})
    fresh = _rec('new_nm_fresh_basin', 'complexa_fk_steering', {'pLDDT': 95.0, 'iPAE': 0.5, 'binder_scRMSD': 1.0})
    signals = {}
    ev = reduce_evidence(_family_signals_out=signals, tick_id='tick002', target_id='t1', target_class='test', elapsed_wall_h=2.0, remaining_wall_h=46.0, pending_children=0, recorded_gpu_h_total=2.0, all_results=[old, rediscovered, fresh], window_results=[rediscovered, fresh], run_su_count=0, run_su_count_delta=0, duplicate_fraction=None, near_miss_count=2, top_bin_share=None,    near_miss_cluster_by_result_id={'old_nm': 'nm_shared', 'new_nm_same_basin': 'nm_shared', 'new_nm_fresh_basin': 'nm_fresh'})
    assert signals['complexa_beam'].near_miss_yield == 1
    assert signals['complexa_beam'].near_miss_yield_recent == 0
    assert signals['complexa_fk_steering'].near_miss_yield_recent == 1

def test_degraded_near_miss_dedup_does_not_drive_feedback_state_or_routes():
    recs = [_rec(f'nm{i}', 'complexa_beam', {'pLDDT': 95.0, 'iPAE': 0.5, 'binder_scRMSD': 1.0}) for i in range(3)]
    signals = {}
    ev = reduce_evidence(_family_signals_out=signals, tick_id='tick003', target_id='t1', target_class='test', elapsed_wall_h=2.0, remaining_wall_h=46.0, pending_children=0, recorded_gpu_h_total=4.0, all_results=recs, window_results=recs, run_su_count=0, run_su_count_delta=0, duplicate_fraction=0.0, near_miss_count=3, top_bin_share=0.0,    near_miss_dedup_status='no_binary', near_miss_dedup_coverage=0.0)
    assert ev.near_miss_count == 3
    assert ev.near_miss_dedup_status == 'no_binary'
    assert ev.state_label is None, 'Planner owns the advisory state assessment'
    assert signals['complexa_beam'].near_miss_yield == 0
    assert signals['complexa_beam'].near_miss_yield_recent == 0
    family_row = next((r for r in ev.route_values if r.scope == 'family' and r.family == 'complexa_beam'))
    assert family_row.near_miss_count == 0
    assert all((row.get('near_miss_count', 0) == 0 for route in ev.route_values if (row := route.feedback) is not None))

def test_disabled_near_miss_dedup_does_not_drive_feedback_state_or_routes():
    recs = [_rec(f'nm_disabled{i}', 'complexa_beam', {'pLDDT': 95.0, 'iPAE': 0.5, 'binder_scRMSD': 1.0}) for i in range(3)]
    signals = {}
    ev = reduce_evidence(_family_signals_out=signals, tick_id='tick003', target_id='t1', target_class='test', elapsed_wall_h=2.0, remaining_wall_h=46.0, pending_children=0, recorded_gpu_h_total=4.0, all_results=recs, window_results=recs, run_su_count=0, run_su_count_delta=0, duplicate_fraction=0.0, near_miss_count=3, top_bin_share=0.0,    near_miss_dedup_status='disabled', near_miss_dedup_coverage=None)
    assert ev.near_miss_count == 3
    assert ev.state_label is None
    assert signals['complexa_beam'].near_miss_yield == 0
    family_row = next((r for r in ev.route_values if r.scope == 'family' and r.family == 'complexa_beam'))
    assert family_row.near_miss_count == 0
    assert all((row.get('near_miss_count', 0) == 0 for route in ev.route_values if (row := route.feedback) is not None))

def test_charged_gpu_count_prefers_explicit_env(monkeypatch):
    monkeypatch.setenv('TREX_CHARGED_GPUS', '4')
    monkeypatch.setenv('SLURM_GPUS_ON_NODE', '1')
    (n, scope) = _charged_gpu_count_from_env()
    assert n == 4.0
    assert scope == 'env:TREX_CHARGED_GPUS'

@pytest.mark.usefixtures('structural_campaign_profile')
def test_su_uses_strict_only_bin_not_whole_archive_hub(tmp_path: Path):
    """Count strict-only clusters without merging them through nonqualified structures."""
    arc = Archive(tmp_path / 'arc_hub')
    for rid in ('s0', 's1'):
        arc.append(_rec(rid, 'structure_refilter', {'pLDDT': 95.0, 'iPAE': 0.1, 'binder_scRMSD': 1.0}, bins=_canonical(foldseek='hub', foldseek_su=f'su_{rid}')))
    ev = _run_tick(arc, tmp_path)
    assert ev.run_su_count == 2, 'SU must use strict-only foldseek_su (2 distinct), not the whole-archive foldseek hub (would wrongly give 1)'

@pytest.mark.usefixtures('structural_campaign_profile')
def test_family_signals_strict_yield_su_uses_strict_only_bin(tmp_path: Path):
    """Family and campaign SU counts use the same strict-only clusters."""
    from trex.evidence_reducer import _family_signals
    recs = [*_scored('s0', 'complexa_beam', {'pLDDT': 95.0, 'iPAE': 0.1, 'binder_scRMSD': 1.0}, foldseek='hub', foldseek_su='su_a'), *_scored('s1', 'complexa_beam', {'pLDDT': 95.0, 'iPAE': 0.1, 'binder_scRMSD': 1.0}, foldseek='hub', foldseek_su='su_b')]
    mh = _family_signals(recs)
    assert mh['complexa_beam'].strict_yield_su == 2, 'per-family strict_yield_su must use foldseek_su (SSOT with run_su_count)'

@pytest.mark.usefixtures('structural_campaign_profile')
def test_refilter_refolds_of_same_backbone_dedup_to_one_su():
    """Two structure_refilter strict records in the SAME official Foldseek SU
    cluster must count as 1 SU, not 2."""
    recs = [_rec('r1', 'structure_refilter', {'pLDDT': 95.0, 'iPAE': 0.1, 'binder_scRMSD': 1.0}, bins=_canonical(refilter_source='backboneX.pdb', foldseek_su='su_backboneX')), _rec('r2', 'structure_refilter', {'pLDDT': 96.0, 'iPAE': 0.1, 'binder_scRMSD': 1.0}, bins=_canonical(refilter_source='backboneX.pdb', foldseek_su='su_backboneX'))]
    mh = _family_signals(recs)['structure_refilter']
    assert mh.strict_yield_su == 1, 'refolds of one backbone are 1 SU, not 2'

@pytest.mark.usefixtures('structural_campaign_profile')
def test_refilter_excluded_from_su_per_gpuh_exploit_ranking():
    """A refilter that catches an SU at ~0 gpu_h must NOT show an inflated
    su_per_gpu_h (it would mis-steer the planner's exploit ranking); it is a
    scoring pass, not a generator. strict_yield_su is still reported."""
    recs = [_rec('r1', 'structure_refilter', {'pLDDT': 95.0, 'iPAE': 0.1, 'binder_scRMSD': 1.0}, bins=_canonical(refilter_source='bb.pdb', foldseek_su='su_bb'))]
    recs[0] = __import__('dataclasses').replace(recs[0], gpu_h=0.01)
    mh = _family_signals(recs)['structure_refilter']
    assert mh.su_per_gpu_h is None, 'refilter excluded from su_per_gpu_h ranking'
    assert mh.strict_yield_su == 1, 'but its SU is still reported'

@pytest.mark.usefixtures('structural_campaign_profile')
def test_su_per_gpu_h_recent_decays_while_lifetime_does_not():
    """Recent productivity can be zero while cumulative productivity remains positive."""
    import dataclasses
    strict = {'pLDDT': 95.0, 'iPAE': 0.1, 'binder_scRMSD': 1.0}
    fail = {'pLDDT': 70.0, 'iPAE': 0.6, 'binder_scRMSD': 3.0}
    old = [row for i in range(2) for row in _scored(f'o{i}', 'experimental_generator', strict, foldseek_su=f'c{i}')]
    recent = [row for i in range(3) for row in _scored(f'r{i}', 'experimental_generator', fail)]
    life = _family_signals(old + recent)['experimental_generator']
    win = _family_signals(recent)['experimental_generator']
    assert life.su_per_gpu_h is not None and life.su_per_gpu_h > 0
    assert (win.su_per_gpu_h or 0) == 0

@pytest.mark.usefixtures('structural_campaign_profile')
def test_unregistered_generator_su_per_gpuh_still_computed():
    """Rate-rankable generators (non-refilter/non-diagnostic) still get su_per_gpu_h."""
    import dataclasses
    mh = _family_signals(_scored('g1', 'experimental_generator', {'pLDDT': 95.0, 'iPAE': 0.1, 'binder_scRMSD': 1.0}, foldseek_su='clu1'))['experimental_generator']
    assert mh.su_per_gpu_h is not None and mh.su_per_gpu_h > 0

def test_cheap_exact_route_many_failures_cools_down_config_not_family():
    """A cheap direct-scored exact config can fail many scored samples before
    accumulating 3 GPU-h. Cool down that exact route, but do not mark the whole
    Complexa family dry: the next action should be a different beam/noise config,
    not a family ban.
    """
    recs = [ResultRecord(result_id=f'bad_reward_{i}', parent_ids=[], target_id='t1', method_family='complexa_beam',  metrics={'pLDDT': 70.0, 'iPAE': 0.8, 'binder_scRMSD': 40.0},   gpu_h=0.01, exit_status='ok', bins={}) for i in range(32)]
    ev = reduce_evidence(tick_id='tick010', target_id='t1', target_class='test', elapsed_wall_h=1.0, remaining_wall_h=47.0, pending_children=0, recorded_gpu_h_total=sum((float(r.gpu_h or 0.0) for r in recs)), all_results=recs, window_results=recs, run_su_count=0, run_su_count_delta=0, duplicate_fraction=None, near_miss_count=0, top_bin_share=None)
    route = next((r for r in ev.route_values if r.scope == 'route' and r.family == 'complexa_beam'))
    family = next((r for r in ev.route_values if r.scope == 'family' and r.family == 'complexa_beam'))
    assert route.route_gpu_h < 3.0
    assert route.completions == 32
    assert route.status == 'defer'
    assert route.marginal_status == 'dry_low_quality'
    assert family.marginal_status == 'under_tested'
