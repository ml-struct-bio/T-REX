"""Failure boundaries: supply signals and TM0.6 pools.

Foldseek is stubbed; no binary, GPU or provider is used.
"""
from __future__ import annotations
from unittest.mock import patch

from trex.tests.fixtures.campaign_control import bridge  # noqa: F401
import copy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from trex import clustering_cache as cache
from trex.decision_context import prompt_view
from trex.decision_memory import change_vs_previous, near_miss_supply, normalize_ph_supply
from trex.foldseek_clusterer import ClusteringResult
from trex.identity import digest
from trex.schemas import ResultRecord, TargetConstraint
from trex.structural_progress import progress
from trex.tests.fixtures.campaign_control import campaign
from trex.tick.config import FoldseekConfig, SequenceDedupConfig
from trex.tick.evidence_clustering import ResultClusteringRequest, cluster_evidence_results
from trex.tick.summary import build_evidence_only_summary


def rec(rid, parents=(), family='rfdiffusion3', *, metrics=None, bins=None, status='ok'):
    return ResultRecord(rid, list(parents), 't', family,  dict(metrics or {}),   0.01, status, dict(bins or {}), {})


def canonical(metrics):
    from trex.success_criteria import is_strict_success
    return {'observation_profile': 'canonical_af2_target_aligned', 'evaluation_status': 'complete', 'canonical_primary': 'true', 'canonical_evaluation_class': 'strict' if is_strict_success(metrics) else 'valid_nonstrict'}

def test_ph_supply_values_are_measured_only_when_explicit():
    summary = {'PH_admissible_parents': {'value': 3, 'status': 'measured'}, 'pilot_coverage_shortfall': 2, 'pilot_coverage_shortfall_status': 'measured'}
    out = normalize_ph_supply(summary)
    assert out['PH_admissible_parents'] == {'value': 3, 'status': 'measured'}
    assert out['pilot_coverage_shortfall']['value'] == 2
    for bad in (True, float('nan')):
        assert normalize_ph_supply({'PH_admissible_parents': {'value': bad, 'status': 'measured'}})['PH_admissible_parents']['value'] is None
    assert all((v['status'] == 'unknown' for v in normalize_ph_supply(None).values()))
    assert normalize_ph_supply({'PH_admissible_parents': {'value': -1, 'status': 'measured'}})['PH_admissible_parents']['status'] == 'unknown'
    assert normalize_ph_supply({'PH_admissible_parents': {'status': 'unknown', 'reason': 'no_L'}})['PH_admissible_parents'] == {'value': None, 'status': 'unknown', 'reason': 'no_L'}


def _input_row(rid, metrics, bins):
    row = {'ref': {'archive_id': 'a', 'kind': 'result', 'local_id': rid, 'row_sha256': digest(rid)}, 'metrics': metrics, 'bins': bins}
    row['structural_progress'] = progress(row)
    return row

@patch.dict("os.environ", {'TREX_CAMPAIGN_GOAL_PROFILE': 'target_frame_campaign',
                           'TREX_CANONICAL_OBSERVATION_PROFILE': 'canonical_af2_target_aligned'})
def test_near_miss_supply_uses_canonical_rows_and_exclusive_boundary():
    near = {'pLDDT': 87.0, 'iPAE': 0.2, 'binder_scRMSD': 1.5}
    native = {'pLDDT': 87.0, 'iPAE': 0.2, 'binder_scRMSD': 1.6}
    rows = [_input_row('L1', near, canonical(near)), _input_row('native', native, {})]
    out = near_miss_supply(rows)
    assert out['n_near_miss_canonical_evaluations']['value'] == 1
    assert out['axes']['pLDDT']['n_failing']['value'] == 1 and out['axes']['pLDDT']['min_gap_to_boundary']['value'] == 3.0
    rmsd = out['axes']['binder_scRMSD']
    assert rmsd['n_failing']['value'] == 1 and rmsd['n_exclusive_boundary_unmet']['value'] == 1
    assert out['axes']['iPAE']['min_gap_to_boundary'] == {'value': None, 'status': 'unknown', 'reason': 'no_failing_near_miss_rows'}

def test_change_vs_previous_only_between_measured_values():
    current = {'a': {'value': 3, 'status': 'measured'}, 'b': {'value': None, 'status': 'unknown', 'reason': 'x'}, 'c': {'value': 1, 'status': 'measured'}}
    previous = {'a': {'value': 1, 'status': 'measured'}, 'b': {'value': 2, 'status': 'measured'}}
    out = change_vs_previous(current, previous)['items']
    assert out['a'] == {'value': 2, 'status': 'measured'}
    assert out['b']['status'] == 'unknown' and out['c']['reason'] == 'absent_in_previous_snapshot'
    assert change_vs_previous(current, None)['status'] == 'unknown'

def _statuses(value, path=''):
    if isinstance(value, dict) and value.get('status') in {'measured', 'unknown'} and ('value' in value):
        yield (path, value)
    elif isinstance(value, dict):
        for (key, item) in value.items():
            yield from _statuses(item, f'{path}.{key}')

def test_every_planning_snapshot_carries_status_bearing_supply(campaign):
    from trex.execution import campaign_runtime as runtime
    (adapter, evidence) = campaign
    supply = evidence.task_context['supply_signals']
    leaves = list(_statuses(supply['near_miss']))
    assert leaves and all(((v['status'] == 'measured') == (v['value'] is not None) for (_, v) in leaves))
    assert 'ph' not in supply and 'ph_source' not in supply
    assert supply['change_vs_previous']['status'] == 'unknown'
    view = prompt_view(copy.deepcopy(evidence.task_context))
    displayed_supply = copy.deepcopy(supply)
    near_miss = displayed_supply['near_miss']
    near_miss['n_near_miss_canonical_evaluations'] = near_miss.pop('n_near_miss_canonical_evaluations')
    assert view['supply_signals'] == displayed_supply
    assert 'PH_admissible_parent_count' not in view['parent_supply']
    assert view['parent_supply']['status_bearing_supply'] == 'task_context.supply_signals'
    adapter.archive.append(evidence)
    nxt = runtime.project(adapter, replace(evidence, tick_id='next'))['supply_signals']
    assert nxt['change_vs_previous']['status'] == 'measured'
    near_now = nxt['change_vs_previous']['items']['near_miss.n_near_miss_canonical_evaluations']
    assert near_now == {'value': 0, 'status': 'measured'}

def _clustering(monkeypatch, results, mapping_by_pool):
    # The target-frame campaign pair of canonical(): strict/near-miss pools hold canonical L rows.
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", "canonical_af2_target_aligned")

    def fake(rows, *, only_result_ids=None, pool_scope='legacy', **kwargs):
        mapping = mapping_by_pool(pool_scope)
        ids = sorted(only_result_ids or [r.result_id for r in rows])
        return ClusteringResult({rid: cid for (rid, cid) in mapping.items() if rid in ids}, len(ids), len(set(mapping.values())), 'ok')
    monkeypatch.setattr(cache, 'cluster_archive_pdbs_cached', fake)
    import trex.foldseek_clusterer as fc
    monkeypatch.setattr(fc, '_scored_pdb_path', lambda r: Path('/dev/null'))
    return cluster_evidence_results(ResultClusteringRequest(results=results, target=TargetConstraint('t', 'protein', ['A']), spawning_actions={}, foldseek_config=FoldseekConfig(), sequence_config=SequenceDedupConfig()))

def _metrics(strict):
    return {'pLDDT': 95.0 if strict else 87.0, 'iPAE': 0.1, 'binder_scRMSD': 1.0}

def _L(rid, metrics):
    """A complete, primary canonical L row (structure_refilter score conversion) with these metrics."""
    return rec(rid, ['tranche_L_' + rid, 'g_' + rid], 'structure_refilter', metrics=metrics,
               bins={**canonical(metrics), 'refilter_role': 'canonical_score_conversion'})

def test_pool_cluster_ids_are_namespaced_and_never_join(monkeypatch):
    monkeypatch.setenv('TREX_STRUCTURAL_DIVERSITY_PROFILE', 'tm_score_0_6')
    results = [_L('a', _metrics(True)), _L('b', _metrics(False))]
    out = _clustering(monkeypatch, results, lambda pool: {'a': 'foldseek:a', 'b': 'foldseek:a'})
    (a, b) = results
    assert a.bins['foldseek_su'] == 'tm_score_0_6:canonical_strict/foldseek:a'
    assert b.bins['foldseek_near_miss'] == 'tm_score_0_6:near_miss/foldseek:a'
    assert a.bins['foldseek_su'] != b.bins['foldseek_near_miss']
    assert out.near_miss_cluster_by_result_id == {'b': 'tm_score_0_6:near_miss/foldseek:a'}

def test_near_miss_dedup_never_falls_back_to_other_pools(monkeypatch):
    from trex.evidence_reducer import ReducerConfig, build_strategy_feedback, near_miss_pool_key
    other_pools = {'foldseek': 'foldseek:x', 'foldseek_su': 'foldseek:x', 'refilter_source': 'p'}
    r = rec('nm', metrics=_metrics(False), bins=other_pools)
    assert near_miss_pool_key(r) == 'near_miss_unclustered:nm'
    assert near_miss_pool_key(r, {'nm': 'tm_score_0_6:near_miss/foldseek:y'}) == 'tm_score_0_6:near_miss/foldseek:y'
    rows = [rec(f'nm{i}', ['g'], 'complexa_beam', metrics=_metrics(False), bins=dict(other_pools)) for i in range(2)]
    count = lambda : sum((x['near_miss_count'] for x in build_strategy_feedback(rows, {}, ReducerConfig())))
    monkeypatch.setattr('trex.evidence_reducer.tm06_only', lambda: False)
    assert count() == 1
    monkeypatch.setattr('trex.evidence_reducer.tm06_only', lambda: True)
    assert count() == 2

def test_uncovered_strict_map_is_incomplete_not_ok(monkeypatch):
    monkeypatch.setenv('TREX_STRUCTURAL_DIVERSITY_PROFILE', 'tm_score_0_6')
    results = [_L(f's{i}', _metrics(True)) for i in range(3)]
    out = _clustering(monkeypatch, results, lambda pool: {} if pool.endswith('canonical_strict') else {r.result_id: 'foldseek:s0' for r in results})
    assert not hasattr(out, "strict_su_live_recent_count")
    assert out.foldseek_su_coverage == 0 and out.foldseek_su_status == 'ok'

def test_evidence_only_summary_has_no_tm05_tm08_keys_under_tm06():
    values = dict(state_label='stalled', elapsed_wall_h=1.0, remaining_wall_h=2.0, allocated_worker_gpu_h_total=1.0, run_su_per_allocated_worker_gpu_h_total=0.0, run_su_count=0, run_su_count_delta=0, gpu_h_since_last_su=0.0, near_miss_count=0, )
    kwargs = dict(tick_id='t', target_id='x', all_result_count=1, window_result_count=1, strict_total=0, strict_window=0)
    tm06 = build_evidence_only_summary(evidence=SimpleNamespace(**values, structural_diversity_profile='tm_score_0_6'), **kwargs)
    assert not any(('tm08' in k or 'tm05' in k for k in tm06['evidence']))
    assert tm06['evidence']['structural_tm_score'] == 0.6
    legacy = build_evidence_only_summary(evidence=SimpleNamespace(**values, structural_diversity_profile='legacy'), **kwargs)
    assert not any('tm08' in key for key in legacy['evidence'])
