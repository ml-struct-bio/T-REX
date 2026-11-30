"""Failure boundaries: structural roots, supply signals, lifecycle, TM0.6 pools.

Foldseek is stubbed; no binary, GPU or provider is used.
"""
from __future__ import annotations
from unittest.mock import patch

from trex.tests.fixtures.campaign_control import bridge
from trex.schemas import ActionCandidate
import copy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import pytest
from trex import clustering_cache as cache
from trex.decision_context import prompt_view
from trex.decision_memory import change_vs_previous, near_miss_supply, normalize_ph_supply
from trex.foldseek_clusterer import ClusteringResult
from trex.identity import RecordRef, digest
from trex.schemas import ActionCandidate, HypothesisCard, ResultRecord, TargetConstraint, to_jsonable
from trex.structural_progress import progress
from trex.structural_roots import POOL_SCOPE, root_clusters
from trex.tests.fixtures.campaign_control import campaign
from trex.tests.fixtures.tranche_controller import write_pdb
from trex.tick.config import FoldseekConfig, SequenceDedupConfig
from trex.tick.evidence_clustering import ResultClusteringRequest, cluster_evidence_results
from trex.tick.summary import build_evidence_only_summary
from trex.tests.fixtures.structural_roots_supply_and_pools import (  # noqa: F401
    GENERATORS,
    rec,
    _stub_clusters,
    lineage,
)


def canonical(metrics):
    from trex.success_criteria import is_strict_success
    return {'observation_profile': 'canonical_af2_target_aligned', 'evaluation_status': 'complete', 'canonical_primary': 'true', 'canonical_evaluation_class': 'strict' if is_strict_success(metrics) else 'valid_nonstrict'}

def test_descendants_inherit_original_root_and_unknown_is_never_independent(monkeypatch, lineage):
    (rows, _) = lineage
    calls = _stub_clusters(monkeypatch, {'rootA': 'foldseek:rootA', 'rootB': 'foldseek:rootA', 'rootC': 'foldseek:rootC'})
    roots = root_clusters(rows, target_id='t', generator_families=GENERATORS)
    assert sorted(calls[0]['structures']) == ['rootA', 'rootB', 'rootC']
    assert calls[0]['min_tm_score'] == 0.6 and calls[0]['alignment_type'] == 1
    assert roots.origin_of('childA_L') == 'rootA' and roots.origin_of('childA') == 'rootA'
    assert roots.cluster_of('childA_L') == roots.cluster_of('rootB') == f'{POOL_SCOPE}/foldseek:rootA'
    assert roots.cluster_of('orphan') is None and roots.cluster_of('ambiguous') is None
    assert set(roots.cluster_by_root.values()) == {f'{POOL_SCOPE}/foldseek:rootA', f'{POOL_SCOPE}/foldseek:rootC'}
    receipt = roots.receipt
    assert receipt['tm_threshold'] == 0.6 and receipt['pool_scope'] == POOL_SCOPE
    assert receipt['foldseek']['options'][:2] == ['--tmscore-threshold', '0.6']
    assert receipt['coverage']['distinct_root_clusters'] == 2
    assert receipt['coverage']['unknown_origin_reasons'] == {'ambiguous_parents': 1, 'no_recorded_parent': 1}
    assert receipt['pool_manifest_sha256'] == digest(receipt['pool_manifest'])
(ARCH, OTHER) = ('6f0c1b6e-6d0b-4a39-9c39-1d4f4d2a5a01', '0b9e4a5f-2c58-4f7e-8f37-7e1c6c4f9a02')

def test_root_lookup_is_namespace_and_row_hash_bound(monkeypatch, lineage):
    (rows, _) = lineage
    rows = [replace(r, bins={**r.bins, 'archive_id': ARCH}) for r in rows]
    _stub_clusters(monkeypatch, {'rootA': 'foldseek:rootA'})
    roots = root_clusters(rows, target_id='t', archive_id=ARCH, generator_families=GENERATORS)
    child = next((r for r in rows if r.result_id == 'childA_L'))
    good = RecordRef(ARCH, 'result', 'childA_L', digest(to_jsonable(child)))
    assert roots.cluster_of(good) == roots.cluster_of(good.to_dict()) == f'{POOL_SCOPE}/foldseek:rootA'
    assert roots.cluster_of(RecordRef(OTHER, 'result', 'childA_L', good.row_sha256)) is None
    assert roots.cluster_of(RecordRef(ARCH, 'result', 'childA_L', '0' * 64)) is None
    assert roots.cluster_of(RecordRef(ARCH, 'candidate', 'childA_L', good.row_sha256)) is None
    foreign = rec('foreign', ['genX'], bins={'archive_id': OTHER})
    assert root_clusters([*rows, foreign], target_id='t', archive_id=ARCH, generator_families=GENERATORS).origin_of('foreign') is None

def test_failed_or_absent_clustering_reports_unknown_roots(monkeypatch, lineage):
    (rows, _) = lineage
    _stub_clusters(monkeypatch, {'rootA': 'foldseek:rootA'}, status='no_binary')
    roots = root_clusters(rows, target_id='t', generator_families=GENERATORS)
    assert roots.receipt['status'] == 'no_binary' and set(roots.cluster_by_root.values()) == set()
    assert roots.origin_of('childA_L') == 'rootA' and roots.cluster_of('childA_L') is None
    with pytest.raises(ValueError, match='profile'):
        root_clusters(rows, profile='legacy', generator_families=GENERATORS)
    with pytest.raises(ValueError, match='Duplicate'):
        root_clusters([*rows, rows[0]], generator_families=GENERATORS)

def test_unresolved_binder_or_cif_design_is_unknown_not_independent(monkeypatch, lineage, tmp_path):
    (rows, pdb) = lineage
    cif = tmp_path / 'design.cif'
    cif.write_text('data_x\n')
    rows = [*rows, rec('rootCif', ['genD'], pdb=None), rec('rootUnres', ['genE'], pdb=pdb, bins={'output_chain_identity': 'unresolved'})]
    rows[-2] = replace(rows[-2], artifacts={'cif_path': str(cif)})
    calls = _stub_clusters(monkeypatch, {'rootA': 'foldseek:rootA'})
    roots = root_clusters(rows, target_id='t', generator_families=GENERATORS)
    assert 'rootCif' not in calls[0]['structures'] and 'rootUnres' not in calls[0]['structures']
    assert roots.origin_of('rootCif') == 'rootCif' and roots.cluster_of('rootCif') is None
    assert roots.receipt['coverage']['root_designs_unresolved_structure_binder_or_format'] == 2

def test_root_pool_cache_is_separate_from_archive_pools(monkeypatch, tmp_path):
    pdb = tmp_path / 'x.pdb'
    write_pdb(pdb)
    calls = _stub_clusters(monkeypatch, {'a': 'foldseek:a'})
    structures = {'a': (pdb, 'B')}
    for _ in range(2):
        cache.cluster_structures_cached(structures, target_id='t', pool_scope=POOL_SCOPE)
    assert len(calls) == 1
    cache.cluster_structures_cached(structures, target_id='t', pool_scope='tm_score_0_6:other')
    assert len(calls) == 2
    with pytest.raises(ValueError, match='pool_scope'):
        cache.cluster_structures_cached(structures, target_id='t', pool_scope='legacy')

def test_ph_supply_values_are_measured_only_when_explicit():
    summary = {'PH_admissible_parents': {'value': 3, 'status': 'measured'}, 'PH_admissible_distinct_roots': {'value': True, 'status': 'measured'}, 'pilot_coverage_shortfall': 2, 'pilot_coverage_shortfall_status': 'measured', 'cost_gpu_h_per_new_eligible_root': {'value': float('nan'), 'status': 'measured'}}
    out = normalize_ph_supply(summary)
    assert out['PH_admissible_parents'] == {'value': 3, 'status': 'measured'}
    assert out['pilot_coverage_shortfall']['value'] == 2
    for key in ('PH_admissible_distinct_roots', 'cost_gpu_h_per_new_eligible_root'):
        assert out[key]['status'] == 'unknown' and out[key]['value'] is None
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
    leaves = list(_statuses({k: supply[k] for k in ('roots', 'near_miss')}))
    assert leaves and all(((v['status'] == 'measured') == (v['value'] is not None) for (_, v) in leaves))
    assert 'ph' not in supply and 'ph_source' not in supply
    assert supply['change_vs_previous']['status'] == 'unknown'
    receipt = adapter.archive.root / supply['root_receipt']['path']
    assert receipt.is_file()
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
    roots_now = nxt['change_vs_previous']['items']['roots.root_designs']
    assert roots_now == {'value': 0, 'status': 'measured'}

def _cand(cid, *, hyp=(), parent=None, baseline=None, family='proteinmpnn_redesign', obligation=None):
    return ActionCandidate(candidate_id=cid, parent_result_id=parent, method_family=family, config_delta={'tranche_obligation_id': obligation} if obligation else {}, hypothesis_refs=[])

def _card(profile='hypothesis_cards'):
    return HypothesisCard(hypothesis_id='h', tick_created=0, evidence_refs=['evidence'], intent='structural_improvement', description='Redesign lowers iPAE of the measured parent', proposals=[{'method_family': family, 'config_delta': {}.get(family, {})} for family in ['proteinmpnn_redesign']])

def _scenario(child_ipae, *, baseline='parent_L', with_parent_l=True):
    base_metrics = {'pLDDT': 80.0, 'iPAE': 0.4, 'binder_scRMSD': 2.0}
    child_metrics = {'pLDDT': 80.0, 'iPAE': child_ipae, 'binder_scRMSD': 2.0}
    native_metrics = {'pLDDT': 99.0, 'iPAE': 0.05, 'binder_scRMSD': 0.3}
    results = [rec('parent', ['g0'], 'complexa_beam')]
    actions = [_cand('gen1', hyp=['h'], parent='parent', baseline=baseline)]
    if with_parent_l:
        results.append(rec('parent_L', ['tranche_L_p', 'parent'], 'structure_refilter', metrics=base_metrics, bins=canonical(base_metrics)))
        actions.append(_cand('tranche_L_p', parent='parent', family='structure_refilter', obligation='p'))
    for n in (1, 2):
        results.append(rec(f'c{n}', ['gen1', 'parent'], metrics=native_metrics, family='proteinmpnn_redesign'))
        if child_ipae is not None:
            results.append(rec(f'c{n}_L', [f'tranche_L_c{n}', f'c{n}'], 'structure_refilter', metrics=child_metrics, bins=canonical(child_metrics)))
            actions.append(_cand(f'tranche_L_c{n}', parent=f'c{n}', family='structure_refilter', obligation=f'c{n}'))
    return (results, actions)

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
    return cluster_evidence_results(ResultClusteringRequest(results=results, target=TargetConstraint('t', 'protein', ['A']), spawning_actions={}, window_size=60, foldseek_config=FoldseekConfig(), sequence_config=SequenceDedupConfig()))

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
    assert a.bins['foldseek'] == 'tm_score_0_6:all_scored/foldseek:a'
    assert a.bins['foldseek_su'] == 'tm_score_0_6:canonical_strict/foldseek:a'
    assert b.bins['foldseek_near_miss'] == 'tm_score_0_6:near_miss/foldseek:a'
    assert len({a.bins['foldseek'], a.bins['foldseek_su'], b.bins['foldseek_near_miss']}) == 3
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
    values = dict(state_label='stalled', elapsed_wall_h=1.0, remaining_wall_h=2.0, allocated_worker_gpu_h_total=1.0, run_su_per_allocated_worker_gpu_h_total=0.0, run_su_count=0, run_su_count_delta=0, gpu_h_since_last_su=0.0, top_bin_share=None, duplicate_fraction=None, near_miss_count=0, )
    kwargs = dict(tick_id='t', target_id='x', all_result_count=1, window_result_count=1, strict_total=0, strict_window=0)
    tm06 = build_evidence_only_summary(evidence=SimpleNamespace(**values, structural_diversity_profile='tm_score_0_6'), **kwargs)
    assert not any(('tm08' in k or 'tm05' in k for k in tm06['evidence']))
    assert tm06['evidence']['structural_tm_score'] == 0.6
    legacy = build_evidence_only_summary(evidence=SimpleNamespace(**values, structural_diversity_profile='legacy'), **kwargs)
    assert not any('tm08' in key for key in legacy['evidence'])
