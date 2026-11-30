"""Live tick evidence, archive persistence, and current explicit assessment boundaries.

Provider calls are stubbed; no GPU/API qualification is implied.
"""
from __future__ import annotations
from trex.schemas import ActionCandidate
import dataclasses
from pathlib import Path
from unittest.mock import patch
import pytest
from trex.archive import Archive
from trex.candidate_builder import WARMSTART_FAMILIES
from trex.foldseek_clusterer import ClusteringResult
from trex.live_tick import FoldseekConfig, LiveTickConfig, SequenceDedupConfig,  _compact_selector_debug_for_archive, _supervisor_decision_record, run_live_tick
from trex.refilter_roles import CANONICAL_SCORE_CONVERSION
from trex.schemas import ActionCandidate, EvidenceSummary, HypothesisCard, LLMCallRecord, PlannerOutput, ResultRecord, SupervisorOutput, TargetConstraint
from trex.tests.fixtures.fake_generator_plugin import fake_generator  # noqa: F401

from trex.tests.fixtures.live_tick import (  # noqa: F401
    STRUCTURAL_PAIR,
    CANONICAL_L_BINS,
    _result,
    _planner_ok,
    _sup_ok,
    _provided_or_refresh_fixture_clusters,
    _canonical_refilter,
)


def _hyp(hid: str='h1', target: str='t1', tick: int=0) -> HypothesisCard:
    return HypothesisCard(hypothesis_id=hid, tick_created=tick, evidence_refs=['e1'], description='iPAE improves with MPNN', proposals=[{'method_family': family, 'config_delta': {}.get(family, {})} for family in ['proteinmpnn_redesign']])

def _action(cid: str='c1', hid: str='h1', parent_result_id: str='r_baseline') -> ActionCandidate:
    feas = {'backend_healthy': True, 'runtime_bucket_id': 'rb1', 'compiler_ok': True, 'verifier_ok': True, 'route_cap_ok': True, 'cost_ok': True}
    return ActionCandidate(candidate_id=cid, parent_result_id=parent_result_id, method_family='proteinmpnn_redesign', config_delta={}, hypothesis_refs=[])

def _record_evidence_only_tick(archive, target, **kwargs):
    """Record actual read-only evidence as explicit prior-history fixture data."""
    from trex import live_tick as owner
    from trex.identity import archive_uuid
    archive.bind_target(target.target_id)
    archive_uuid(archive.root, create=True)
    observed = []
    build_summary = owner.build_evidence_only_summary

    def capture(**values):
        observed.append(values['evidence'])
        return build_summary(**values)
    before_evidence = len(list(archive.iter_records(EvidenceSummary)))
    before_calls = len(list(archive.iter_records(LLMCallRecord)))
    with patch.object(owner, 'build_evidence_only_summary', side_effect=capture):
        summary = run_live_tick(archive, target, **kwargs, evidence_only=True)
    assert summary['evidence_only'] is True
    assert len(list(archive.iter_records(EvidenceSummary))) == before_evidence
    assert len(list(archive.iter_records(LLMCallRecord))) == before_calls
    (evidence,) = observed
    archive.append(owner._archived_evidence(evidence))
    return summary

def _record_prompt_audit_fixtures(archive, evidence):
    """Persist retained audit-owner fixtures, without a provider/planning cycle."""
    from trex import live_tick as owner
    for role in ('planner', 'supervisor'):
        audit = owner._prompt_audit_snapshot(evidence, role=role)
        archive.append(owner._llm_call_record(role, tick_id=evidence.tick_id, cfg_model='fixture-audit-owner', prompt_text='retained audit-owner fixture', raw_text='{}', valid=True, fail_reason=None,  abstain=False, fallback=False, latency_s=0.0, usage={}, prompt_audit=audit))


def test_supervisor_decision_backfills_fallback_mode_mixture_from_selector_debug():
    sup = dataclasses.replace(_sup_ok(), mode_mixture={})
    raw = {'exploit': 0.25, 'rescue': 0.5, 'explore': 0.25}
    rec = _supervisor_decision_record(sup, tick_id='t_fallback', fallback_used=True, clamps=[], selector_debug={'raw_mixture': raw, 'clamped_mixture': {'exploit': 0.2, 'rescue': 0.6, 'explore': 0.2}})
    assert rec.fallback_used
    assert rec.mode_mixture == raw

def test_worker_wall_gpu_count_is_not_free_slot_count(tmp_path: Path):
    arc = Archive(tmp_path / 'arc_wall_gpu_count')
    arc.append(_result('r0'))
    target = TargetConstraint(target_id='t1', target_class='test')
    with patch('trex.live_tick.call_planner', return_value=_planner_ok()), patch('trex.live_tick.call_supervisor', return_value=_sup_ok()):
        _record_evidence_only_tick(arc, target, tick_id='t_001', tick_id_int=1, elapsed_wall_h=2.0, remaining_wall_h=46.0, cfg=LiveTickConfig(worker_wall_gpu_count=3), available_slots_override=1)
    ev = list(arc.iter_records(EvidenceSummary))[-1]
    assert ev.worker_wall_gpu_count == 3.0
    assert ev.allocated_worker_gpu_h_total == 6.0

def test_worker_wall_gpu_count_scales_beyond_reference_pool(tmp_path: Path):
    arc = Archive(tmp_path / 'arc_wall_gpu_count_5')
    arc.append(_result('r0'))
    target = TargetConstraint(target_id='t1', target_class='test')
    with patch('trex.live_tick.call_planner', return_value=_planner_ok()), patch('trex.live_tick.call_supervisor', return_value=_sup_ok()):
        _record_evidence_only_tick(arc, target, tick_id='t_001', tick_id_int=1, elapsed_wall_h=2.0, remaining_wall_h=46.0, cfg=LiveTickConfig(worker_wall_gpu_count=5), available_slots_override=5)
    ev = list(arc.iter_records(EvidenceSummary))[-1]
    assert ev.worker_wall_gpu_count == 5.0
    assert ev.allocated_worker_gpu_h_total == 10.0
    _record_prompt_audit_fixtures(arc, ev)
    supervisor = next((c for c in arc.iter_records(LLMCallRecord) if c.role == 'supervisor'))
    assert 'selector_context' not in supervisor.prompt_audit

def test_live_tick_persists_diagnostic_stats_and_derived_prompt_audit(tmp_path: Path):
    arc = Archive(tmp_path / 'arc_diag')
    for i in range(3):
        arc.append(ResultRecord(result_id=f'cx{i}', parent_ids=[], target_id='t1', method_family='complexa_beam',  metrics={'pLDDT': 93.0, 'iPAE': 0.18, 'binder_scRMSD': 1.0, 'complexa_native_ipTM': 0.6, 'complexa_native_min_ipae': 0.1, 'complexa_native_avg_ipsae': 0.5, 'complexa_native_max_ipsae': 0.6},   gpu_h=0.2, exit_status='ok', bins={'foldseek_su': f'b{i}'}))
    target = TargetConstraint(target_id='t1', target_class='test')
    with patch('trex.live_tick.call_planner', return_value=_planner_ok()), patch('trex.live_tick.call_supervisor', return_value=_sup_ok()):
        _record_evidence_only_tick(arc, target, tick_id='t_001', tick_id_int=1, elapsed_wall_h=0.0, remaining_wall_h=48.0, cfg=LiveTickConfig())
    ev = list(arc.iter_records(EvidenceSummary))[-1]
    assert ev.diagnostic_metric_stats
    assert 'diagnostic_driver_tldr' not in dataclasses.asdict(ev)
    _record_prompt_audit_fixtures(arc, ev)
    calls = list(arc.iter_records(LLMCallRecord))
    assert calls and all((c.prompt_audit for c in calls))
    planner = next((c for c in calls if c.role == 'planner'))
    assert 'diagnostic_driver_tldr' not in planner.prompt_audit
    assert 'ipTM[src=complexa_beam:3]:increase' in planner.prompt_audit['evidence_tldr']
    assert 'evidence_tldr' in planner.prompt_audit
    supervisor = next((c for c in calls if c.role == 'supervisor'))
    assert 'selector_context' not in supervisor.prompt_audit

def test_live_tick_dry_timer_ignores_strict_records_without_foldseek_su(tmp_path: Path):
    arc = Archive(tmp_path / 'arc_no_su_bin')
    for i in range(3):
        arc.append(ResultRecord(result_id=f'strict_no_bin_{i}', parent_ids=[], target_id='t1', method_family='complexa_beam',  metrics={'pLDDT': 95.0, 'iPAE': 0.1, 'binder_scRMSD': 1.0},   gpu_h=0.2, exit_status='ok', bins={}))
    target = TargetConstraint(target_id='t1', target_class='test')
    with patch('trex.live_tick.call_planner', return_value=_planner_ok()), patch('trex.live_tick.call_supervisor', return_value=_sup_ok()):
        _record_evidence_only_tick(arc, target, tick_id='t_001', tick_id_int=1, elapsed_wall_h=0.0, remaining_wall_h=48.0, cfg=LiveTickConfig())
    ev = list(arc.iter_records(EvidenceSummary))[-1]
    assert ev.run_su_count == 0
    assert ev.gpu_h_since_last_su and ev.gpu_h_since_last_su >= 0.59

@patch.dict("os.environ", STRUCTURAL_PAIR)
@patch('trex.tick.evidence_clustering.tm06_only', new=lambda: False)
def test_live_tick_keeps_primary_su_without_an_auxiliary_pass(tmp_path: Path):
    arc = Archive(tmp_path / 'arc_tm08')
    pdb_seed = tmp_path / 'seed.pdb'
    pdb_seed.write_text('ATOM      1  CA  ALA B   1       0.000   0.000   0.000  1.00  0.00           C\n')
    for i in range(4):
        r = _result(f'r{i}', parent_ids=[f'chain{i}', f'src{i}'], pLDDT=92.0, iPAE=0.1, scRMSD=1.0, family='structure_refilter')
        arc.append(dataclasses.replace(r, artifacts={'pdb_path': str(pdb_seed)}, bins={**CANONICAL_L_BINS, 'refilter_role': CANONICAL_SCORE_CONVERSION, 'refilter_source': f'src{i}'}))

    seen_thresholds = []
    def fake_cluster(_results, *, min_tm_score, only_result_ids=None, **_kw):
        seen_thresholds.append(float(min_tm_score))
        ids = sorted(only_result_ids or [])
        if abs(float(min_tm_score) - 0.6) < 1e-09:
            cmap = {rid: 'tm06_a' if rid in {'r0', 'r1'} else 'tm06_b' for rid in ids}
        else:
            raise AssertionError('Unexpected secondary structural threshold')
        return ClusteringResult(cluster_by_result_id=cmap, n_structures=len(ids), n_clusters=len(set(cmap.values())), status='ok', structure_scope='binder_chain')
    cfg = LiveTickConfig(foldseek=FoldseekConfig(), sequence_dedup=SequenceDedupConfig(enabled=False))
    target = TargetConstraint(target_id='t1', target_class='test')
    with patch('trex.clustering_cache.cluster_archive_pdbs_cached', side_effect=fake_cluster), patch('trex.live_tick.call_planner', return_value=_planner_ok()), patch('trex.live_tick.call_supervisor', return_value=_sup_ok()):
        _record_evidence_only_tick(arc, target, tick_id='t_001', tick_id_int=1, elapsed_wall_h=0.0, remaining_wall_h=48.0, cfg=cfg)
    ev = next(arc.iter_records(EvidenceSummary))
    assert ev.run_su_count == 2
    assert not hasattr(ev, "strict_su_tm05_recent_count")
    assert seen_thresholds and set(seen_thresholds) == {.6}
    assert not hasattr(ev, "strict_su_live_recent_count")
    assert not any(key.startswith("strict_su_tm08_") for key in dataclasses.asdict(ev))
    assert not hasattr(ev, "strict_su_tm08_delta_vs_tm05")
    assert not hasattr(ev, "strict_su_tm08_split_ratio")



def test_evidence_only_refresh_does_not_mutate_current_hypothesis(tmp_path: Path):
    arc = Archive(tmp_path / 'arc_evidence_only_lifecycle')
    from trex.identity import archive_uuid
    arc.bind_target('t1')
    archive_uuid(arc.root, create=True)
    hypothesis = _hyp(hid='h_existing', target='t1', tick=0)
    arc.append(hypothesis)
    before = list(arc.iter_records(HypothesisCard))
    summary = run_live_tick(arc, TargetConstraint(target_id='t1', target_class='test'), tick_id='t_005', tick_id_int=5, elapsed_wall_h=1.0, remaining_wall_h=47.0, cfg=LiveTickConfig(), evidence_only=True)
    after = list(arc.iter_records(HypothesisCard))
    assert after == before
    assert after[-1].description == hypothesis.description
    assert list(arc.iter_records(EvidenceSummary)) == []
    assert summary['evidence_only'] is True
    assert summary['evidence']['elapsed_wall_h'] == pytest.approx(1.0)
    assert summary['evidence']['remaining_wall_h'] == pytest.approx(47.0)
    assert 'allocated_worker_gpu_h_total' in summary['evidence']
    assert 'production_panel_status' not in summary['evidence']


def test_live_tick_filters_by_target_id(tmp_path: Path):
    """ResultRecords for other targets must not bleed into this tick's evidence."""
    arc = Archive(tmp_path / 'arc5')
    for i in range(3):
        arc.append(_result(f'a{i}', target='t1'))
    for i in range(10):
        arc.append(_result(f'b{i}', target='t2'))
    target = TargetConstraint(target_id='t1', target_class='test')
    with patch('trex.live_tick.call_planner', return_value=_planner_ok()), patch('trex.live_tick.call_supervisor', return_value=_sup_ok()):
        summary = _record_evidence_only_tick(arc, target, tick_id='t_001', tick_id_int=1, elapsed_wall_h=0.0, remaining_wall_h=48.0, cfg=LiveTickConfig())
    assert summary['evidence']['n_all_results'] == 3

@patch.dict("os.environ", STRUCTURAL_PAIR)
def test_new_su_resets_dry_timer_even_with_inflight_gpu_h(tmp_path: Path):
    """A tick that raises the SU high-water mark is not dry, even if other workers
    are still running in parallel."""
    arc = Archive(tmp_path / 'arc_new_su_dry_reset')
    pdb = tmp_path / 'strict_new.pdb'
    pdb.write_text('ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n')
    arc.append(dataclasses.replace(_result('strict_new', parent_ids=['chain0', 'src0'], pLDDT=95.0, iPAE=0.15, scRMSD=0.8, family='structure_refilter'), artifacts={'pdb_path': str(pdb), 'binder_chain': 'A'}, bins={**CANONICAL_L_BINS, 'refilter_role': CANONICAL_SCORE_CONVERSION, 'refilter_source': 'src0', 'foldseek_su': 'supplied:new'}))
    target = TargetConstraint(target_id='t1', target_class='test')
    with patch('trex.live_tick.call_planner', return_value=_planner_ok()), patch('trex.live_tick.call_supervisor', return_value=_sup_ok()), patch('trex.live_tick.cluster_evidence_results', side_effect=_provided_or_refresh_fixture_clusters):
        _record_evidence_only_tick(arc, target, tick_id='t_001', tick_id_int=1, elapsed_wall_h=1.0, remaining_wall_h=47.0, cfg=LiveTickConfig(), inflight_gpu_h=40.0)
    ev = list(arc.iter_records(EvidenceSummary))[-1]
    assert ev.run_su_count >= 1
    assert ev.gpu_h_since_last_su == 0.0

@patch.dict("os.environ", STRUCTURAL_PAIR)
@patch('trex.live_tick.cluster_evidence_results', new=_provided_or_refresh_fixture_clusters)
def test_hwm_delta_resets_dry_timer_for_late_observed_old_tick_su(tmp_path: Path):
    """If official SU HWM rises in this tick, the adaptive dry timer resets.

    Whole-archive Foldseek reclustering and delayed result parsing can make the
    new SU bin belong to an older worker tick. The controller still OBSERVES the
    HWM increase now, so reporting "new SU + long dry plateau" in the same tick
    would mislead state classification and the LLM prompt.
    """
    arc = Archive(tmp_path / 'arc_dry_timer_hwm_delta')
    arc.append(_canonical_refilter('rf1', su_bin='suA', gpu_h=0.2, tick='tick001'))
    with patch('trex.live_tick.call_planner', return_value=_planner_ok()), patch('trex.live_tick.call_supervisor', return_value=_sup_ok()):
        _record_evidence_only_tick(arc, TargetConstraint(target_id='t1', target_class='test'), tick_id='tick001', tick_id_int=1, elapsed_wall_h=0.0, remaining_wall_h=48.0, cfg=LiveTickConfig())
    assert list(arc.iter_records(EvidenceSummary))[-1].run_su_hwm == 1
    arc.append(_canonical_refilter('rf2', su_bin='suB', gpu_h=0.2, tick='tick001'))
    with patch('trex.live_tick.call_planner', return_value=_planner_ok()), patch('trex.live_tick.call_supervisor', return_value=_sup_ok()):
        _record_evidence_only_tick(arc, TargetConstraint(target_id='t1', target_class='test'), tick_id='tick002', tick_id_int=2, elapsed_wall_h=0.0, remaining_wall_h=48.0, cfg=LiveTickConfig(), inflight_gpu_h=9.0)
    ev = list(arc.iter_records(EvidenceSummary))[-1]
    assert ev.run_su_hwm_delta == 1
    assert ev.gpu_h_since_last_su == pytest.approx(0.0)
    assert ev.ticks_since_last_su == 0

@patch.dict("os.environ", STRUCTURAL_PAIR)
@patch('trex.live_tick.cluster_evidence_results', new=_provided_or_refresh_fixture_clusters)
def test_canonical_chain_new_cluster_su_resets_dry_timer(tmp_path: Path, fake_generator):
    """A new strict cluster from standardized evaluation resets the no-progress timer."""
    arc = Archive(tmp_path / 'arc_dry_timer_new')
    from trex.identity import archive_uuid
    arc.bind_target('t1')
    archive_uuid(arc.root, create=True)
    arc.append(_result('g1', parent_ids=['c_gen'], pLDDT=None, iPAE=None, scRMSD=None, family='fake_generator'))
    arc.append(_canonical_refilter('rf1', su_bin='suA', gpu_h=0.2, tick='tick001'))
    summary = run_live_tick(arc, TargetConstraint(target_id='t1', target_class='test'), tick_id='tick002', tick_id_int=2, elapsed_wall_h=0.0, remaining_wall_h=48.0, cfg=LiveTickConfig(), evidence_only=True)
    assert summary['evidence']['run_su_count'] == 1
    assert summary['evidence']['gpu_h_since_last_su'] == pytest.approx(0.0)

@patch.dict("os.environ", STRUCTURAL_PAIR)
@patch('trex.live_tick.cluster_evidence_results', new=_provided_or_refresh_fixture_clusters)
def test_duplicate_canonical_rescore_does_not_reset_dry_timer(tmp_path: Path, fake_generator):
    """A canonical RE-score of an ALREADY-seen backbone (same Foldseek cluster)
    is plumbing, not progress, and must NOT reset the dry timer. This is the real
    'backlog re-score hides the stall' guard — the cluster-dedup, not a blanket
    canonical exclusion."""
    arc = Archive(tmp_path / 'arc_dry_timer_dup')
    from trex.identity import archive_uuid
    arc.bind_target('t1')
    archive_uuid(arc.root, create=True)
    arc.append(_result('g1', parent_ids=['c_gen'], pLDDT=None, iPAE=None, scRMSD=None, family='fake_generator'))
    arc.append(_canonical_refilter('rf1', su_bin='suA', gpu_h=0.2, tick='tick001'))
    arc.append(_canonical_refilter('rf2', su_bin='suA', gpu_h=0.5, tick='tick002'))
    summary = run_live_tick(arc, TargetConstraint(target_id='t1', target_class='test'), tick_id='tick003', tick_id_int=3, elapsed_wall_h=0.0, remaining_wall_h=48.0, cfg=LiveTickConfig(), evidence_only=True)
    assert summary['evidence']['run_su_count'] == 1
    assert summary['evidence']['gpu_h_since_last_su'] == pytest.approx(0.5)

def test_selector_override_reasons_survive_archive_compaction():
    debug = {'quotas_raw': {'exploit': 0, 'rescue': 1, 'explore': 0}, 'quotas_final': {'exploit': 1, 'rescue': 0, 'explore': 0}, 'redistribute_log': [f'override_{i}' for i in range(20)], 'clamp_log': ['category_a'], 'forced_repeated_support_probe': {'candidate_id': 'c1'}}
    compact = _compact_selector_debug_for_archive(debug)
    assert compact['quotas_raw'] != compact['quotas_final']
    assert compact['redistribute_log'] == [f'override_{i}' for i in range(12)]
    assert compact['clamp_log'] == ['category_a']
    assert compact['forced_repeated_support_probe'] == {'candidate_id': 'c1'}

@patch.dict("os.environ", STRUCTURAL_PAIR)
@patch('trex.live_tick.cluster_evidence_results', new=_provided_or_refresh_fixture_clusters)
def test_untrusted_su_pass_carries_the_last_trusted_values_forward(tmp_path: Path):
    """A strict record the SU pass could not key makes SU unknown, not zero:
    the previous SU and since-last-SU values carry forward instead of resetting to the
    campaign totals (which read as a false deep stall)."""
    arc = Archive(tmp_path / 'arc_su_carry')
    target = TargetConstraint(target_id='t1', target_class='test')
    arc.append(_canonical_refilter('rf1', su_bin='suA', gpu_h=0.2, tick='tick001'))
    with patch('trex.live_tick.call_planner', return_value=_planner_ok()), patch('trex.live_tick.call_supervisor', return_value=_sup_ok()):
        _record_evidence_only_tick(arc, target, tick_id='tick001', tick_id_int=1, elapsed_wall_h=0.0, remaining_wall_h=48.0, cfg=LiveTickConfig())
    first = list(arc.iter_records(EvidenceSummary))[-1]
    assert (first.run_su_count, first.su_basis) == (1, 'trusted')
    arc.append(_canonical_refilter('rf2', su_bin=None, gpu_h=0.5, tick='tick002'))
    with patch('trex.live_tick.call_planner', return_value=_planner_ok()), patch('trex.live_tick.call_supervisor', return_value=_sup_ok()):
        _record_evidence_only_tick(arc, target, tick_id='tick003', tick_id_int=3, elapsed_wall_h=0.0, remaining_wall_h=48.0, cfg=LiveTickConfig())
    ev = list(arc.iter_records(EvidenceSummary))[-1]
    assert ev.su_basis == 'carried_forward' and ev.run_su_count == 1
    assert ev.gpu_h_since_last_su == pytest.approx(first.gpu_h_since_last_su + 0.5)
    assert ev.ticks_since_last_su == first.ticks_since_last_su + 2

@patch.dict("os.environ", STRUCTURAL_PAIR)
@patch('trex.live_tick.cluster_evidence_results', new=_provided_or_refresh_fixture_clusters)
def test_carried_since_last_su_counts_a_job_in_flight_then_completed_once(tmp_path: Path):
    """While SU is carried forward, gpu_h_since_last_su advances by
    (completed + in-flight now) - (completed + in-flight then); a job that was in flight at
    the previous tick and completes during carry-forward is counted once."""
    arc = Archive(tmp_path / 'arc_su_carry_inflight')
    target = TargetConstraint(target_id='t1', target_class='test')

    def tick(n, inflight):
        with patch('trex.live_tick.call_planner', return_value=_planner_ok()), patch('trex.live_tick.call_supervisor', return_value=_sup_ok()):
            _record_evidence_only_tick(arc, target, tick_id=f'tick{n:03d}', tick_id_int=n, elapsed_wall_h=0.0, remaining_wall_h=48.0, cfg=LiveTickConfig(), inflight_gpu_h=inflight)
        return list(arc.iter_records(EvidenceSummary))[-1]
    arc.append(_canonical_refilter('rf1', su_bin='suA', gpu_h=0.2, tick='tick001'))
    tick(1, 0.0)
    running = tick(2, 0.3)
    assert running.su_basis == 'trusted' and running.gpu_h_since_last_su == pytest.approx(0.3)
    arc.append(_canonical_refilter('rf2', su_bin=None, gpu_h=0.3, tick='tick003'))
    done = tick(3, 0.0)
    assert done.su_basis == 'carried_forward'
    assert done.gpu_h_since_last_su == pytest.approx(0.3)
    later = tick(4, 0.1)
    assert later.su_basis == 'carried_forward' and later.gpu_h_since_last_su == pytest.approx(0.4)
    assert [e.inflight_gpu_h for e in (running, done, later)] == pytest.approx([0.3, 0.0, 0.1])
