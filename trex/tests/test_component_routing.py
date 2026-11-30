"""Tests for measurement-specific hypotheses, route accounting, refinement defaults, and
parent-linked outcomes.
"""
from __future__ import annotations
from trex.schemas import ActionCandidate
import dataclasses
from pathlib import Path
from trex.tests.fixtures.current_role_record_delivery import ready_current_campaign
from trex.execution import campaign_runtime as runtime
from trex.evidence_reducer import ReducerConfig, build_design_examples, build_route_values, dominant_deficit_axis, _family_signals, reduce_evidence
from trex.schemas import ActionCandidate, AxisStat, EvidenceSummary, HypothesisCard, JointPatternCount,  ResultRecord
from trex.design_examples import RECENT_PATTERN, LIFETIME_BEST, LIFETIME_NEAR_MISS, selected_designs, lifetime_designs
STRICT = {'pLDDT': 95.0, 'iPAE': 0.1, 'binder_scRMSD': 1.0}

def _rec(rid, fam, metrics, *, parent=None, gpu_h=0.5, bins=None, tick='tick001'):
    bins = dict(bins or {})
    if 'foldseek' in bins and 'foldseek_su' not in bins:
        bins['foldseek_su'] = bins['foldseek']
    return ResultRecord(result_id=rid, parent_ids=[parent] if parent else [], target_id='t1', method_family=fam,  metrics=metrics,   gpu_h=gpu_h, exit_status='ok', bins=bins, tick_id=tick)

def test_dominant_deficit_axis_none_when_all_pass():
    assert dominant_deficit_axis({}) is None
    assert dominant_deficit_axis({'pLDDT': 0.0, 'iPAE': 0.0, 'binder_scRMSD': 0.0}) is None

def test_dominant_deficit_axis_picks_largest_raw_when_unambiguous():
    assert dominant_deficit_axis({'pLDDT': 10.0, 'iPAE': 0.0}) == 'pLDDT'
    assert dominant_deficit_axis({'binder_scRMSD': 1.0}) == 'binder_scRMSD'

def test_dominant_deficit_axis_is_margin_normalized():
    assert dominant_deficit_axis({'pLDDT': 2.0, 'iPAE': 0.174}) == 'iPAE'

def test_representative_examples_sets_dominant_axis():
    cfg = ReducerConfig()
    r = _rec('r1', 'complexa_beam', {'pLDDT': 95.0, 'iPAE': 0.5, 'binder_scRMSD': 1.0})
    ex = build_design_examples([r], [r], {}, cfg, enable_exemplars=False)
    assert len(ex) == 1
    assert ex[0].dominant_deficit_axis == 'iPAE'










from trex.tests.fixtures.component_routing import _evidence  # noqa: F401


def test_route_values_surface_diagnostic_improvement_score_for_no_su_route():
    recs = []
    for (i, val) in enumerate([0.42, 0.45, 0.46, 0.48, 0.61, 0.63, 0.64]):
        recs.append(_rec(f'cx{i}', 'complexa_beam', {'complexa_native_ipTM': val}, gpu_h=1.0, tick=f'tick{i:03d}'))
    rows = build_route_values(recs, recs[-3:], spawning_actions=None)
    route = next((r for r in rows if r.scope == 'route' and r.family == 'complexa_beam'))
    fam = next((r for r in rows if r.scope == 'family' and r.family == 'complexa_beam'))
    assert route.new_su == 0
    assert route.diagnostic_improvement_score >= 0.35
    assert any(('ipTM' in x for x in route.diagnostic_improvement_axes))
    assert fam.diagnostic_improvement_score == route.diagnostic_improvement_score

def test_reduce_evidence_records_only_artifact_backed_parent_ids(tmp_path):
    pdb = tmp_path / 'parent.pdb'
    pdb.write_text('ATOM\n')
    with_artifact = dataclasses.replace(_rec('with_artifact', 'complexa_beam', STRICT), artifacts={'pdb_path': str(pdb)})
    missing_artifact = dataclasses.replace(_rec('missing_artifact', 'complexa_beam', STRICT), artifacts={'pdb_path': str(tmp_path / 'gone.pdb')})
    no_artifact = _rec('no_artifact', 'complexa_beam', STRICT)
    ev = reduce_evidence(tick_id='t1', target_id='t1', target_class='c', elapsed_wall_h=1.0, remaining_wall_h=10.0, pending_children=0, recorded_gpu_h_total=1.0, all_results=[with_artifact, missing_artifact, no_artifact], window_results=[with_artifact, missing_artifact, no_artifact], run_su_count=1, run_su_count_delta=1, duplicate_fraction=None, near_miss_count=0, top_bin_share=None)
    assert ev.parent_artifact_result_ids == ['with_artifact']




def test_diagnostic_only_family_rate_is_none_not_zero():
    recs = [ResultRecord(result_id=f'm{i}', parent_ids=['g0'], target_id='t1', method_family='proteinmpnn_redesign',  metrics={},   gpu_h=0.1, exit_status='ok', bins={}, tick_id='tick001') for i in range(3)]
    mh = _family_signals(recs)['proteinmpnn_redesign']
    assert mh.su_per_gpu_h is None

def _ac(op, cd):
    feas = {'backend_healthy': True, 'runtime_bucket_id': 'rb1', 'compiler_ok': True, 'verifier_ok': True, 'route_cap_ok': True, 'cost_ok': True}
    return ActionCandidate(candidate_id='c_' + op, parent_result_id=None, method_family='complexa_beam', config_delta=cd, hypothesis_refs=[])

def test_exemplars_best_ranked_deduped_and_config_joined():
    cfg = ReducerConfig()
    r_hi = _rec('hi', 'complexa_beam', {'pLDDT': 99.0, 'iPAE': 0.05, 'binder_scRMSD': 0.5, 'ipTM': 0.9}, bins={'foldseek': 'A'})
    r_lo = _rec('lo', 'complexa_beam', {'pLDDT': 91.0, 'iPAE': 0.2, 'binder_scRMSD': 1.4}, bins={'foldseek': 'B'})
    r_dup = _rec('dup', 'complexa_beam', STRICT, bins={'foldseek': 'A'})
    sp = {'hi': _ac('op_hi', {'beam_width': 8}), 'lo': _ac('op_lo', {}), 'dup': _ac('op_dup', {})}
    ex = build_design_examples([r_lo, r_dup, r_hi], [], sp, cfg)
    best = selected_designs(ex, LIFETIME_BEST)
    assert [e.result_id for e in best] == ['hi', 'lo']
    assert best[0].config_delta == {'beam_width': 8}
    assert best[0].metrics.get('ipTM') == 0.9

def test_exemplars_near_miss_closest_first_with_setup():
    cfg = ReducerConfig()
    close = _rec('close', 'complexa_beam', {'pLDDT': 95.0, 'iPAE': 0.26, 'binder_scRMSD': 1.0})
    far = _rec('far', 'complexa_beam', {'pLDDT': 95.0, 'iPAE': 0.5, 'binder_scRMSD': 1.0})
    sp = {'close': _ac('op_c', {'sc_scale_noise': 0.2}), 'far': _ac('op_f', {})}
    ex = build_design_examples([far, close], [], sp, cfg)
    near = selected_designs(ex, LIFETIME_NEAR_MISS)
    assert near and near[0].result_id == 'close'
    assert near[0].dominant_deficit_axis == 'iPAE'
    assert near[0].config_delta == {'sc_scale_noise': 0.2}

def test_exemplars_fallback_provenance_without_spawning_action():
    cfg = ReducerConfig()
    r = _rec('s', 'complexa_beam', STRICT, bins={'foldseek': 'A'})
    ex = build_design_examples([r], [], None, cfg)
    assert ex and ex[0].operator_id is None and (ex[0].config_delta == {})

def test_exemplars_toggle_off_yields_empty():
    from trex.evidence_reducer import reduce_evidence
    recs = [_rec('s', 'complexa_beam', STRICT, bins={'foldseek': 'A'})]
    common = dict(tick_id='t1', target_id='t1', target_class='c', elapsed_wall_h=1.0, remaining_wall_h=10.0, pending_children=0, recorded_gpu_h_total=1.0, all_results=recs, window_results=recs, run_su_count=1, run_su_count_delta=1, duplicate_fraction=None, near_miss_count=0, top_bin_share=None)
    assert len(lifetime_designs(reduce_evidence(**common, enable_exemplars=True).design_examples)) >= 1
    assert lifetime_designs(reduce_evidence(**common, enable_exemplars=False).design_examples) == []

def test_af2_refilter_partial_strict_axes_are_all_or_none(tmp_path):
    """A missing qualification measurement prevents partial canonical scoring."""
    import json
    from trex.output_parsers.af2_refilter import parse_af2_refilter_output
    from trex.output_parsers.types import ParserContext
    from trex.success_criteria import is_strict_success, is_near_miss
    (tmp_path / 'af2_refilter_result.json').write_text(json.dumps({'metrics': {'plddt': 0.95, 'i_pae': 0.1, 'iptm': 0.8}}))
    ctx = ParserContext(target_id='t1', runtime_bucket_id='rb1', candidate_id='rf1', parent_ids=['rf1'], tick_id='tick001')
    recs = parse_af2_refilter_output(tmp_path, ctx)
    assert len(recs) == 1
    m = recs[0].metrics
    assert 'pLDDT' not in m and 'iPAE' not in m and ('binder_scRMSD' not in m)
    assert not is_strict_success(m) and (not is_near_miss(m))
    assert m.get('unverified_iptm') == 0.8

def test_planner_threads_llm_timeout(ready_current_campaign):
    adapter, evidence, _, _ = ready_current_campaign
    evidence = runtime.project_evidence(adapter, evidence, actions=[], classified_results=[], spawning_actions={}, slots=1)
    from unittest.mock import patch
    from trex.planner import call_planner, PlannerCallConfig
    cfg = PlannerCallConfig(model='vllm/x', base_url='http://x/v1', timeout_s=90.0)
    with patch('trex.planner.create_client') as mk:
        mk.return_value.chat.side_effect = RuntimeError('hang')
        try:
            call_planner(evidence, active_hypotheses=[], seed_action_families=None, tick_id_int=1, cfg=cfg)
        except Exception:
            pass
    assert mk.called
    assert mk.call_args.kwargs.get('timeout') == 90.0
    assert mk.call_args.kwargs.get('max_retries') == 1

def test_supervisor_prompt_excludes_health_stubs(ready_current_campaign):
    adapter, evidence, _, _ = ready_current_campaign
    evidence = runtime.project_evidence(adapter, evidence, actions=[], classified_results=[], spawning_actions={}, slots=1)
    from trex.supervisor import build_user_prompt as sup_prompt
    txt = sup_prompt(evidence, [], [])
    assert 'route_health' not in txt
    assert 'llm_health' not in txt


