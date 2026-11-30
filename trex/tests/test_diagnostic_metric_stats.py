"""Actual measurement collection and unified summary transmission contracts."""
from dataclasses import fields, replace
from copy import deepcopy
import math

import pytest

from trex.evidence_reducer import build_diagnostic_metric_stats, balanced_diagnostic_window
from trex.evidence.diagnostic_summary import format_diagnostic_summary
from trex.schemas import DiagnosticMetricStat, EvidenceSummary, ResultRecord, to_jsonable


def record(rid="r", family="rfd4_proteina", metrics=None, bins=None):
    return ResultRecord(rid, [], "T", family, metrics or {}, .1, "ok", bins=bins or {})


def test_single_observation_has_median_and_null_distribution():
    result=record(metrics={"rfd4_proteina_target_backbone_ca_rmsd_angstrom": .42})
    stats=build_diagnostic_metric_stats([result])
    stat=stats["rfd4_proteina_target_backbone_ca_rmsd_angstrom"]
    assert stat.median_raw == .42 and stat.p25_raw is None and stat.p75_raw is None
    assert stat.n == 1 and stat.source_families == {"rfd4_proteina": 1}
    assert len(fields(DiagnosticMetricStat)) == 4
    assert set(to_jsonable(stat)) == {"median_raw","p25_raw","p75_raw","source_families"}


def test_two_samples_are_retained_with_inclusive_quartiles():
    key="rfd4_proteina_target_backbone_ca_rmsd_angstrom"
    stat=build_diagnostic_metric_stats([record("a",metrics={key:.2}),record("b",metrics={key:.6})])[key]
    assert stat.n == 2 and stat.median_raw == pytest.approx(.4)
    assert stat.p25_raw == pytest.approx(.3) and stat.p75_raw == pytest.approx(.5)


def test_all_emitted_native_scores_not_only_registered_summary_axes():
    key="complexa_native_fape"  # not a registered summary axis
    stats=build_diagnostic_metric_stats([record(family="complexa_beam",metrics={
        key:25.,"complexa_native_ipTM":.1,"complexa_native_new_observed_error":9.})])
    assert set(stats)=={key,"complexa_native_ipTM","complexa_native_new_observed_error"}
    assert stats[key].median_raw==25.  # poor values are measurements, not a gate


def test_canonical_core_excluded_native_core_retained_without_reinterpretation():
    metrics={"pLDDT":95.,"iPAE":.1,"binder_scRMSD":1.,
             "bindcraft2_native_pLDDT":.93,"bindcraft2_native_i_pAE":.2,
             "bindcraft2_native_binder_RMSD":2.}
    original=deepcopy(metrics)
    stats=build_diagnostic_metric_stats([record(family="bindcraft2",metrics=metrics)])
    assert set(stats)=={k for k in metrics if k.startswith("bindcraft2_native_")}
    assert stats["bindcraft2_native_pLDDT"].median_raw==.93 and metrics==original


def test_boolean_nonfinite_missing_and_operational_metadata_not_measurements():
    metrics={"rfd4_proteina_"+k:v for k,v in {
        "seed":4,"sample_index":2,"nsteps":60,"num_samples":8,
        "bad_bool":True,"bad_nan":math.nan,"bad_inf":math.inf,
        "missing":None,"text":"not measured","error_angstrom":.7}.items()}
    stats=build_diagnostic_metric_stats([record(metrics=metrics,bins={"sample_index":"3","failure_category":"oom"})])
    assert set(stats)=={"rfd4_proteina_error_angstrom"}


def test_duplicate_record_or_carrier_is_not_a_new_observation():
    key="rfd4_proteina_target_backbone_ca_rmsd_angstrom"
    result=record(metrics={key:.2},bins={key:".9"})
    original=deepcopy(result)
    stats=build_diagnostic_metric_stats([result,result])
    assert stats[key].median_raw==.2 and stats[key].n==1
    assert result==original  # recorded metric wins; no source mutation


def test_mpnn_bin_scores_supported_without_numeric_bin_metadata():
    stats=build_diagnostic_metric_stats([record(family="proteinmpnn_redesign",bins={
        "mpnn_score":"2.1","mpnn_global_score":"1.8","mpnn_seq_recovery":".38",
        "sample_index":"2","mpnn_seed":"7"})])
    assert set(stats)=={"mpnn_score","mpnn_global_score","mpnn_seq_recovery"}
    assert all(stat.n==1 for stat in stats.values())


def test_original_model_and_binder_scope_names_remain_distinct():
    keys={"bindcraft2_native_ipTM":.8,"bindcraft2_native_binder_ipTM":.4}
    stats=build_diagnostic_metric_stats([record(family="bindcraft2",metrics=keys)])
    assert set(stats)==set(keys) and {v.median_raw for v in stats.values()}=={.8,.4}
    assert {"diagnostic_axis_stats","diagnostic_alt_model_scores"}.isdisjoint(f.name for f in fields(EvidenceSummary))


def test_same_meaning_complexa_variants_keep_complete_source_counts():
    key="complexa_native_ipTM"
    rows=[record("a","complexa_beam",{key:.6}),record("b","complexa_best_of_n",{key:.8})]
    stat=build_diagnostic_metric_stats(rows)[key]
    assert stat.n==2 and stat.source_families=={"complexa_beam":1,"complexa_best_of_n":1}
    assert stat.median_raw==pytest.approx(.7)


def test_repeated_tick_reduces_existing_window_without_accumulating_copies():
    key="rfd4_proteina_target_backbone_ca_rmsd_angstrom"
    rows=[record(str(i),metrics={key:float(i)}) for i in range(5)]
    window=balanced_diagnostic_window(rows,[rows[0]],2)
    assert [r.result_id for r in window]==["3","4","0"]
    first=build_diagnostic_metric_stats(window)
    assert first[key].n==3 and first[key].median_raw==3.
    assert build_diagnostic_metric_stats(window)==first
    assert len(rows)==5  # raw history stays separate from the bounded summary


def test_unknown_metric_direction_not_guessed_from_name_or_size():
    stats=build_diagnostic_metric_stats([record(family="custom",metrics={"custom_new_score":.62})])
    text=format_diagnostic_summary(stats)
    assert "custom_new_score[src=custom:1]:unknown,n=1" in text
    assert "p25=NA,p75=NA" in text


def test_launch_level_counters_are_not_per_binder_quality_observations():
    stats=build_diagnostic_metric_stats([record(family="pxdesign_extended",metrics={
        "pxdesign_extended_upstream_ranked_count":500,
        "pxdesign_extended_upstream_pass_count":20,
        "pxdesign_extended_upstream_pass_count_beyond_topk":15,
        "pxdesign_extended_return_topk":5,
        "pxdesign_extended_design_iptm":.7})])
    assert set(stats)=={"pxdesign_extended_design_iptm"}


def test_proton_original_score_names_preserved_and_condition_bins_not_scores():
    rows=[record(family="proton_pottsmpnn_redesign",metrics={
        "proton_final_potts_energy":-15.,"proton_S_self":2.},bins={
        "proton_lambda":".3","proton_solver_seed":"1","proton_design_key":"17"})]
    stats=build_diagnostic_metric_stats(rows)
    assert set(stats)=={"proton_final_potts_energy","proton_S_self"}
    assert stats["proton_final_potts_energy"].source_families=={"proton_pottsmpnn_redesign":1}
    assert stats["proton_final_potts_energy"].median_raw==-15.
