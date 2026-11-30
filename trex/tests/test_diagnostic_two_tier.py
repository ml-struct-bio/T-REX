"""Descriptive native pools and separately retained advisory reference helpers."""
from __future__ import annotations

import pytest

from trex.evidence_reducer import (
    DIAGNOSTIC_AXIS_REMEDIATION,
    DIAGNOSTIC_AXIS_THRESHOLDS,
    build_diagnostic_metric_stats,
    label_axis,
    worst_actionable_diagnostic_axis,
)
from trex.live_tick import FoldseekConfig
from trex.output_parsers.native_metrics import native_diagnostics
from trex.schemas import ResultRecord
from trex.tests.fixtures.fake_generator_plugin import fake_generator  # noqa: F401


def _bc_rec(rid: str, **diag: float) -> ResultRecord:
    """A plugin generator record carrying native diagnostic metrics (``<family>_`` namespace)."""
    return ResultRecord(
        result_id=rid, parent_ids=[], target_id="t1",
        method_family="fake_generator", 
        metrics={"pLDDT": 92.0, "iPAE": 0.20, "binder_scRMSD": 1.0,
                 **{f"fake_generator_{axis}": value for axis, value in diag.items()}},
          gpu_h=0.1, exit_status="ok",
        bins={},
    )


def test_tuple_is_four_field_two_tier():
    # (pass_threshold|None, quality_threshold, direction, near_margin)
    for axis, tup in DIAGNOSTIC_AXIS_THRESHOLDS.items():
        assert len(tup) == 4, axis
        pass_thr, quality_thr, direction, margin = tup
        assert pass_thr is None or isinstance(pass_thr, float)
        assert isinstance(quality_thr, float)
        assert direction in ("increase", "decrease")
        assert isinstance(margin, float) and margin > 0


@pytest.mark.usefixtures('fake_generator')
def test_interface_dG_distribution_keeps_values_without_grading():
    recs=[_bc_rec(str(i),interface_dG=value) for i,value in enumerate([-60.,-50.,-40.,5.])]
    stat=build_diagnostic_metric_stats(recs)['fake_generator_interface_dG']
    assert stat.n==4 and stat.median_raw==-45.
    assert stat.p25_raw==-52.5 and stat.p75_raw==-28.75


@pytest.mark.usefixtures('fake_generator')
def test_buried_sasa_distribution_uses_raw_units():
    recs=[_bc_rec(str(i),buried_sasa=value) for i,value in enumerate([1300.,1400.,1700.])]
    stat=build_diagnostic_metric_stats(recs)['fake_generator_buried_sasa']
    assert stat.n==3 and stat.median_raw==1400.
    assert stat.p25_raw==1350. and stat.p75_raw==1550.


@pytest.mark.usefixtures('fake_generator')
def test_binder_pTM_distribution_uses_raw_scale():
    import pytest
    recs=[_bc_rec(str(i),binder_pTM_avg=value) for i,value in enumerate([.61,.75,.85])]
    stat=build_diagnostic_metric_stats(recs)['fake_generator_binder_pTM_avg']
    assert stat.n==3 and stat.median_raw==.75
    assert stat.p25_raw==pytest.approx(.68) and stat.p75_raw==pytest.approx(.80)


def _cpx_rec(rid: str, min_ipae: float) -> ResultRecord:
    return ResultRecord(
        result_id=rid, parent_ids=[], target_id="t1",
        method_family="complexa_beam", 
        metrics={"pLDDT": 92.0, "iPAE": 0.20, "binder_scRMSD": 1.2,
                 **native_diagnostics("complexa_beam", {"min_ipae": min_ipae})},
          gpu_h=0.5, exit_status="ok",
        bins={},
    )


def test_native_pae_distribution_retains_all_observations_without_accept_floor():
    import pytest
    recs=[_cpx_rec('a',.05),_cpx_rec('b',.15),_cpx_rec('c',.25)]
    stat=build_diagnostic_metric_stats(recs)['complexa_native_min_ipae']
    assert stat.n==3 and stat.median_raw==.15
    assert stat.p25_raw==pytest.approx(.10) and stat.p75_raw==pytest.approx(.20)


@pytest.mark.usefixtures('fake_generator')
def test_coverage_is_per_source_not_global():
    # Coverage uses each metric source. With 4 plugin and 20 Complexa results,
    # a global 25% gate would incorrectly discard all four plugin observations.
    bc = [_bc_rec(f"bc{i}", interface_dG=-55.0) for i in range(4)]
    cpx = [_cpx_rec(f"cpx{i}", min_ipae=0.1) for i in range(20)]
    stats = build_diagnostic_metric_stats(bc + cpx)
    assert "fake_generator_interface_dG" in stats and stats["fake_generator_interface_dG"].n == 4
    assert "complexa_native_min_ipae" in stats and stats["complexa_native_min_ipae"].n == 20


@pytest.mark.usefixtures('fake_generator')
def test_label_axis_rejects_nonfinite():
    for bad in (float("nan"), float("inf"), float("-inf"), None):
        assert label_axis(bad, 0.65, "increase", 0.05)[0] == "missing"
    # and a NaN metric is NOT silently counted as pass in the aggregator
    recs = [_bc_rec(f"a{i}", shape_complementarity=0.70) for i in range(3)]
    recs.append(_bc_rec("nan", shape_complementarity=float("nan")))
    s = build_diagnostic_metric_stats(recs)["fake_generator_shape_complementarity"]
    assert s.n == 3 and s.median_raw is not None  # the NaN record is excluded


def test_foldseek_decouples_collapse_from_su_objective():
    # The live SU objective uses TM 0.60 (easy-cluster
    # --tmscore-threshold 0.6 on binder chains); the collapse / near-miss diversity
    # T-REX live control keeps strict-SU, recent collapse, and near-miss dedup
    # on the same TM0.60 structural novelty threshold. TM0.5/TM0.8 are
    # post-hoc reporting or explicit ablation thresholds.
    cfg = FoldseekConfig()
    assert cfg.min_tm_score == 0.60          # live strict-SU objective
    assert cfg.collapse_tm_score == 0.60     # duplicate_fraction / top_bin_share
    assert cfg.min_tm_score == cfg.collapse_tm_score

@pytest.mark.usefixtures('fake_generator')
def test_minority_family_axes_not_suppressed():
    # Complexa-heavy window (CD45-like): 30 Complexa + 4 plugin rows. A shared
    # n_metrics denominator (round(0.25*34)=9) would drop ALL plugin interface
    # axes (4 < 9) — suppressing the minority family on exactly the specialized
    # targets. Per-metric observation collection keeps every measured source.
    cpx = [_cpx_rec(f"c{i}", 0.05) for i in range(30)]
    bc = [_bc_rec(f"b{i}", interface_dG=-55.0) for i in range(4)]
    stats = build_diagnostic_metric_stats(cpx + bc)
    assert "fake_generator_interface_dG" in stats and stats["fake_generator_interface_dG"].n == 4   # minority kept
    assert "complexa_native_min_ipae" in stats and stats["complexa_native_min_ipae"].n == 30          # majority kept
    # symmetric: plugin-heavy window must keep the lone Complexa axis
    stats2 = build_diagnostic_metric_stats(
        [_bc_rec(f"b{i}", interface_dG=-55.0) for i in range(30)]
        + [_cpx_rec(f"c{i}", 0.05) for i in range(4)]
    )
    assert "complexa_native_min_ipae" in stats2 and stats2["complexa_native_min_ipae"].n == 4
    assert "fake_generator_interface_dG" in stats2 and stats2["fake_generator_interface_dG"].n == 30


def test_remediation_map_is_consistent_with_thresholds():
    # every diagnostic axis has a remediation entry (lever or corroboration-only)
    assert set(DIAGNOSTIC_AXIS_REMEDIATION) == set(DIAGNOSTIC_AXIS_THRESHOLDS)
    CORROBORATION_ONLY_AXES = frozenset(
        a for a, v in DIAGNOSTIC_AXIS_REMEDIATION.items() if v is None
    )
    for a in ("ipTM", "min_ipae", "binder_pLDDT_avg", "avg_ipsae"):
        assert DIAGNOSTIC_AXIS_REMEDIATION[a] is not None
    for a in ("shape_complementarity", "interface_unsat_hbonds"):
        assert a in CORROBORATION_ONLY_AXES               # no direct lever


def test_worst_actionable_diagnostic_skips_corroboration_only():
    # ipTM=0.65 (levered, below quality 0.75) + interface_unsat_hbonds=4
    # (corroboration-only, below quality 2): the blocker must be the LEVERED axis.
    rec = ResultRecord(
        result_id="x", parent_ids=[], target_id="t1",
        method_family="complexa_beam", 
        metrics={"pLDDT": 95.0, "iPAE": 0.20, "binder_scRMSD": 1.1,
                 "complexa_native_ipTM": 0.65, "interface_unsat_hbonds": 4.0},
          gpu_h=0.1, exit_status="ok", bins={},
    )
    assert worst_actionable_diagnostic_axis(rec) == "ipTM"



def test_dropped_axes_absent():
    # contact_density / interface_contact_density (inverted) and design_iptm
    # (duplicate) / structure_confidence / native_rmsd (dead) are intentionally
    # not carried as diagnostic axes.
    for dropped in (
        "contact_density", "interface_contact_density",
        "design_iptm", "structure_confidence", "native_rmsd",
    ):
        assert dropped not in DIAGNOSTIC_AXIS_THRESHOLDS
