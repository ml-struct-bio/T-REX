"""Tests deriving duplication, near misses, diversity, and qualified counts from
archived results.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from trex.archive import Archive
from trex.foldseek_clusterer import ClusteringResult
from trex.live_tick import LiveTickConfig
from trex.schemas import (
    PlannerOutput, ResultRecord, SupervisorOutput, TargetConstraint,
)


from trex.tests.fixtures.evidence_quality import _record_evidence_tick  # noqa: F401


# These historical evidence tests explicitly retain their own fixture snapshots.
run_live_tick = _record_evidence_tick


def _r(
    rid, *, fb="FS_A", pLDDT=92.0, iPAE=0.20, scRMSD=1.3,
     exit_status="ok", target="t1",
    extra_bins: dict[str, str] | None = None, canonical: bool = False,
) -> ResultRecord:
    # Defaults match Complexa strict_success (pLDDT>=90, iPAE<=0.226, scRMSD<1.5)
    m = {"pLDDT": pLDDT, "iPAE": iPAE, "binder_scRMSD": scRMSD}
    if canonical:
        # A complete, primary canonical L row under structural_campaign_profile's observation:
        # the campaign's strict/near-miss evidence (attribution.is_canonical_su_record).
        from trex.success_criteria import is_strict_success
        extra_bins = {"observation_profile": "canonical_af2_binder_aligned", "evaluation_status": "complete",
                      "canonical_primary": "true", "refilter_role": "canonical_score_conversion",
                      "canonical_evaluation_class": "strict" if is_strict_success(m) else "valid_nonstrict",
                      **(extra_bins or {})}
    return ResultRecord(
        result_id=rid, parent_ids=[], target_id=target,
        method_family="structure_refilter" if canonical else "complexa_beam",
         metrics=m, 
         gpu_h=0.4, exit_status=exit_status,  # type: ignore[arg-type]
        # foldseek = whole-archive bin (duplicate_fraction); foldseek_su =
        # strict-only bin (SU). Production sets both on strict records; here
        # they're equal since the test pre-clusters directly.
        bins={"foldseek": fb, "foldseek_su": fb, **(extra_bins or {})},
    )


def _stub_planner():
    return PlannerOutput(
        valid=True, abstain=False,  fail_reason=None,
        cards=[], rationale="x",
        raw_text='{"cards": []}', usage={},
    )


def _stub_sup():
    return SupervisorOutput(
        valid=True, abstain=False,  fail_reason=None,
        mode_mixture={"exploit": 0.5, "rescue": 0.4, "explore": 0.1},
        candidate_decisions=[], rationale="y", raw_text='{}', usage={},
    )


@pytest.mark.usefixtures("structural_campaign_profile")
def test_duplicate_fraction_computed_from_foldseek_bins(tmp_path: Path):
    """5 results, 3 in same bin → high duplicate_fraction."""
    arc = Archive(tmp_path / "a")
    for i in range(3):
        arc.append(_r(f"r{i}", fb="FS_A", canonical=True))
    arc.append(_r("r3", fb="FS_B", canonical=True))
    arc.append(_r("r4", fb="FS_C", canonical=True))
    target = TargetConstraint(target_id="t1", target_class="c")
    from trex.tests.fixtures.provided_clusters import provided_clustering
    with patch("trex.live_tick.cluster_evidence_results", side_effect=provided_clustering), patch("trex.live_tick.call_planner", return_value=_stub_planner()),\
         patch("trex.live_tick.call_supervisor", return_value=_stub_sup()):
        summary = run_live_tick(
            arc, target, tick_id="t1", tick_id_int=1,
            elapsed_wall_h=0, remaining_wall_h=48,
            cfg=LiveTickConfig(),
        )
    # Verify by re-reading the persisted EvidenceSummary
    from trex.schemas import EvidenceSummary
    ev = list(arc.iter_records(EvidenceSummary))[-1]
    # duplicate_fraction is 1 - unique_bins/scored = 1 - 3/5 = 2/5.
    # top_bin_share below is the single-bin collapse signal.
    assert ev.duplicate_fraction == 2 / 5
    # top_bin_share: FS_A 3/5
    assert ev.top_bin_share == 3 / 5
    assert ev.top_bin_sample_count == 5
    assert ev.strict_su_sample_count == 5


def test_near_miss_count_computed(tmp_path: Path):
    """near-miss = exactly 1 strict-axis fails. Complexa thresholds:
    pLDDT>=90 (near margin 5), iPAE<=0.226 (near margin 0.05), scRMSD<1.5 (near margin 0.3).
    'fail' label requires deficit > margin."""
    arc = Archive(tmp_path / "a2")
    # Use distinct near-miss clusters so both observations count.
    arc.append(_r("r1", iPAE=0.45, fb="NM_A"))   # iPAE fail (deficit 0.22 > margin 0.05)
    arc.append(_r("r2", iPAE=0.50, fb="NM_B"))   # iPAE fail (deficit 0.27 > margin 0.05)
    arc.append(_r("r3", pLDDT=92, iPAE=0.20, scRMSD=1.3))  # strict pass (all axes)
    arc.append(_r("r4", pLDDT=65, iPAE=0.80, scRMSD=1.3))  # pLDDT + iPAE both fail
    target = TargetConstraint(target_id="t1", target_class="c")
    with patch("trex.live_tick.call_planner", return_value=_stub_planner()),\
         patch("trex.live_tick.call_supervisor", return_value=_stub_sup()):
        run_live_tick(arc, target, tick_id="t1", tick_id_int=1,
                      elapsed_wall_h=0, remaining_wall_h=48, cfg=LiveTickConfig())
    from trex.schemas import EvidenceSummary
    ev = list(arc.iter_records(EvidenceSummary))[-1]
    # r1 and r2 are exactly 1-axis (iPAE) fail in DISTINCT basins → 2
    # r3 is strict pass → not near_miss; r4 is 2-axis fail → joint_fail
    assert ev.near_miss_count == 2


@pytest.mark.usefixtures("structural_campaign_profile")
def test_near_miss_count_structurally_deduped(tmp_path: Path):
    """Repeated observations of the same near-miss structure count once."""
    arc = Archive(tmp_path / "a2dedup")
    arc.append(_r("r1", iPAE=0.45, fb="SAME", canonical=True))
    arc.append(_r("r2", iPAE=0.50, fb="SAME", canonical=True))   # same basin
    arc.append(_r("r3", iPAE=0.47, fb="SAME", canonical=True))   # same basin
    target = TargetConstraint(target_id="t1", target_class="c")
    from dataclasses import replace
    from trex.tests.fixtures.provided_clusters import provided_clustering
    def same_near_miss_pool(request):
        # This test explicitly authors three observations in one near-miss basin.
        mapping = {"r1": "SAME", "r2": "SAME", "r3": "SAME"}
        assert {row.result_id for row in request.results} == set(mapping)
        for row in request.results:
            row.bins["foldseek_near_miss"] = mapping[row.result_id]
        return replace(provided_clustering(request), near_miss_dedup_status="ok",
                       near_miss_dedup_coverage=1.0, near_miss_cluster_by_result_id=mapping)
    with patch("trex.live_tick.cluster_evidence_results", side_effect=same_near_miss_pool), patch("trex.live_tick.call_planner", return_value=_stub_planner()),\
         patch("trex.live_tick.call_supervisor", return_value=_stub_sup()):
        run_live_tick(arc, target, tick_id="t1", tick_id_int=1,
                      elapsed_wall_h=0, remaining_wall_h=48, cfg=LiveTickConfig())
    from trex.schemas import EvidenceSummary
    ev = list(arc.iter_records(EvidenceSummary))[-1]
    assert ev.near_miss_count == 1, "3 near-misses in one basin = 1 distinct near-miss"




@pytest.mark.usefixtures("structural_campaign_profile")
def test_su_dedup_uses_foldseek_bins(tmp_path: Path):
    """5 strict-pass results, 3 in same FS bin → SU=3 (3 distinct bins),
    not naive 5."""
    arc = Archive(tmp_path / "a4")
    arc.append(_r("s1", fb="FS_A", canonical=True))  # strict
    arc.append(_r("s2", fb="FS_A", canonical=True))  # strict, same bin
    arc.append(_r("s3", fb="FS_A", canonical=True))  # strict, same bin
    arc.append(_r("s4", fb="FS_B", canonical=True))  # strict, new bin
    arc.append(_r("s5", fb="FS_C", canonical=True))  # strict, new bin
    target = TargetConstraint(target_id="t1", target_class="c")
    from dataclasses import replace
    from trex.tests.fixtures.provided_clusters import provided_clustering
    def supplied_untrusted_clusters(request):
        # Archived labels test arithmetic, not a successful structure run.
        return replace(provided_clustering(request), foldseek_su_status="error",
            foldseek_su_coverage=0.0)
    with patch("trex.live_tick.cluster_evidence_results", side_effect=supplied_untrusted_clusters), patch("trex.live_tick.call_planner", return_value=_stub_planner()),\
         patch("trex.live_tick.call_supervisor", return_value=_stub_sup()):
        summary = run_live_tick(
            arc, target, tick_id="t1", tick_id_int=1,
            elapsed_wall_h=0, remaining_wall_h=48, cfg=LiveTickConfig(),
        )
    # run_su_count_delta (the window count) = 3 (FS_A + FS_B + FS_C, not naive 5):
    # SU dedup correctly uses the foldseek bins.
    from trex.schemas import EvidenceSummary
    ev = list(arc.iter_records(EvidenceSummary))[-1]
    assert ev.run_su_count_delta == 3
    # Missing trusted structural clusters prevent productive-state credit.
    assert summary["evidence"]["state_label"] is None  # Evidence-only does not invent a Planner assessment.
