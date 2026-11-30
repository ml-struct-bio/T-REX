"""Synthetic campaign evidence used by deterministic regression tests."""
from __future__ import annotations
from trex.schemas import AxisStat, DesignExample, EvidenceSummary, JointPatternCount





def _axis(name: str, *, p: int, np: int, f: int, md: float | None) -> AxisStat:
    return AxisStat(
        pass_count=p,
        near_pass_count=np,
        fail_count=f,
        median_raw=None,
        median_deficit=md,
        calibration_status="provisional",
        n=p + np + f,
    )


def _example(rid: str, fam: str, *, pLDDT: float, iPAE: float, rank: int = 0) -> DesignExample:
    # deficits computed against Complexa strict-success thresholds
    # (single source: success_criteria.STRICT_SUCCESS)
    from trex.success_criteria import STRICT_SUCCESS
    return DesignExample(
        result_id=rid,
        family=fam,
        selected_as={"recent_pattern": rank},
        dominant_deficit_axis=None,
        metrics={"pLDDT": pLDDT, "iPAE": iPAE},
        axis_deficits={
            "pLDDT": max(0.0, STRICT_SUCCESS["pLDDT"][0] - pLDDT),
            "iPAE": max(0.0, iPAE - STRICT_SUCCESS["iPAE"][0]),
        },
        joint_pattern_label=None,
    )


def case_stalled() -> tuple[str, EvidenceSummary]:
    e = EvidenceSummary(
        tick_id="tick_015",
        target_id="sc2rbd_like",
        target_class="viral_rbd",

        elapsed_wall_h=24.0,
        remaining_wall_h=24.0,
        completed_children=22,
        pending_children=3,
        recorded_gpu_h_total=60.0,
        recent_allocated_worker_gpu_h=14.0,
        strict_count=0,

        run_su_count=0,
        run_su_count_delta=0,
        su_per_gpu_h_recent=0.0,
        duplicate_fraction=0.65,
        top_bin_share=0.80,
        axis_stats={
            "pLDDT": _axis("pLDDT", p=4, np=4, f=14, md=8.0),
            "iPAE": _axis("iPAE", p=4, np=4, f=14, md=0.30),
            "binder_scRMSD": _axis("binder_scRMSD", p=10, np=6, f=6, md=0.5),
        },
        joint_patterns=[
            JointPatternCount(("pLDDT", "iPAE"), "both_pass", 2),
            JointPatternCount(("pLDDT", "iPAE"), "both_fail", 12),
            JointPatternCount(("pLDDT", "iPAE"), "A_pass_B_fail", 2),
            JointPatternCount(("pLDDT", "iPAE"), "A_fail_B_pass", 2),
            JointPatternCount(("pLDDT", "iPAE"), "both_near_pass", 4),
        ],
        near_miss_count=1,



        state_label="stalled",
        # Stalled: both pLDDT (<<90, deficit >5) and iPAE (>>0.226, deficit >0.05) fail
        design_examples=[
            _example("r_sc2_021", "complexa_beam", pLDDT=70.0, iPAE=0.65),
            _example("r_sc2_022", "complexa_beam", pLDDT=72.0, iPAE=0.62, rank=1),
        ],

    )
    return "stalled_sc2rbd_like", e
