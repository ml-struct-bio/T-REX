"""Planner output validation on five synthetic campaign-evidence cases.

Requires an existing LLM endpoint. No molecular backend is run.
Use python -m benchmarks.llm_validation.planner_validation --help for options.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from trex.planner import (
    PlannerCallConfig,
    call_planner,
)
from trex.capability_registry import default_registry
from trex.schemas import hypothesis_action_families, AxisStat, DesignExample, EvidenceSummary, JointPatternCount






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


def case_productive() -> tuple[str, EvidenceSummary]:
    e = EvidenceSummary(
        tick_id="tick_010",
        target_id="cd45_like",
        target_class="receptor_extracellular",
        elapsed_wall_h=18.0,
        remaining_wall_h=30.0,
        completed_children=42,
        pending_children=4,
        recorded_gpu_h_total=85.0,
        recent_allocated_worker_gpu_h=12.0,
        strict_count=8,

        run_su_count=6,
        run_su_count_delta=2,
        su_per_gpu_h_recent=0.17,
        duplicate_fraction=0.30,
        top_bin_share=0.40,
        axis_stats={
            "pLDDT": _axis("pLDDT", p=20, np=4, f=2, md=1.0),
            "iPAE": _axis("iPAE", p=18, np=4, f=4, md=0.05),
            "binder_scRMSD": _axis("binder_scRMSD", p=15, np=8, f=3, md=0.3),
        },
        joint_patterns=[
            JointPatternCount(("pLDDT", "iPAE"), "both_pass", 18),
            JointPatternCount(("pLDDT", "iPAE"), "both_fail", 2),
            JointPatternCount(("pLDDT", "iPAE"), "A_pass_B_fail", 4),
            JointPatternCount(("pLDDT", "iPAE"), "A_fail_B_pass", 0),
            JointPatternCount(("pLDDT", "iPAE"), "both_near_pass", 2),
        ],
        near_miss_count=6,



        state_label="productive",
        # Complexa thresholds: pLDDT>=90, iPAE<=7/31 (~0.226), scRMSD<1.5
        # productive example clearly passes strict gate
        design_examples=[_example("r_001", "complexa_beam", pLDDT=92.0, iPAE=0.18)],

    )
    return "productive_cd45_like", e


def case_rescue_rich() -> tuple[str, EvidenceSummary]:
    e = EvidenceSummary(
        tick_id="tick_012",
        target_id="betv1_like",
        target_class="allergen",
        elapsed_wall_h=20.0,
        remaining_wall_h=28.0,
        completed_children=30,
        pending_children=4,
        recorded_gpu_h_total=70.0,
        recent_allocated_worker_gpu_h=10.0,
        strict_count=2,

        run_su_count=2,
        run_su_count_delta=0,
        su_per_gpu_h_recent=0.0,
        duplicate_fraction=0.45,
        top_bin_share=0.50,
        axis_stats={
            "pLDDT": _axis("pLDDT", p=20, np=5, f=5, md=0.5),  # passes mostly
            "iPAE": _axis("iPAE", p=4, np=15, f=11, md=0.25),   # dominant fail
            "binder_scRMSD": _axis("binder_scRMSD", p=20, np=8, f=2, md=0.2),
        },
        joint_patterns=[
            JointPatternCount(("pLDDT", "iPAE"), "both_pass", 4),
            JointPatternCount(("pLDDT", "iPAE"), "both_fail", 3),
            JointPatternCount(("pLDDT", "iPAE"), "A_pass_B_fail", 13),
            JointPatternCount(("pLDDT", "iPAE"), "A_fail_B_pass", 0),
            JointPatternCount(("pLDDT", "iPAE"), "both_near_pass", 5),
        ],
        near_miss_count=18,



        state_label="rescue_rich",
        # Rescue-rich: pLDDT passes (>=90), iPAE in near-pass region (0.226-0.276)
        # — iPAE-only failure pattern, sequence redesign expected to help
        design_examples=[_example("r_betv_010", "complexa_beam", pLDDT=91.0, iPAE=0.26)],

    )
    return "rescue_rich_betv1_like", e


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


def case_ambiguous() -> tuple[str, EvidenceSummary]:
    """All three axes uncalibrated for the most-launched family."""
    e = EvidenceSummary(
        tick_id="tick_005",
        target_id="cbago_like",
        target_class="enzyme_pocket",
        elapsed_wall_h=10.0,
        remaining_wall_h=38.0,
        completed_children=15,
        pending_children=3,
        recorded_gpu_h_total=40.0,
        recent_allocated_worker_gpu_h=10.0,
        strict_count=0,

        run_su_count=0,
        run_su_count_delta=0,
        su_per_gpu_h_recent=0.0,
        duplicate_fraction=None,
        top_bin_share=None,
        axis_stats={
            "pLDDT": _axis("pLDDT", p=0, np=0, f=0, md=None),
            "iPAE": _axis("iPAE", p=0, np=0, f=0, md=None),
            "binder_scRMSD": _axis("binder_scRMSD", p=0, np=0, f=0, md=None),
        },
        joint_patterns=[],
        near_miss_count=0,



        state_label="low_evidence",
        design_examples=[],

    )
    return "ambiguous_cbago_like", e


def case_diversity_short() -> tuple[str, EvidenceSummary]:
    """Hits but redundant — diversity-improvement is the relevant axis."""
    e = EvidenceSummary(
        tick_id="tick_018",
        target_id="pdl1_like",
        target_class="checkpoint",
        elapsed_wall_h=22.0,
        remaining_wall_h=26.0,
        completed_children=35,
        pending_children=2,
        recorded_gpu_h_total=80.0,
        recent_allocated_worker_gpu_h=12.0,
        strict_count=12,
          # most are dupes
        run_su_count=4,
        run_su_count_delta=1,
        su_per_gpu_h_recent=0.08,
        duplicate_fraction=0.55,
        top_bin_share=0.78,  # single Foldseek bin dominates
        axis_stats={
            "pLDDT": _axis("pLDDT", p=24, np=3, f=2, md=0.5),
            "iPAE": _axis("iPAE", p=20, np=5, f=4, md=0.05),
            "binder_scRMSD": _axis("binder_scRMSD", p=22, np=4, f=3, md=0.2),
        },
        joint_patterns=[
            JointPatternCount(("pLDDT", "iPAE"), "both_pass", 20),
            JointPatternCount(("pLDDT", "iPAE"), "both_fail", 2),
            JointPatternCount(("pLDDT", "iPAE"), "A_pass_B_fail", 4),
            JointPatternCount(("pLDDT", "iPAE"), "A_fail_B_pass", 0),
            JointPatternCount(("pLDDT", "iPAE"), "both_near_pass", 1),
        ],
        near_miss_count=5,
          # only 2 of 4 bin types covered



        state_label="stalled",  # top_bin_share dominates
        # Productive evidence but mode-collapsed in Foldseek space:
        # strict-passing example (pLDDT>=90, iPAE<=0.226) but all in one cluster
        design_examples=[_example("r_pdl_080", "complexa_beam", pLDDT=91.0, iPAE=0.20)],

    )
    return "stalled_redundant_pdl1", e


def case_stress_max_context() -> tuple[str, EvidenceSummary]:
    """Synthetic stress EvidenceSummary with mixed methods and dense axis data,
    6 examples covering all joint patterns. Validates that the model produces
    valid JSON when the context fills closer to the LLM budget."""
    e = EvidenceSummary(
        tick_id="tick_stress",
        target_id="multi_target_stress",
        target_class="mixed",
        elapsed_wall_h=30.0,
        remaining_wall_h=18.0,
        completed_children=104,
        pending_children=8,
        recorded_gpu_h_total=250.0,
        recent_allocated_worker_gpu_h=18.0,
        strict_count=15,

        run_su_count=8,
        run_su_count_delta=1,
        su_per_gpu_h_recent=0.055,
        duplicate_fraction=0.42,
        top_bin_share=0.55,
        axis_stats={
            "pLDDT": _axis("pLDDT", p=50, np=12, f=20, md=2.5),
            "iPAE": _axis("iPAE", p=40, np=15, f=27, md=0.12),
            "binder_scRMSD": _axis("binder_scRMSD", p=45, np=20, f=17, md=0.4),
        },
        joint_patterns=[
            JointPatternCount(("pLDDT", "iPAE"), "both_pass", 35),
            JointPatternCount(("pLDDT", "iPAE"), "both_fail", 14),
            JointPatternCount(("pLDDT", "iPAE"), "A_pass_B_fail", 13),
            JointPatternCount(("pLDDT", "iPAE"), "A_fail_B_pass", 5),
            JointPatternCount(("pLDDT", "iPAE"), "both_near_pass", 8),
        ],
        near_miss_count=21,



        state_label="rescue_rich",
        design_examples=[
            # stress case: mix of strict/near-miss/fail under Complexa thresholds
            _example("r_str_001", "complexa_beam", pLDDT=92.0, iPAE=0.20),     # strict pass
            _example("r_str_002", "complexa_beam", pLDDT=75.0, iPAE=0.65, rank=1),     # both fail
            _example("r_str_003", "proteinmpnn_redesign", pLDDT=91.0, iPAE=0.26, rank=2),  # iPAE near-pass
            _example("r_str_004", "complexa_fk_steering", pLDDT=68.0, iPAE=0.70, rank=3),  # both fail
            _example("r_str_005", "complexa_mcts", pLDDT=88.0, iPAE=0.27, rank=4),          # near-pass both
        ],

    )
    return "stress_max_context", e


CASES = [
    case_productive,
    case_rescue_rich,
    case_stalled,
    case_ambiguous,
    case_diversity_short,
]


STRESS_CASES = [
    case_stress_max_context,
]


def run_smoke(args: argparse.Namespace) -> dict[str, Any]:
    if args.temperature is not None:
        raise ValueError("Claude Code CLI does not expose temperature; omit --temperature")
    cfg = PlannerCallConfig(
        model=args.model,
        base_url=args.base_url,
        max_tokens=args.max_tokens,
        enable_thinking=args.enable_thinking,
          # we want all valid outputs through for analysis
        prompt_variant=args.prompt_variant,
        temperature=args.temperature,
    )

    if args.stress_only:
        case_list = STRESS_CASES
    elif args.include_stress:
        case_list = CASES + STRESS_CASES
    else:
        case_list = CASES

    records: list[dict[str, Any]] = []
    started = time.time()
    for repeat in range(args.repeats):
        for build in case_list:
            name, evidence = build()
            tick_id_int = repeat * 100 + case_list.index(build)
            t0 = time.time()
            out = call_planner(
                evidence,
                active_hypotheses=[],
                seed_action_families=list(default_registry().capabilities),
                tick_id_int=tick_id_int,
                cfg=cfg,
            )
            elapsed = time.time() - t0
            rec = {
                "case": name,
                "repeat": repeat,
                "tick_id_int": tick_id_int,
                "elapsed_s": round(elapsed, 2),
                "valid": out.valid,
                "abstain": out.abstain,

                "fail_reason": out.fail_reason,
                "n_cards": len(out.cards),
                "card_action_families": [hypothesis_action_families(c) for c in out.cards],
                "card_descriptions": [c.description for c in out.cards],
                "card_proposals": [c.proposals for c in out.cards],
                "temperature": cfg.temperature,
                "prompt_variant": cfg.prompt_variant,
                "usage": out.usage,
            }
            if not out.valid:
                rec["raw_excerpt"] = (out.raw_text or "")[:1200]
            records.append(rec)
            print(json.dumps({k: rec[k] for k in ("case", "valid", "n_cards", "fail_reason", "elapsed_s")}))

    valid_records = [r for r in records if r["valid"]]

    summary = {
        "model": cfg.model,
        "base_url": cfg.base_url,
        "prompt_variant": cfg.prompt_variant,
        "total_calls": len(records),
        "valid_calls": len(valid_records),
        "valid_rate": (len(valid_records) / len(records)) if records else 0.0,
        "median_latency_s": (
            statistics.median([r["elapsed_s"] for r in records]) if records else None
        ),
        "wall_clock_s": round(time.time() - started, 1),
        "schema": "trex.planner-validation",
    }

    return {"summary": summary, "records": records}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="claude-cli/claude-opus-5")
    p.add_argument("--base-url", default="")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--enable-thinking", action="store_true")
    p.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Unsupported by Claude Code CLI; omit this option.",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--min-valid-rate",
        type=float,
        default=0.80,
        help="S3 acceptance threshold (default 80%%).",
    )
    p.add_argument("--fail-under", action="store_true")
    p.add_argument(
        "--prompt-variant",
        choices=["default", "terse", "fewshot", "axis_first"],
        default="default",
    )
    p.add_argument(
        "--include-stress",
        action="store_true",
        help="Include the stress max-context case after the standard 5.",
    )
    p.add_argument(
        "--stress-only",
        action="store_true",
        help="Run only the stress max-context case.",
    )
    args = p.parse_args()

    report = run_smoke(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["summary"], indent=2, sort_keys=True))

    if args.fail_under and report["summary"]["valid_rate"] < args.min_valid_rate:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
