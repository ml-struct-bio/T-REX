"""Stable, JSON-serializable live-tick output projections."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from ..schemas import launch_status_is_selected
from ..schemas import (
    ActionCandidate,
    EvidenceSummary,
    LaunchDecision,
    PlannerOutput,
    SupervisorOutput,
)


def build_evidence_only_summary(
    *,
    tick_id: str,
    target_id: str,
    evidence: EvidenceSummary,
    all_result_count: int,
    window_result_count: int,
    strict_total: int,
    strict_window: int,
) -> dict[str, Any]:
    """Return the monitoring payload used by evidence-only controller probes."""

    summary = {
        "tick_id": tick_id,
        "target_id": target_id,
        "evidence": {
            "state_label": evidence.state_label,
            "n_all_results": all_result_count,
            "n_window_results": window_result_count,
            "strict_total": strict_total,
            "strict_window": strict_window,
            "elapsed_wall_h": evidence.elapsed_wall_h,
            "remaining_wall_h": evidence.remaining_wall_h,
            "allocated_worker_gpu_h_total": evidence.allocated_worker_gpu_h_total,
            "run_su_per_allocated_worker_gpu_h_total": (
                evidence.run_su_per_allocated_worker_gpu_h_total
            ),
            "run_su_count": evidence.run_su_count,
            "run_su_count_delta": evidence.run_su_count_delta,
            "gpu_h_since_last_su": evidence.gpu_h_since_last_su,
            "top_bin_share": evidence.top_bin_share,
            "duplicate_fraction": evidence.duplicate_fraction,
            "near_miss_count": evidence.near_miss_count,
        },
        "evidence_only": True,
    }
    from ..diversity_profile import su_tm_threshold
    profile_su_tm = su_tm_threshold(getattr(evidence, "structural_diversity_profile", "legacy") or "legacy")
    if profile_su_tm is not None:
        summary["evidence"]["structural_tm_score"] = profile_su_tm
    return summary


@dataclass(frozen=True)
class LiveTickSummaryRequest:
    """All values exposed in the stable user-facing full-tick summary."""

    tick_id: str
    target_id: str
    evidence: EvidenceSummary
    all_result_count: int
    window_result_count: int
    strict_total: int
    strict_window: int
    planner_output: PlannerOutput
    planner_latency_seconds: float
    candidates: Sequence[ActionCandidate]
    supervisor_output: SupervisorOutput
    supervisor_latency_seconds: float
    selector_debug: dict[str, Any]
    launches: Sequence[LaunchDecision]
    fallback_reason: str | None
    # Critic guard inputs; always empty (campaigns run no Critic).
    critic_enabled: bool = False
    critic_flags: Sequence[str] = ()
    planner_assessment: dict[str, Any] | None = None


def build_live_tick_summary(request: LiveTickSummaryRequest) -> dict[str, Any]:
    """Return the stable full-tick CLI/controller payload."""

    evidence = request.evidence
    candidates = request.candidates
    supervisor_output = request.supervisor_output
    planner_output = request.planner_output
    selector_debug = request.selector_debug
    launches = request.launches
    from ..campaign_profiles import goal_profile
    goal_profile()  # profile validation: raises on ``legacy`` or an unknown value
    return {
        "tick_id": request.tick_id,
        "target_id": request.target_id,
        "evidence": {
            "state_label": planner_output.state_label,
            "state_assessment_source": (request.planner_assessment or {}).get("source_call"),
            "n_all_results": request.all_result_count,
            "n_window_results": request.window_result_count,
            "strict_total": request.strict_total,
            "strict_window": request.strict_window,
            "axis_pass_counts": {
                axis: stats.pass_count
                for axis, stats in evidence.axis_stats.items()
            },
        },
        "planner": {
            "valid": planner_output.valid,
            "abstain": planner_output.abstain,
            "fail_reason": planner_output.fail_reason,
            "n_cards": len(planner_output.cards),
            "latency_s": round(request.planner_latency_seconds, 2),
        },
        "candidates": {
            "n_total": len(candidates),
            "n_feasible": len(candidates),
            "by_family": {
                family: sum(
                    1
                    for candidate in candidates
                    if candidate.method_family == family
                )
                for family in {
                    candidate.method_family for candidate in candidates
                }
            },
        },
        "supervisor": {
            "valid": supervisor_output.valid,
            "n_decisions": len(supervisor_output.candidate_decisions),
            "latency_s": round(request.supervisor_latency_seconds, 2),
        },
        "selector": {
            "source": selector_debug["source"],
            "clamp_log": selector_debug["clamp_log"],
            "quotas": selector_debug["quotas_final"],
            **{key: selector_debug[key] for key in ("stop_reason", "ranked_without_continue")
               if key in selector_debug},
            "n_launched": sum(
                1 for launch in launches if launch_status_is_selected(launch.status)
            ),
            "n_rejected": sum(
                1 for launch in launches if launch.status == "rejected"
            ),
        },
        "fallback_used": request.fallback_reason is not None,
        "fallback_reason": request.fallback_reason,
    }


__all__ = [
    "LiveTickSummaryRequest",
    "build_evidence_only_summary",
    "build_live_tick_summary",
]
