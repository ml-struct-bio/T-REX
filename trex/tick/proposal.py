"""Planner proposal phase for one live tick.

No campaign profile has a Critic phase.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from ..archive import Archive
from ..capability_registry import default_registry
from ..critic import CriticCallConfig
from ..planner import PlannerCallConfig, build_user_prompt, planner_system_prompt
from ..schemas import (
    EvidenceSummary,
    HypothesisCard,
    LLMCallRecord,
    PlannerOutput,
    to_jsonable,
)


@dataclass(frozen=True)
class ProposalPhaseRequest:
    """Evidence, policy, and history consumed by the Planner phase."""

    archive: Archive
    evidence: EvidenceSummary
    active_hypotheses: Sequence[HypothesisCard]
    warmstart_missing_families: frozenset[str]
    warmstart_seen: bool
    unavailable_families: frozenset[str]
    planner_config: PlannerCallConfig
    tick_id: str
    tick_number: int
    reuse_prior_plan: bool
    bootstrap_seed_action_families: Sequence[str]
    critic_config: CriticCallConfig = CriticCallConfig()


@dataclass(frozen=True)
class ProposalPhaseDependencies:
    """Live-tick callbacks kept injectable for compatibility and testing."""

    call_planner: Callable[..., PlannerOutput]
    build_llm_call_record: Callable[..., LLMCallRecord]
    build_prompt_audit_snapshot: Callable[..., dict[str, Any]]


@dataclass(frozen=True)
class ProposalPhaseResult:
    """Planner decision, selected cards, audit records, and fallback state."""

    planner_output: PlannerOutput
    planner_latency_seconds: float
    hypotheses: tuple[HypothesisCard, ...]
    fallback_reason: str | None
    records_to_append: tuple[LLMCallRecord | HypothesisCard, ...]
    available_families: tuple[str, ...]
    seed_action_families: tuple[str, ...]
    # Validation rejections of this Planner output (campaign ticks only).
    rejections: tuple[dict[str, Any], ...] = ()
    critic_flags: tuple[str, ...] = ()


def run_proposal_phase(
    request: ProposalPhaseRequest,
    dependencies: ProposalPhaseDependencies,
    *,
    clock: Callable[[], float] = time.time,
) -> ProposalPhaseResult:
    """Run or reuse the Planner."""

    registry = default_registry()
    available_families = tuple(
        family
        for family in registry.feasible_families()
        if family not in request.unavailable_families
    )
    if getattr(request.evidence, "task_context", None):
        available_families = tuple(k for k, v in request.evidence.task_context["capabilities"].items() if v["executable"])
    from ..campaign_profiles import goal_profile
    goal_profile()  # profile validation: raises on ``legacy`` or an unknown value

    should_seed_warmstart = (
        request.evidence.completed_children == 0
        and not request.warmstart_seen
    )
    seed_action_families = (
        tuple(
            family
            for family in request.bootstrap_seed_action_families
            if family in request.warmstart_missing_families
        )
        if should_seed_warmstart
        else ()
    )
    active_hypothesis_payloads = [to_jsonable(h) for h in request.active_hypotheses]
    planner_user_payload = build_user_prompt(
        request.evidence,
        active_hypothesis_payloads,
        list(seed_action_families),
        available_families=list(available_families),
    )
    if not request.reuse_prior_plan:
        from ..planner import hand_off_user_prompt
        hand_off_user_prompt(planner_user_payload, request.evidence, active_hypothesis_payloads,
                             list(seed_action_families), list(available_families))
    # The reconstructed pre-pack text uses the same campaign-scoped template the call sends.
    planner_prompt_text = (planner_system_prompt(campaign_context=getattr(request.evidence, "task_context", None))
                           + "\n" + planner_user_payload)

    planner_started_at = clock()
    if request.reuse_prior_plan:
        planner_output = PlannerOutput(
            valid=True,
            abstain=False,

            fail_reason=None,
            cards=list(request.active_hypotheses),
            rationale="[evidence-skip] reused prior cards (signature unchanged)",
            raw_text="[evidence-skip]",
            usage={},
        )
        planner_latency_seconds = 0.0
    else:
        planner_output = dependencies.call_planner(
            request.evidence,
            active_hypotheses=active_hypothesis_payloads,
            seed_action_families=list(seed_action_families),
            tick_id_int=request.tick_number,
            cfg=request.planner_config,
            available_families=list(available_families),
        )
        planner_latency_seconds = clock() - planner_started_at

    records_to_append: list[LLMCallRecord | HypothesisCard] = [
        dependencies.build_llm_call_record(
            "planner",
            tick_id=request.tick_id,
            cfg_model=request.planner_config.model,
            prompt_text=planner_prompt_text,
            raw_text=planner_output.raw_text,
            valid=planner_output.valid,
            fail_reason=planner_output.fail_reason,

            abstain=planner_output.abstain,
            fallback=not planner_output.valid,
            latency_s=planner_latency_seconds,
            usage={**planner_output.usage, "invoked": not request.reuse_prior_plan},
            prompt_audit=dependencies.build_prompt_audit_snapshot(
                request.evidence,
                role="planner",
                available_families=list(available_families),
                # Campaign Planner inputs never carry seed families; record what was sent.
                seed_action_families=[],
                active_hypothesis_count=len(request.active_hypotheses),
            ),
        )
    ]
    if not request.reuse_prior_plan:
        records_to_append.extend(planner_output.cards)
        if (planner_output.assessment_updates and planner_output.valid
                and planner_output.usage.get("resolved_model_status") == "verified"):
            from ..assessment_memory import commit_updates, COMMITTED_UPDATES
            from dataclasses import replace
            commit_rejections = []
            # Commit against the latest record and accepted call history, including
            # questions omitted from the bounded recent-card display.
            _, committed = commit_updates(planner_output.assessment_updates,
                request.archive.iter_records(HypothesisCard),
                calls=request.archive.iter_records(LLMCallRecord),
                archive_id=(getattr(request.evidence, "task_context", None) or {}).get("archive_id"),
                author_call_id=records_to_append[0].call_id, created_at=clock(), rejections=commit_rejections)
            commit_usage = {}
            if committed:
                commit_usage[COMMITTED_UPDATES] = committed
            if commit_rejections:
                commit_usage['assessment_commit_rejections'] = commit_rejections
            if commit_usage:
                planner_output.usage.update(commit_usage)
                records_to_append[0] = replace(records_to_append[0], provider_usage={
                    **records_to_append[0].provider_usage, **commit_usage})

    planner_should_fallback = (
        not planner_output.valid
        or not planner_output.cards
    )
    hypotheses = tuple(
        request.active_hypotheses
        if planner_should_fallback
        else planner_output.cards
    )
    if planner_should_fallback:
        hypotheses = ()  # No stale scientific action authority on LLM failure.
    if not planner_output.valid:
        fallback_reason = planner_output.fail_reason or "planner_invalid"
    elif not planner_output.cards:
        fallback_reason = "planner_empty_cards"
    else:
        fallback_reason = planner_output.fail_reason

    rejections: list[dict[str, Any]] = []
    if not request.reuse_prior_plan:
        verified = planner_output.usage.get("resolved_model_status") == "verified"
        for item in planner_output.usage.get("card_rejections", []) if planner_output.valid else []:
            rejections.append({"code": "card_schema_invalid", "reason": item["reason"],
                               "subject_kind": "planner_card", "subject_local_id": f"card[{item['index']}]",
                               "details": {"card_index": item["index"], "card_sha256": item["card_sha256"]}})
        drops = planner_output.usage.get("evidence_reference_drops") if planner_output.valid else None
        if drops and verified:
            # Dropped citation strings, with reasons, as one receipt the model sees next.
            from ..execution.control_actions import CITATION_DROP_CODE, citation_drop_reason
            rejections.append({"code": CITATION_DROP_CODE, "reason": citation_drop_reason(drops),
                               "subject_kind": "planner_output", "subject_local_id": "output",
                               "details": {"evidence_reference_drops": drops}})
        fail = str(planner_output.fail_reason or "")
        if verified and not planner_output.valid and fail.startswith(("schema_fail", "materialize_fail")):
            rejections.append({"code": "planner_output_invalid", "reason": fail,
                               "subject_kind": "planner_output", "subject_local_id": "output"})
        from ..decision_rule_profiles import a5x_decision_rules
        if verified and not planner_output.valid and fail == "parse_fail" and a5x_decision_rules():
            # Structural campaigns: an unparseable response is re-asked once (live_tick's bounded,
            # provider-budgeted re-invocation), with this receipt in previous_rejections.
            rejections.append({"code": "planner_output_unparseable",
                               "reason": "parse_fail: the response was not one JSON object; return the JSON "
                                         "object only",
                               "subject_kind": "planner_output", "subject_local_id": "output"})

    return ProposalPhaseResult(
        planner_output=planner_output,
        planner_latency_seconds=planner_latency_seconds,
        hypotheses=hypotheses,
        fallback_reason=fallback_reason,
        records_to_append=tuple(records_to_append),
        available_families=available_families,
        seed_action_families=seed_action_families,
        rejections=tuple(rejections),
        critic_flags=(),
    )


__all__ = [
    "ProposalPhaseDependencies",
    "ProposalPhaseRequest",
    "ProposalPhaseResult",
    "run_proposal_phase",
]
