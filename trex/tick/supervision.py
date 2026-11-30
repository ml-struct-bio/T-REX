"""Supervisor context, decision, and fallback phase for one live tick."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from ..schemas import (
    ActionCandidate,
    EvidenceSummary,
    HypothesisCard,
    LLMCallRecord,
    SupervisorOutput,
)
from ..supervisor import (
    supervisor_system_prompt,
    SupervisorCallConfig,
    build_user_prompt,
)


@dataclass(frozen=True)
class SupervisionPhaseRequest:
    """Inputs of one supervision phase: the Supervisor prompt carries the evidence,
    hypotheses and candidates."""

    evidence: EvidenceSummary
    hypotheses: Sequence[HypothesisCard]
    candidates: Sequence[ActionCandidate]
    planner_fallback_reason: str | None
    supervisor_config: SupervisorCallConfig
    tick_id: str
    reuse_prior_plan: bool
    reuse_mode_mixture: Mapping[str, float] | None
    planner_assessment: dict[str, Any] | None = None


@dataclass(frozen=True)
class SupervisionPhaseDependencies:
    """Injectable calls and audit constructors used by supervision."""

    call_supervisor: Callable[..., SupervisorOutput]
    build_llm_call_record: Callable[..., LLMCallRecord]
    build_prompt_audit_snapshot: Callable[..., dict[str, Any]]


@dataclass(frozen=True)
class SupervisionPhaseResult:
    """Supervisor output, its fallback reason and the call record."""

    supervisor_output: SupervisorOutput
    supervisor_latency_seconds: float
    fallback_reason: str | None
    llm_call_record: LLMCallRecord


def run_supervision_phase(
    request: SupervisionPhaseRequest,
    dependencies: SupervisionPhaseDependencies,
    *,
    clock: Callable[[], float] = time.time,
    source_hypotheses: list[HypothesisCard] | None = None,
    observation_inputs=None,
    skip_empty: bool = False,
) -> SupervisionPhaseResult:
    """Run, reuse, or deterministically derive one Supervisor decision."""

    hypotheses = list(request.hypotheses)
    candidates = list(request.candidates)
    presented_hypotheses = source_hypotheses if source_hypotheses is not None else hypotheses
    supervisor_user_payload = (
        build_user_prompt(
            request.evidence,
            presented_hypotheses,
            candidates,
            **({"observation_inputs": observation_inputs} if observation_inputs else {}),
            **({"planner_assessment": request.planner_assessment} if request.planner_assessment else {}),
        )
        if not skip_empty and ((hypotheses and candidates) or getattr(request.evidence, "task_context", None))
        else ""
    )
    # The reconstructed pre-pack text uses the same campaign-scoped template the call sends.
    supervisor_prompt_text = (supervisor_system_prompt(
        campaign_context=getattr(request.evidence, "task_context", None)) + "\n" + supervisor_user_payload)

    supervisor_started_at = clock()
    supervisor_invoked = False
    if skip_empty:
        supervisor_output = SupervisorOutput(
            valid=True, abstain=False, fail_reason=None, mode_mixture={}, candidate_decisions=[],
            rationale="No candidate, evaluation input or work requiring review.",
            raw_text="", usage={"skip_reason": "no_decision_required"},
        )
        supervisor_latency_seconds = 0.0
    elif (not getattr(request.evidence, "task_context", None) and
            (not candidates or not hypotheses)):
        supervisor_output = SupervisorOutput(
            valid=False,
            abstain=True,

            fail_reason="no_hypotheses_or_candidates",
            mode_mixture={},
            candidate_decisions=[],
            rationale="",
            raw_text="",
            usage={},
        )
        supervisor_latency_seconds = 0.0
    elif request.reuse_prior_plan and request.reuse_mode_mixture:
        supervisor_output = SupervisorOutput(
            valid=True,
            abstain=False,

            fail_reason=None,
            mode_mixture=dict(request.reuse_mode_mixture),
            candidate_decisions=[],
            rationale=(
                "[evidence-skip] reused prior mode_mixture "
                "(signature unchanged)"
            ),
            raw_text="[evidence-skip]",
            usage={},
        )
        supervisor_latency_seconds = 0.0
    else:
        supervisor_invoked = True
        supervisor_output = dependencies.call_supervisor(
            request.evidence,
            hypotheses,
            candidates,
            cfg=request.supervisor_config,
            **({"source_hypotheses": source_hypotheses} if source_hypotheses is not None else {}),
            **({"observation_inputs": observation_inputs} if observation_inputs else {}),
            **({"planner_assessment": request.planner_assessment} if request.planner_assessment else {}),
        )
        supervisor_latency_seconds = clock() - supervisor_started_at

    llm_call_record = dependencies.build_llm_call_record(
        "supervisor",
        tick_id=request.tick_id,
        cfg_model=request.supervisor_config.model,
        prompt_text=supervisor_prompt_text,
        raw_text=supervisor_output.raw_text,
        valid=supervisor_output.valid,
        fail_reason=supervisor_output.fail_reason,

        abstain=supervisor_output.abstain,
        fallback=not supervisor_output.valid or supervisor_output.abstain,
        latency_s=supervisor_latency_seconds,
        # Campaign control/abstention calls may have no candidates. Invocation
        # is the executed call branch, not scientific success or pool cardinality.
        # Transport attempt_count separately records actual provider attempts.
        usage={**supervisor_output.usage, "invoked": supervisor_invoked},
        prompt_audit=dependencies.build_prompt_audit_snapshot(
            request.evidence,
            role="supervisor",
            **({"planner_assessment_source": request.planner_assessment["source_call"]}
               if request.planner_assessment else {}),
            hypothesis_count=len(hypotheses),
            candidate_count=len(candidates),
        ),
    )

    if not supervisor_output.valid or supervisor_output.abstain:
        fallback_reason = (
            supervisor_output.fail_reason or "supervisor_invalid"
        )
    elif not skip_empty and request.planner_fallback_reason in {
        "planner_invalid",
        "planner_empty_cards",
    }:
        fallback_reason = request.planner_fallback_reason
    else:
        fallback_reason = None

    return SupervisionPhaseResult(
        supervisor_output=supervisor_output,
        supervisor_latency_seconds=supervisor_latency_seconds,
        fallback_reason=fallback_reason,
        llm_call_record=llm_call_record,
    )


__all__ = [
    "SupervisionPhaseDependencies",
    "SupervisionPhaseRequest",
    "SupervisionPhaseResult",
    "run_supervision_phase",
]
