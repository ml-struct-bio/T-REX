"""Decision-aware budget/deadline admission, not a Bayesian VOI estimator."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from .contracts import CandidateEvidenceCard, DecisionOutcome, DecisionRequest, PortfolioState, finite_nonnegative
from .portfolio import evidence_hash
from .profiles import TaskBundle


@dataclass(frozen=True)
class AdmissionBudget:
    total_gpu_hours: float
    spent_gpu_hours: float
    committed_gpu_hours: float
    protected_gpu_hours: float
    now: datetime
    deadline: datetime | None = None

    def __post_init__(self) -> None:
        for name in ("total_gpu_hours", "spent_gpu_hours", "committed_gpu_hours", "protected_gpu_hours"):
            finite_nonnegative(getattr(self, name), name)
        for instant in (self.now, self.deadline):
            if instant is not None and (instant.tzinfo is None or instant.utcoffset() is None):
                raise ValueError("Admission timestamps must have explicit timezones")


def admit_requests(
    bundle: TaskBundle,
    state: PortfolioState,
    requests: list[DecisionRequest],
    budget: AdmissionBudget,
    *,
    available_capabilities: set[str],
    pending_work_keys: set[str] | None = None,
) -> dict:
    if state.bundle_sha256 != bundle.sha256:
        raise ValueError("Portfolio belongs to a different task bundle")
    known = {entry.candidate_id for entry in (*state.ranked, *state.backups)}
    objectives = {objective.name: objective for objective in bundle.objectives}
    capabilities = {row["objective"]: row for row in bundle.capability_report()}
    seen = set(pending_work_keys or ())
    remaining = budget.total_gpu_hours - budget.spent_gpu_hours - budget.committed_gpu_hours - budget.protected_gpu_hours
    reserved, seconds_reserved, rows = 0.0, 0.0, []
    for request in requests:
        reasons = []
        if request.based_on_snapshot != state.snapshot_id or request.bundle_sha256 != bundle.sha256:
            reasons.append("stale_snapshot_or_task_profile")
        if request.candidate_id is not None and request.candidate_id not in known:
            reasons.append("unknown_candidate")
        objective = objectives.get(request.objective_id)
        if request.objective_id is not None and objective is None:
            reasons.append("unknown_objective")
        if any(name not in bundle.states for name in request.state_ids):
            reasons.append("unknown_state")
        if objective is not None:
            if not set(request.state_ids).issubset(objective.states):
                reasons.append("state_outside_objective")
            if request.action in {"evaluate", "refilter"} and capabilities[objective.name]["status"] != "supported":
                reasons.append("unsupported_measurement_conditions")
        if request.action != "stop" and request.capability_id not in available_capabilities:
            reasons.append("unavailable_capability")
        if request.work_key in seen:
            reasons.append("duplicate_or_pending_work")
        if any(result.alternative_candidate_id is not None and result.alternative_candidate_id not in known
               for result in request.possible_results):
            reasons.append("unknown_alternative")
        if request.action in {"evaluate", "refilter", "compare"} and all(
            result.action == "retain" for result in request.possible_results
        ):
            reasons.append("no_declared_decision_consequence")
        if request.action != "stop" and request.cost_gpu_hours > remaining - reserved + 1e-12:
            reasons.append("protected_budget")
        seconds = 0 if request.action == "stop" else request.wall_seconds_bound + request.queue_seconds_bound
        try:
            finish = budget.now + timedelta(seconds=seconds_reserved + seconds)
        except OverflowError:
            finish = None
            reasons.append("invalid_time_estimate")
        deadline_feasible = request.action == "stop" or (finish is not None and (budget.deadline is None or finish <= budget.deadline))
        if not deadline_feasible:
            reasons.append("deadline")
        accepted = not reasons
        if accepted:
            reserved += request.cost_gpu_hours
            seconds_reserved += seconds
            seen.add(request.work_key)
        rows.append({"request_id": request.request_id, "work_key": request.work_key,
                     "action": request.action, "accepted_for_review": accepted,
                     "deadline_feasible_under_estimate": deadline_feasible,
                     "estimated_finish": finish.isoformat() if finish is not None else None, "reasons": reasons})
    return {"schema": "trex.decision-admission.v1", "snapshot_id": state.snapshot_id,
            "reserved_gpu_hours": reserved, "remaining_unreserved_gpu_hours": remaining - reserved,
            "decisions": rows, "execution_authorized": False,
            "interpretation": "Ordered decision proposals, conservatively scheduled serially. "
                              "No probabilities or numerical VOI inferred. Actual dispatch requires "
                              "the existing Check+Build, runtime receipts, and live budget reservation."}


def decision_outcome(
    request: DecisionRequest,
    before: PortfolioState,
    after: PortfolioState,
    *,
    execution_status: str,
    interpretation: str,
    evidence_refs: tuple[str, ...],
    rationale: str,
    after_cards: list[CandidateEvidenceCard] | None = None,
) -> DecisionOutcome:
    if request.based_on_snapshot != before.snapshot_id:
        raise ValueError("Outcome does not reference the request's original portfolio")
    if request.bundle_sha256 != before.bundle_sha256 or before.bundle_sha256 != after.bundle_sha256:
        raise ValueError("Task/policy changes require a new decision request")
    if interpretation != "not_assessed":
        if after_cards is None or evidence_hash(after_cards) != after.evidence_sha256:
            raise ValueError("Scientific interpretation requires the exact after-snapshot evidence cards")
        candidates = {request.candidate_id} if request.candidate_id is not None else {card.candidate_id for card in after_cards}
        if request.action == "compare":
            candidates.update(result.alternative_candidate_id for result in request.possible_results)
        valid_refs = {
            reference
            for entry in (*after.ranked, *after.backups) if entry.candidate_id in candidates
            for name, evidence in entry.objectives.items()
            if request.objective_id is None or name == request.objective_id
            for reference in evidence.evidence_refs
        }
        matching_refs = {observation.reference_id for card in after_cards if card.candidate_id in candidates
                         for observation in card.observations if observation.status == "computed"
                         and (not request.state_ids or observation.state_id in request.state_ids)}
        if not evidence_refs or not set(evidence_refs).issubset(valid_refs & matching_refs):
            raise ValueError("Outcome evidence does not match the requested candidate/state/objective")
        previous_refs = {reference for entry in (*before.ranked, *before.backups)
                         for evidence in entry.objectives.values() for reference in evidence.evidence_refs}
        if request.action in {"evaluate", "refilter", "generate"} and not set(evidence_refs) - previous_refs:
            raise ValueError("A completed computation must cite new observations, not recycled evidence")
    before_selection = [(entry.candidate_id, entry.rank, entry.inclusion_status) for entry in before.ranked]
    after_selection = [(entry.candidate_id, entry.rank, entry.inclusion_status) for entry in after.ranked]
    return DecisionOutcome(request.request_id, execution_status, interpretation, evidence_refs,
                           before.snapshot_id, after.snapshot_id, before_selection != after_selection, rationale)
