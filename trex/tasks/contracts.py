"""Versioned evidence, portfolio, and decision contracts for any target/task."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from .metrics import metric_for
from .profiles import digest, identifier, mapping, sequence, text


RISK_DIMENSIONS = ("sequence", "structure", "site", "mechanism", "lineage", "prediction")
EVIDENCE_STATUSES = {"computed", "not_evaluated", "failed", "unsupported", "not_applicable"}


def content_hash(value: Any) -> str:
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False))


def sha256(value: str, location: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{location}: expected lowercase SHA256")
    return value


def finite_nonnegative(value: float, location: str) -> float:
    try:
        valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{location}: expected a finite nonnegative number")
    return float(value)


def items(value: Any, location: str) -> tuple:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{location}: expected an array")
    return tuple(value)


def construct(record_type, raw: dict, location: str):
    payload = mapping(raw, set(record_type.__dataclass_fields__), location)
    try:
        return record_type(**payload)
    except (TypeError, KeyError) as exc:
        raise ValueError(f"Invalid {location}: {exc}") from exc


@dataclass(frozen=True)
class Observation:
    reference_id: str
    sequence_sha256: str
    state_id: str
    state_sha256: str
    metric: str
    protocol_id: str
    protocol_sha256: str
    status: str
    value: float | None
    unit: str
    artifact_path: str | None = None
    artifact_sha256: str | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        text(self.reference_id, "observation.reference_id")
        identifier(self.state_id, "observation.state_id")
        sha256(self.sequence_sha256, "observation.sequence_sha256")
        sha256(self.state_sha256, "observation.state_sha256")
        sha256(self.protocol_sha256, "observation.protocol_sha256")
        text(self.protocol_id, "observation.protocol_id")
        metric = metric_for(self.metric)
        if self.unit != metric.unit or self.status not in EVIDENCE_STATUSES:
            raise ValueError("Observation units/status do not match the metric contract")
        if self.status == "computed":
            metric.validate(self.value)
        else:
            if self.value is not None:
                raise ValueError("Noncomputed evidence requires a reason and a null value")
            text(self.reason, "observation.reason")
        if (self.artifact_path is None) != (self.artifact_sha256 is None):
            raise ValueError("Artifact paths and hashes must be supplied together")
        if self.artifact_sha256 is not None:
            sha256(self.artifact_sha256, "observation.artifact_sha256")
            text(self.artifact_path, "observation.artifact_path", limit=10000)


@dataclass(frozen=True)
class RiskTag:
    dimension: str
    group: str
    evidence_refs: tuple[str, ...]
    basis: str = "inferred"

    def __post_init__(self) -> None:
        if self.dimension not in RISK_DIMENSIONS or self.basis not in {"observed", "inferred", "reviewed"}:
            raise ValueError("Invalid risk dimension/basis")
        identifier(self.group, "risk.group")
        if not items(self.evidence_refs, "risk.evidence_refs") or any(not isinstance(reference, str) or not reference for reference in self.evidence_refs):
            raise ValueError("A risk group requires evidence references; it is not a measured correlation")


@dataclass(frozen=True)
class CandidateEvidenceCard:
    candidate_id: str
    sequence: str
    sequence_sha256: str
    observations: tuple[Observation, ...]
    lineage_id: str | None = None
    risks: tuple[RiskTag, ...] = ()
    eligibility: str = "unknown"
    eligibility_refs: tuple[str, ...] = ()
    canonical_strict: bool | None = None
    experimental_status: str = "unmeasured"
    schema: str = "trex.candidate-evidence.v1"
    sources: tuple[dict, ...] = ()

    def __post_init__(self) -> None:
        identifier(self.candidate_id, "candidate_id")
        sequence(self.sequence, "candidate.sequence")
        if self.sequence_sha256 != digest(self.sequence):
            raise ValueError("Candidate sequence/hash mismatch")
        if self.schema != "trex.candidate-evidence.v1":
            raise ValueError("Unsupported candidate evidence schema")
        if self.eligibility not in {"eligible", "ineligible", "unknown"}:
            raise ValueError("Invalid candidate eligibility")
        if self.eligibility != "unknown" and not self.eligibility_refs:
            raise ValueError("Eligibility decisions require provenance")
        if any(not isinstance(reference, str) or not reference for reference in items(self.eligibility_refs, "eligibility_refs")):
            raise ValueError("Eligibility references must be nonempty strings")
        if self.canonical_strict is not None and type(self.canonical_strict) is not bool:
            raise ValueError("canonical_strict must be boolean or null")
        if self.experimental_status != "unmeasured":
            raise ValueError("Experimental results require a separate measured-outcome contract")
        if self.lineage_id is not None:
            identifier(self.lineage_id, "lineage_id")
        for source in self.sources:
            mapping(source, {"result_id", "parent_ids", "method", "config", "config_sha256", "artifact_path",
                             "artifact_sha256", "state_id", "origin"}, "candidate source")
            if source.get("config") is not None:
                if not isinstance(source["config"], dict) or content_hash(source["config"]) != source.get("config_sha256"):
                    raise ValueError("Source configuration/hash mismatch")
            text(source.get("result_id"), "source.result_id")
            text(source.get("artifact_path"), "source.artifact_path", limit=10000)
            sha256(source.get("artifact_sha256"), "source.artifact_sha256")
            text(source.get("method"), "source.method")
            identifier(source.get("state_id"), "source.state_id")
        identities = set()
        for observation in self.observations:
            if observation.sequence_sha256 != self.sequence_sha256:
                raise ValueError("Evidence evaluated a different binder sequence")
            identity = (observation.reference_id, observation.state_id, observation.metric)
            if identity in identities:
                raise ValueError("Duplicate observation reference for a state/metric")
            identities.add(identity)

    @classmethod
    def from_dict(cls, raw: dict) -> CandidateEvidenceCard:
        payload = dict(mapping(raw, set(cls.__dataclass_fields__), "candidate"))
        payload["observations"] = tuple(construct(Observation, value, "observation")
                                        for value in items(payload.get("observations", []), "observations"))
        payload["risks"] = tuple(construct(RiskTag, {**mapping(value, set(RiskTag.__dataclass_fields__), "risk"),
                                                    "evidence_refs": items(value.get("evidence_refs", []), "risk.evidence_refs")}, "risk")
                                 for value in items(payload.get("risks", []), "risks"))
        payload["eligibility_refs"] = items(payload.get("eligibility_refs", []), "eligibility_refs")
        payload["sources"] = items(payload.get("sources", []), "sources")
        try:
            return cls(**payload)
        except TypeError as exc:
            raise ValueError(f"Invalid candidate evidence card: {exc}") from exc


@dataclass(frozen=True)
class ObjectiveEvidence:
    status: str
    value: float | None
    unit: str
    missing_states: tuple[str, ...]
    evidence_refs: tuple[str, ...]


@dataclass(frozen=True)
class PortfolioEntry:
    candidate_id: str
    sequence_sha256: str
    rank: int
    inclusion_status: str
    required_computations_complete: bool
    eligibility: str
    objectives: dict[str, ObjectiveEvidence]


@dataclass(frozen=True)
class ObjectiveCoverage:
    selected_count: int
    computed_count: int
    incomplete_count: int
    unsupported_count: int
    experimental_status: str = "unmeasured"


@dataclass(frozen=True)
class CorrelatedRisk:
    dimension: str
    group: str
    members: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    interpretation: str = "shared_failure_exposure_not_estimated_correlation"


@dataclass(frozen=True)
class UnresolvedDecision:
    candidate_id: str
    objective_id: str
    missing_states: tuple[str, ...]
    decision_boundary: str
    alternative_candidate_ids: tuple[str, ...]


@dataclass(frozen=True)
class PortfolioState:
    bundle_sha256: str
    evidence_sha256: str
    ranked: tuple[PortfolioEntry, ...]
    backups: tuple[PortfolioEntry, ...]
    coverage: dict[str, ObjectiveCoverage]
    correlated_risks: tuple[CorrelatedRisk, ...]
    unresolved_decisions: tuple[UnresolvedDecision, ...]
    excluded: dict[str, str]
    missing_risk_dimensions: dict[str, tuple[str, ...]]
    policy_version: str = "lexicographic-evidence-v1"
    schema: str = "trex.portfolio-state.v1"

    @property
    def snapshot_id(self) -> str:
        return content_hash(asdict(self))

    def as_dict(self) -> dict:
        return {**asdict(self), "snapshot_id": self.snapshot_id}


@dataclass(frozen=True)
class Consequence:
    outcome: str
    criterion: str
    action: str
    alternative_candidate_id: str | None = None

    def __post_init__(self) -> None:
        if self.outcome not in {"supportive", "unfavorable", "inconclusive"}:
            raise ValueError("Invalid decision consequence outcome")
        if self.action not in {"reconsider", "replace", "retain", "expand", "stop"}:
            raise ValueError("Invalid consequence action")
        text(self.criterion, "consequence.criterion")


@dataclass(frozen=True)
class DecisionRequest:
    based_on_snapshot: str
    bundle_sha256: str
    action: str
    question: str
    candidate_id: str | None
    objective_id: str | None
    state_ids: tuple[str, ...]
    uncertainty: str
    possible_results: tuple[Consequence, ...]
    cost_gpu_hours: float
    cost_source: str
    wall_seconds_bound: float
    queue_seconds_bound: float
    capability_id: str
    evidence_refs: tuple[str, ...] = ()
    schema: str = "trex.decision-request.v1"

    def __post_init__(self) -> None:
        sha256(self.based_on_snapshot, "request.based_on_snapshot")
        sha256(self.bundle_sha256, "request.bundle_sha256")
        if self.schema != "trex.decision-request.v1":
            raise ValueError("Unsupported decision request schema")
        if self.action not in {"generate", "evaluate", "refilter", "compare", "stop"}:
            raise ValueError("Unsupported campaign action")
        # A deterministic, source-specific canonical AF2 refilter may assess a
        # generated pose whose sequence is excluded from portfolio selection.
        # It must still name the archived source result and objective/state.
        source_only_af2 = (self.action == "refilter" and self.candidate_id is None
                           and self.capability_id == "structure_refilter"
                           and len(self.evidence_refs) == 1)
        if self.action in {"evaluate", "refilter"} and (
                (not self.candidate_id and not source_only_af2)
                or not self.objective_id or not self.state_ids):
            raise ValueError("Evaluation/refilter requests need a candidate, objective and states")
        if self.candidate_id is not None:
            identifier(self.candidate_id, "request.candidate_id")
        if len(self.state_ids) != len(set(self.state_ids)):
            raise ValueError("Repeated request state")
        for value, location in ((self.question, "question"), (self.uncertainty, "uncertainty"),
                                (self.cost_source, "cost_source"), (self.capability_id, "capability_id")):
            text(value, f"request.{location}")
        for location in ("cost_gpu_hours", "wall_seconds_bound", "queue_seconds_bound"):
            finite_nonnegative(getattr(self, location), location)
        outcomes = [result.outcome for result in self.possible_results]
        if (self.action in {"evaluate", "refilter", "compare"} or outcomes) and (
            len(outcomes) != 3 or set(outcomes) != {"supportive", "unfavorable", "inconclusive"}
        ):
            raise ValueError("Specify exactly three result-contingent consequences")
        if self.action in {"generate", "evaluate", "refilter"} and self.wall_seconds_bound <= 0:
            raise ValueError("Worker actions need a positive wall-time estimate")
        if self.action == "stop" and self.cost_gpu_hours != 0:
            raise ValueError("Stop does not reserve new worker compute")

    @property
    def request_id(self) -> str:
        return content_hash(asdict(self))

    @property
    def work_key(self) -> str:
        return content_hash({"bundle": self.bundle_sha256, "action": self.action,
                             "candidate": self.candidate_id, "objective": self.objective_id,
                             "states": sorted(self.state_ids), "capability": self.capability_id})

    @classmethod
    def from_dict(cls, raw: dict) -> DecisionRequest:
        payload = dict(mapping(raw, set(cls.__dataclass_fields__), "decision_request"))
        payload["state_ids"] = items(payload.get("state_ids", []), "request.state_ids")
        payload["evidence_refs"] = items(payload.get("evidence_refs", []), "request.evidence_refs")
        payload["possible_results"] = tuple(construct(Consequence, value, "consequence")
                                              for value in items(payload.get("possible_results", []), "possible_results"))
        try:
            return cls(**payload)
        except TypeError as exc:
            raise ValueError(f"Invalid decision request: {exc}") from exc


@dataclass(frozen=True)
class DecisionOutcome:
    request_id: str
    execution_status: str
    interpretation: str
    evidence_refs: tuple[str, ...]
    portfolio_before: str
    portfolio_after: str | None
    decision_changed: bool | None
    rationale: str
    schema: str = "trex.decision-outcome.v1"

    def __post_init__(self) -> None:
        sha256(self.request_id, "outcome.request_id")
        sha256(self.portfolio_before, "outcome.portfolio_before")
        if self.portfolio_after is not None:
            sha256(self.portfolio_after, "outcome.portfolio_after")
        if self.schema != "trex.decision-outcome.v1":
            raise ValueError("Unsupported decision outcome schema")
        if self.execution_status not in {"completed", "failed", "cancelled"}:
            raise ValueError("Invalid execution status")
        if self.interpretation not in {"supportive", "unfavorable", "inconclusive", "not_assessed"}:
            raise ValueError("Invalid scientific interpretation")
        if self.execution_status != "completed" and self.interpretation != "not_assessed":
            raise ValueError("Execution failure/cancellation is not biological evidence")
        if self.interpretation != "not_assessed" and not self.evidence_refs:
            raise ValueError("Scientific interpretation requires observations")
        if self.decision_changed is not None and type(self.decision_changed) is not bool:
            raise ValueError("decision_changed must be boolean or null")
        if self.decision_changed is not None and self.portfolio_after is None:
            raise ValueError("Decision comparison needs an after snapshot")
        text(self.rationale, "outcome.rationale")


@dataclass(frozen=True)
class TaskEvent:
    event_id: str
    bundle_sha256: str
    kind: str
    payload: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        sha256(self.bundle_sha256, "event.bundle_sha256")
        if self.kind not in {"candidate_evidence", "portfolio", "request", "outcome", "admission", "execution", "queue"}:
            raise ValueError("Invalid task event kind")
        schemas = {"candidate_evidence": "trex.candidate-evidence.v1", "portfolio": "trex.portfolio-state.v1",
                   "request": "trex.decision-request.v1", "outcome": "trex.decision-outcome.v1",
                   "admission": "trex.decision-admission.v1", "execution": "trex.task-execution.v1",
                   "queue": "trex.task-queue.v1"}
        if not isinstance(self.payload, dict) or self.payload.get("schema") != schemas[self.kind]:
            raise ValueError("Task event payload does not match its kind")
        if self.event_id != content_hash({"bundle": self.bundle_sha256, "kind": self.kind, "payload": self.payload}):
            raise ValueError("Task event content/hash mismatch")
