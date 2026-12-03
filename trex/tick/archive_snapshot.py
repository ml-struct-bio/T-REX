"""Read-only archive inputs and bounded history for one live tick.

This module keeps archive traversal out of the scientific-tick composition
root. It does not append records or make policy decisions: callers receive a
typed snapshot and explicitly decide when any derived records are persisted.
"""

from __future__ import annotations
from ..schemas import launch_status_is_selected
from ..dispatch_outcomes import is_dispatch_deferred, dispatch_recorded_reason
from ..execution.artifact_paths import WORKER_RECEIPT_NAME, artifact_directory
from ..schemas import hypothesis_matches_target

from copy import deepcopy
import json
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence, TypedDict

from ..archive import Archive
# index_actions_by_spawned_result lives in evidence.attribution; re-exported here.
from ..evidence.attribution import index_actions_by_spawned_result
from ..schemas import (
    ActionCandidate,
    DispatchRecord,
    EvidenceSummary,
    HypothesisCard,
    LLMCallRecord,

    LaunchDecision,
    ResultRecord,
    SupervisorDecision,
)


class TrajectoryLaunch(TypedDict):
    """Compact launch configuration included in one trajectory entry."""

    family: str
    key_knobs: list[str]
    config_delta: dict[str, Any]


class TickTrajectoryEntry(TypedDict):
    """Bounded prior-tick context shown to the Planner."""

    tick_id: str
    planner_assessment: dict | None
    strict_count: int
    run_su_count: int
    run_su_count_delta: int | None
    near_miss_count: int
    n_launches: int
    dominant_family: str | None
    launches: list[TrajectoryLaunch]


@dataclass(frozen=True)
class TickArchiveSnapshot:
    """Append-order-preserving records needed to compose one live tick."""

    target_results: tuple[ResultRecord, ...]
    actions: tuple[ActionCandidate, ...]
    latest_target_hypotheses: tuple[HypothesisCard, ...]
    active_hypotheses: tuple[HypothesisCard, ...]
    evidence_records: tuple[EvidenceSummary, ...]
    prior_target_evidence: tuple[EvidenceSummary, ...]
    launched_decisions: tuple[LaunchDecision, ...]
    dispatch_records: tuple[DispatchRecord, ...]
    supervisor_decisions: tuple[SupervisorDecision, ...]
    llm_call_records: tuple[LLMCallRecord, ...]
    spawning_action_by_result_id: Mapping[str, ActionCandidate]


@dataclass(frozen=True)
class WarmstartCoverage:
    """Observed and still-required deterministic cold-start families."""

    completed_families: frozenset[str]
    missing_families: frozenset[str]
    seen: bool


def _target_hypothesis_views(
    hypotheses: Sequence[HypothesisCard],
    *,
    target_id: str,
    archive_target_id: str | None = None,
) -> tuple[
    tuple[HypothesisCard, ...],
    tuple[HypothesisCard, ...],
]:
    """Reproduce the archive's latest-row and active-memory projections."""

    latest_by_id: dict[str, tuple[int, HypothesisCard]] = {}
    for archive_index, hypothesis in enumerate(hypotheses):
        if hypothesis_matches_target(hypothesis, target_id, archive_target_id=archive_target_id):
            latest_by_id[hypothesis.hypothesis_id] = (
                archive_index,
                hypothesis,
            )

    latest_target_hypotheses = tuple(
        hypothesis for _, hypothesis in latest_by_id.values()
    )

    ordered = sorted(latest_by_id.values(),
                     key=lambda item: (item[0], item[1].tick_created), reverse=True)
    return latest_target_hypotheses, tuple(card for _, card in ordered[:8])


def load_tick_archive_snapshot(
    archive: Archive,
    target_id: str,
    *,
    borrow_history: bool = False,
) -> TickArchiveSnapshot:
    """Load pre-tick inputs; the live tick only reads prior evidence and call records.

    Other callers get independently mutable records by default. Result records
    always belong to the caller because clustering annotates their bins.
    """
    from ..campaign_profiles import goal_profile
    goal_profile()  # profile validation: raises on ``legacy`` or an unknown value
    # Zero-cost restart-recovery marker rows (written by recoveries before the
    # sidecar index) are not results; under campaign profiles they never enter
    # evidence windows, strategy feedback or method health.
    target_results = tuple(
        result
        for result in archive.iter_records(ResultRecord)
        if result.target_id == target_id
        and not (result.bins or {}).get("recovered_dispatch_id")
    )
    actions = tuple(archive.iter_records(ActionCandidate))
    hypotheses = tuple(archive.iter_records(HypothesisCard))
    (
        latest_target_hypotheses,
        active_hypotheses,
    ) = _target_hypothesis_views(hypotheses, target_id=target_id, archive_target_id=archive.hypothesis_target_id)
    launched_decisions = tuple(
        decision
        for decision in archive.iter_records(LaunchDecision)
        if launch_status_is_selected(decision.status)
    )
    evidence_records = tuple(archive.iter_records(EvidenceSummary, copy_records=not borrow_history))

    return TickArchiveSnapshot(
        target_results=target_results,
        actions=actions,
        latest_target_hypotheses=latest_target_hypotheses,
        active_hypotheses=active_hypotheses,
        evidence_records=evidence_records,
        prior_target_evidence=tuple(
            evidence
            for evidence in evidence_records
            if evidence.target_id == target_id
        ),
        launched_decisions=launched_decisions,
        dispatch_records=tuple(archive.iter_records(DispatchRecord)),
        supervisor_decisions=tuple(
            archive.iter_records(SupervisorDecision)
        ),
        llm_call_records=tuple(archive.iter_records(LLMCallRecord, copy_records=not borrow_history)),
        spawning_action_by_result_id=index_actions_by_spawned_result(
            actions,
            target_results,
        ),
    )


def resolve_warmstart_coverage(
    *,
    actions: Sequence[ActionCandidate],
    launched_decisions: Sequence[LaunchDecision],
    required_families: Iterable[str],
    unavailable_families: Iterable[str] = (),
) -> WarmstartCoverage:
    """Return deterministic cold-start family coverage from archived launches."""

    unavailable = set(unavailable_families)
    required = {
        family for family in required_families if family not in unavailable
    }
    action_family_by_id = {
        action.candidate_id: action.method_family for action in actions
    }
    completed = {
        action_family_by_id.get(decision.candidate_id, "")
        for decision in launched_decisions
        if decision.candidate_id.startswith("warmstart_")
    }
    completed.discard("")
    missing = required - completed
    return WarmstartCoverage(
        completed_families=frozenset(completed),
        missing_families=frozenset(missing),
        seen=not missing,
    )


def build_recent_tick_trajectory(
    *,
    prior_evidence: Sequence[EvidenceSummary],
    actions: Sequence[ActionCandidate],
    dispatch_records: Sequence[DispatchRecord],
    max_ticks: int = 20,
    llm_call_records: Sequence[LLMCallRecord] = (),
    archive_id: str | None = None,
) -> tuple[TickTrajectoryEntry, ...]:
    """Build bounded state/family/config history from realized dispatches."""

    action_by_candidate_id = {
        action.candidate_id: action for action in actions
    }
    started_actions_by_tick: dict[str, list[ActionCandidate]] = {}
    for dispatch in dispatch_records:
        if dispatch.status != "started":
            continue
        action = action_by_candidate_id.get(dispatch.candidate_id)
        if action is not None:
            started_actions_by_tick.setdefault(dispatch.tick_id, []).append(
                action
            )

    from ..state_assessment import for_evidence, index_calls_by_evidence
    calls_by_ref = index_calls_by_evidence(llm_call_records) if archive_id and prior_evidence else {}
    trajectory: list[TickTrajectoryEntry] = []
    for evidence in prior_evidence[-max_ticks:]:
        launches: list[TrajectoryLaunch] = []
        for action in started_actions_by_tick.get(evidence.tick_id, []):
            config_delta = action.config_delta or {}
            key_knobs = sorted(config_delta)
            launches.append({
                "family": action.method_family,
                "key_knobs": key_knobs,
                "config_delta": {
                    key: config_delta[key] for key in key_knobs
                },
            })

        family_counts: dict[str, int] = {}
        for launch in launches:
            family = launch["family"]
            family_counts[family] = family_counts.get(family, 0) + 1
        dominant_family = (
            max(family_counts, key=family_counts.__getitem__)
            if family_counts
            else None
        )
        assessment = for_evidence(evidence, archive_id, calls_by_ref=calls_by_ref) if archive_id else None
        trajectory.append({
            "tick_id": evidence.tick_id,
            "planner_assessment": assessment,
            "strict_count": evidence.strict_count,
            "run_su_count": evidence.run_su_count,
            "run_su_count_delta": evidence.run_su_count_delta,
            "near_miss_count": evidence.near_miss_count,
            "n_launches": len(launches),
            "dominant_family": dominant_family,
            "launches": launches,
        })
    return tuple(trajectory)


def build_work_records(actions, dispatch_records, launches=(), *, selected_candidate_ids=None, now=None,
                                    interrupted_candidate_ids=(), current_work=None):
    """Bounded action/dispatch/receipt join; incomplete work is not an outcome.

    Keep the proposed config distinct from the adapter's effective launch config.
    A historical 'started' event alone does not establish current liveness.
    """
    now = time.time() if now is None else now
    from ..execution.worker_accounting import dispatch_launch_key
    dispatch_records = list(dispatch_records)
    dispatches = {d.candidate_id: d for d in dispatch_records}
    dispatch_by_id = {d.dispatch_id: d for d in dispatch_records}
    selected = {d.candidate_id for d in launches if launch_status_is_selected(d.status)}
    interrupted_candidate_ids = set(interrupted_candidate_ids)
    current = (current_work or {}).get("items", {})
    by_id = {a.candidate_id: a for a in actions}
    current_ids = [cid for cid, item in current.items()
                   if item.get("status") in {"running", "queued"}]
    recent_ids = list(by_id) if selected_candidate_ids is None else list(selected_candidate_ids)
    ordered = list(dict.fromkeys([*current_ids, *recent_ids]))
    rows = []
    for cid in ordered:
        action = by_id.get(cid)
        if action is None:
            item = current.get(cid, {})
            rows.append({"candidate_id": cid,
                         **({"current_status": item["status"]} if item.get("status") else {}),
                         "family": item.get("family"),
                         **({"dispatch_id": item["dispatch_id"]}
                            if item.get("dispatch_id") else {}),
                         **({"execution": {"worker_launch_key": item["worker_launch_key"], "identity_status": "recorded"}}
                            if item.get("worker_launch_key") else {}),
                         "state": "source_unavailable", "requested_config": None})
            continue
        from ..evidence.route_ledger import candidate_route_id
        try:  # The route_ledger's requested-setup identity of this action (one owner).
            route = candidate_route_id(action)
        except (AttributeError, TypeError, ValueError):
            route = None  # null = attribution unavailable, as in route_ledger
        row = {"candidate_id": action.candidate_id, "family": action.method_family,
               "requested_config": deepcopy(action.config_delta),
               "route_id": route,
               "state": "selected_not_started" if action.candidate_id in selected else "proposed"}
        dispatch = dispatches.get(action.candidate_id)
        current_dispatch_id = current.get(action.candidate_id, {}).get("dispatch_id")
        if current_dispatch_id:
            dispatch = dispatch_by_id.get(current_dispatch_id)
            if dispatch is not None and dispatch.candidate_id != action.candidate_id:
                dispatch = None
            if dispatch is None:
                row.update(dispatch_id=current_dispatch_id, state="dispatch_record_unavailable")
        if dispatch is not None:
            row["dispatch_id"] = dispatch.dispatch_id
            execution_key = dispatch_launch_key(dispatch)
            if execution_key:
                row["execution"] = {"worker_launch_key": execution_key, "identity_status": "recorded"}
            row["system_reason"] = deepcopy(dispatch_recorded_reason(dispatch))
            row["state"] = (
                "dispatch_deferred" if is_dispatch_deferred(dispatch) else
                "started_completion_unknown" if dispatch.status == "started" else "failed"
            )
            progress = getattr(dispatch, "progress_path", None)
            output = getattr(dispatch, "output_dir", None)
            directory = artifact_directory(output_dir=output, progress_path=progress)
            if directory is not None and not is_dispatch_deferred(dispatch):
                for name in ("launch_configuration.json", WORKER_RECEIPT_NAME):
                    path = directory / name
                    try:
                        if path.stat().st_size > 65536:
                            continue
                        data = json.loads(path.read_text())
                        if not isinstance(data, dict) or data.get("candidate_id") != action.candidate_id:
                            continue
                        if name == "launch_configuration.json":
                            if execution_key is None or data.get("worker_launch_key") != execution_key:
                                continue
                            row["effective_config"] = data.get("effective_config", {})
                            if "phase_workload" in data:
                                row["phase_workload"] = data["phase_workload"]
                        elif (isinstance(data.get("dispatch_record"), dict)
                              and (data["dispatch_record"].get("dispatch_id") == dispatch.dispatch_id
                                   or (execution_key is not None and data.get("worker_launch_key") == execution_key))
                              and data.get("started_at") == getattr(dispatch, "worker_started_at", None)
                              and data.get("started_at") is not None):
                            code = data.get("return_code")
                            if type(code) is int and dispatch.status == "started":
                                row["state"] = "completed" if code == 0 else "failed"
                            elif dispatch.status == "started" and 0 <= now - float(data.get("observed_at", 0)) <= 120:
                                row["state"] = "running_at_last_observation"
                            row["observed_at"] = data.get("observed_at")
                    except (OSError, ValueError, TypeError):
                        continue
            if action.candidate_id in interrupted_candidate_ids:
                row["state"] = "operator_interrupted"
        if action.candidate_id in current:
            item = current[action.candidate_id]
            row["current_status"] = item["status"]
            if item.get("worker_launch_key"):
                row["execution"] = {"worker_launch_key": item["worker_launch_key"], "identity_status": "recorded"}
        rows.append(row)
    return {"scope": "current_controller_work_and_recent_archived_actions",
            "current_observed_at": (current_work or {}).get("observed_at"),
            "total_actions": len(actions), "omitted_actions": max(0, len(actions) - sum(r["candidate_id"] in by_id for r in rows)),
            "interpretation": "Current rows come first; historical candidate selection is explicit. current_status is Controller worker occupancy or queue membership at current_observed_at, not GPU utilization. state is separately recorded dispatch/receipt evidence. No Controller snapshot means current status is unknown. Latest recorded dispatch per shown candidate; older events remain in the archive and prior summary snapshots. system_reason belongs to that dispatch_id. Missing configurations are unknown, not untried. Proposed/selected/deferred work is not tested work. A deferral is not a failed experiment. Completion is process completion, not scientific success.",
            "entries": rows}



__all__ = [
    "TickArchiveSnapshot",
    "TickTrajectoryEntry",
    "TrajectoryLaunch",
    "WarmstartCoverage",
    "build_recent_tick_trajectory",
    "index_actions_by_spawned_result",
    "load_tick_archive_snapshot",
    "resolve_warmstart_coverage",

]
