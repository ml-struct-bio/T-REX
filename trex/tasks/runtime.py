"""Portfolio projection and fail-closed reservations over an existing Archive.

Offline task tools only (``trex task``): the campaign controller refuses
``TREX_POLICY_MODE=task_portfolio``, so no campaign run reaches this module.
"""

from __future__ import annotations


import fcntl
import json
import math
import os
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .contracts import Consequence, DecisionRequest, TaskEvent, content_hash, finite_nonnegative
from .control import active_control, bind_target
from .decisions import AdmissionBudget, admit_requests
from .evidence import cards_from_archive
from .journal import record_event
from .portfolio import build_portfolio, prefix_report, selection_sensitivity


@contextmanager
def locked(root):
    with (Path(root) / "task_execution.lock").open("a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield


def execution_rows(archive, control):
    latest = {}
    for event in archive.iter_records(TaskEvent):
        if event.bundle_sha256 == control.bundle.sha256 and event.kind == "execution":
            latest[event.payload["candidate_id"]] = event.payload
    if archive.read_skip_counts():
        raise ValueError("Unreadable archive prevents safe task execution")
    return latest


def effective_pending_limit(control):
    """Reservations cannot exceed the worker GPUs assigned to this process."""
    raw = os.environ.get("TREX_WORKER_GPUS", "")
    if not raw:
        return control.max_pending
    workers = raw.split(",")
    if any(not worker.isascii() or not worker.isdigit() for worker in workers) or len(set(workers)) != len(workers):
        raise ValueError("TREX_WORKER_GPUS must list distinct GPU indices")
    return min(control.max_pending, len(workers))


def ledger(archive, control):
    from ..schemas import ResultRecord

    rows = execution_rows(archive, control)
    spent, charges, seen = 0.0, {}, set()
    for result in archive.iter_records(ResultRecord):
        if result.result_id in seen:
            continue
        seen.add(result.result_id)
        spent += finite_nonnegative(result.gpu_h, "archived GPU cost")
        for parent in result.parent_ids:
            if parent in rows:
                charges[parent] = charges.get(parent, 0.0) + result.gpu_h
    committed = 0.0
    for candidate_id, row in rows.items():
        if row["status"] in {"reserved", "started", "uncertain"}:
            committed += max(0.0, row["reserved_gpu_hours"] - charges.get(candidate_id, 0.0))
        else:
            spent += max(0.0, row.get("actual_gpu_hours", 0.0) - charges.get(candidate_id, 0.0))
    return {"spent_gpu_hours": spent, "committed_gpu_hours": committed,
            "protected_gpu_hours": control.protected_gpu_hours, "total_gpu_hours": control.budget_gpu_hours,
            "remaining_gpu_hours": control.budget_gpu_hours - spent - committed - control.protected_gpu_hours,
            "remaining_evaluation_gpu_hours": control.budget_gpu_hours - spent - committed,
            "pending": sum(row["status"] in {"reserved", "started", "uncertain"} for row in rows.values()),
            "max_pending": effective_pending_limit(control),
            "work_keys": sorted({row["work_key"] for row in rows.values()}), "rows": rows}


def snapshot(archive, control, *, persist=True):
    cards, source = cards_from_archive(control.bundle, archive.root)
    state = build_portfolio(control.bundle, cards)
    if persist:
        payload = {"schema": "trex.task-snapshot.v1", "portfolio": state.as_dict(),
                   "cards": [asdict(card) for card in cards], "source": source,
                   "prefix_report": prefix_report(state, control.bundle.prefix_sizes)}
        with tempfile.NamedTemporaryFile(mode="w", dir=archive.root, prefix=".task_snapshot_", delete=False) as handle:
            json.dump(payload, handle, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(handle.name, archive.root / "task_snapshot.json")
        record_event(archive.root, control.bundle.sha256, "portfolio", state)
    return state, cards


def projection(archive, target_id):
    control = active_control()
    if control.bundle.states[control.bundle.primary_state].target_id != target_id:
        raise ValueError("Portfolio projection requested for another target")
    state, cards = snapshot(archive, control)
    budget = ledger(archive, control)
    queue = evaluation_queue(archive, control, state, budget, cards=cards)
    from ..schemas import ActionCandidate
    source_ids = {source["result_id"] for card in cards for source in card.sources}
    pending_actions = [{"action_id": action.candidate_id, "parent_result_id": action.parent_result_id,
                        "method_family": action.method_family}
                       for action in archive.iter_records(ActionCandidate)
                       if action.parent_result_id in source_ids and action.candidate_id not in budget["rows"]][:64]
    return {"policy": "task_portfolio", "snapshot_id": state.snapshot_id,
            "bundle": control.bundle.prompt_view(),
            "ranked": [asdict(entry) for entry in state.ranked[:40]],
            "backups": [asdict(entry) for entry in state.backups[:12]],
            "coverage": {name: asdict(value) for name, value in state.coverage.items()},
            "correlated_risks": [asdict(risk) for risk in state.correlated_risks[:24]],
            "unresolved_decisions": [asdict(decision) for decision in state.unresolved_decisions[:40]],
            "missing_risk_dimensions": dict(list(state.missing_risk_dimensions.items())[:40]),
            "ranking_sensitivity": selection_sensitivity(control.bundle, cards),
            "candidate_evidence": [{"candidate_id": card.candidate_id, "canonical_strict": card.canonical_strict,
                                    "source_result_ids": [source["result_id"] for source in card.sources],
                                    "evidence_refs": sorted({observation.reference_id for observation in card.observations})}
                                   for card in cards if card.candidate_id in {entry.candidate_id for entry in state.ranked[:40]}],
            "budget": {key: value for key, value in budget.items() if key not in {"rows", "work_keys"}},
            "evaluation_queue": queue,
            "pending_actions": pending_actions,
            "deadline_utc": control.deadline.isoformat(), "generation_stop_utc": control.generation_stop.isoformat(),
            "executable_evaluations": ["structure_refilter:primary_state:canonical_AF2"],
            "limitations": ["Other target-state execution requires separate qualification.",
                            "Mechanistic and experimental binding outcomes remain unmeasured."],
            "actions": {}}


def evaluation_queue(archive, control, state, budget, *, cards=None):
    from ..schemas import ActionCandidate
    if cards is None:
        state, cards = snapshot(archive, control, persist=False)
    source_status = _source_evaluation_status(
        archive, control, state, cards, budget, list(archive.iter_records(ActionCandidate)))
    source_waiting = sum(not row["active"] and not row["exhausted"] for row in source_status)
    waiting = {entry.candidate_id for entry in (*state.ranked, *state.backups)
               if any(control.bundle.primary_state in evidence.missing_states
                      for evidence in entry.objectives.values())}
    first_seen = {}
    for event in archive.iter_records(TaskEvent):
        if event.bundle_sha256 == control.bundle.sha256 and event.kind == "queue":
            first_seen.setdefault(event.payload["candidate_id"], event.payload["first_seen_at"])
    now = time.time()
    for candidate_id in sorted(waiting - first_seen.keys()):
        first_seen[candidate_id] = now
        record_event(archive.root, control.bundle.sha256, "queue",
                     {"schema": "trex.task-queue.v1", "candidate_id": candidate_id, "first_seen_at": now})
    oldest = max((now - first_seen[candidate_id] for candidate_id in waiting), default=0.0)
    active = {row.get("sequence_candidate_id") for row in budget["rows"].values()
              if row["family"] == "structure_refilter" and row["status"] in {"reserved", "started", "uncertain"}}
    source_by_card = {}
    for row in source_status:
        source_by_card.setdefault(row["card"].candidate_id, []).append(row)
    exhausted = {candidate_id for candidate_id in waiting - active
                 if source_by_card.get(candidate_id)
                 and all(row["exhausted"] for row in source_by_card[candidate_id])}
    actionable = waiting - exhausted
    evaluation_cap = (control.action_caps_s.get("structure_refilter", 0) + 60) / 3600
    debt = max(len(actionable - active), source_waiting) * evaluation_cap
    active_generation = sum(row["status"] in {"reserved", "started", "uncertain"}
                            and row["family"] != "structure_refilter" for row in budget["rows"].values())
    reserve_evaluation_slot = bool(actionable) and active_generation >= max(0, budget["max_pending"] - 1)
    paused = bool(source_waiting) or (bool(actionable) and (
        len(actionable) >= control.max_unevaluated_candidates
        or oldest >= control.evaluation_max_wait_s
        or debt >= budget["remaining_gpu_hours"]
        or reserve_evaluation_slot))
    completed = [row for row in budget["rows"].values()
                 if row["family"] == "structure_refilter" and row["status"] == "completed"]
    failed = [row for row in budget["rows"].values()
              if row["family"] == "structure_refilter" and row["status"] == "failed"]
    evaluation_hours = sum(row.get("actual_gpu_hours", 0) for row in completed + failed)
    reasons = []
    if source_waiting:
        reasons.append("per_structure_evaluation_pending")
    if reserve_evaluation_slot:
        reasons.append("evaluation_slot_reservation")
    if actionable and len(actionable) >= control.max_unevaluated_candidates:
        reasons.append("unevaluated_candidate_limit")
    if actionable and oldest >= control.evaluation_max_wait_s:
        reasons.append("evaluation_wait_limit")
    if actionable and debt >= budget["remaining_gpu_hours"]:
        reasons.append("evaluation_debt_exceeds_available_budget")
    return {"unevaluated_candidates": len(waiting), "actionable_unevaluated_candidates": len(actionable),
            "unevaluated_native_structures": source_waiting, "oldest_wait_seconds": max(0.0, oldest),
            "native_structures_missing_metrics": len(source_status),
            "active_source_evaluations": sum(row["active"] for row in source_status),
            "exhausted_source_ids": [row["source"]["result_id"] for row in source_status if row["exhausted"]],
            "evaluated_candidates": len(state.ranked) + len(state.backups) - len(waiting),
            "active_evaluations": len(active), "completed_evaluation_jobs": len(completed),
            "failed_evaluation_jobs": len(failed), "generation_paused": paused,
            "pause_reasons": reasons, "exhausted_candidate_count": len(exhausted),
            "exhausted_candidate_ids": sorted(exhausted)[:40],
            "protected_evaluation_debt_gpu_hours": debt,
            "evaluation_worker_gpu_hours": evaluation_hours,
            "completed_evaluation_jobs_per_gpu_hour": len(completed) / evaluation_hours if evaluation_hours else None,
            "interpretation": "Sequence-level portfolio coverage and source-level four-metric AF2 coverage are tracked separately. Queue age starts at first task observation."}


def request_for(candidate, control, state, cards, *, hypothesis_index=None, archive_id=None, observation_inputs=None):
    from ..candidate_hypotheses import candidate_purpose, candidate_evidence_refs
    family = candidate.method_family
    if family not in control.action_caps_s or False:
        return None
    if candidate.parent_result_id is None:
        if family in {"structure_refilter", "esmfold2_full", "esmfold2_fast"}:
            return None
        action, card, objective, states = "generate", None, None, ()
        uncertainty = "Whether this qualified route adds a contender addressing the current portfolio gaps"
    elif family == "esmfold2_full":
        if not candidate.candidate_id.startswith("assess_esmfold2_"):
            return None
        card = next((card for card in cards if any(source["result_id"] == candidate.parent_result_id
                                                  for source in card.sources)), None)
        known = {entry.candidate_id for entry in (*state.ranked, *state.backups)}
        if card is None or card.eligibility == "ineligible" or card.candidate_id not in known:
            return None
        action, objective, states = "compare", None, (control.bundle.primary_state,)
        uncertainty = ("Whether an independent full ESMFold2 refold supports this source pose; "
                       "advisory evidence only, with no canonical AF2 or SU credit")
    else:
        card = next((card for card in cards if any(source["result_id"] == candidate.parent_result_id
                                                  for source in card.sources)), None)
        source_specific = candidate.candidate_id.startswith("task_eval_src_")
        if card is None or (card.eligibility == "ineligible" and not source_specific):
            return None
        from ..refilter_roles import is_canonical_score_conversion
        if family != "structure_refilter" or not is_canonical_score_conversion(candidate):
            return None
        entry = next((entry for entry in (*state.ranked, *state.backups) if entry.candidate_id == card.candidate_id), None)
        if entry is None and not source_specific:
            return None
        objective = next((objective for objective in control.bundle.objectives
                          if control.bundle.primary_state in objective.states
                          and (source_specific or control.bundle.primary_state
                              in entry.objectives[objective.name].missing_states)
                          and not control.bundle.states[control.bundle.primary_state].conditions), None)
        if objective is None:
            return None
        action, states = "refilter", (control.bundle.primary_state,)
        uncertainty = (f"Missing pose-specific canonical AF2 for source {candidate.parent_result_id}"
                       if source_specific else
                       f"Missing comparable {objective.metric} for {card.candidate_id}; selected/backup boundary")
    consequences = () if action == "generate" else (
        (Consequence("supportive", "Independent refold supports the source pose; revisit its ranking", "reconsider"),
         Consequence("unfavorable", "Independent refold conflicts with the source pose; revisit its ranking", "reconsider"),
         Consequence("inconclusive", "Independent refold is inconclusive; retain uncertainty", "retain"))
        if action == "compare" else (
        Consequence("supportive", "Comparable structural evidence strengthens this contender", "reconsider"),
        Consequence("unfavorable", "Structural failure weakens inclusion relative to the current backups", "reconsider"),
        Consequence("inconclusive", "No interpretable matched-protocol evidence; retain uncertainty", "retain")))
    seconds = control.action_caps_s[family] + 60
    request_card_id = (card.candidate_id if card is not None
                       and (action != "refilter" or entry is not None) else None)
    return DecisionRequest(state.snapshot_id, control.bundle.sha256, action,
                           candidate_purpose(candidate, hypothesis_index, archive_id=archive_id) or "Improve the ranked portfolio evidence", request_card_id,
                           objective.name if objective else None, states, uncertainty, consequences,
                           seconds / 3600, "configured one-GPU hard ceiling plus 60s supervision/termination allowance",
                           seconds, control.queue_seconds, family, tuple(candidate_evidence_refs(
                               candidate, hypothesis_index, archive_id=archive_id, observation_inputs=observation_inputs)))


def work_key(candidate, request):
    payload = {"bundle": request.bundle_sha256, "family": candidate.method_family,
               "sequence": request.candidate_id, "states": request.state_ids,
               "config": candidate.config_delta,
               "generation": candidate.candidate_id if request.action == "generate" else None}
    if candidate.candidate_id.startswith("task_eval_"):
        payload["task_evaluation_attempt"] = candidate.candidate_id
    if candidate.method_family == "esmfold2_full":
        payload["advisory_source"] = candidate.parent_result_id
    return content_hash(payload)


def _complete_canonical_metrics(record, control):
    values = record.metrics
    return (record.exit_status == "ok"
            and record.target_id == control.bundle.states[control.bundle.primary_state].target_id
            and record.bins.get("scoring_protocol_status") == "verified"
            and record.bins.get("scoring_protocol_id") == control.bundle.protocol_id
            and record.bins.get("scoring_protocol_sha256") == control.bundle.protocol_sha256
            and record.bins.get("af2_strict_basis") != "advisory_refold"
            and all(type(values.get(name)) in (int, float) and math.isfinite(values[name])
                    for name in ("pLDDT", "iPAE", "binder_scRMSD", "ipTM"))
            and 0 <= values["pLDDT"] <= 100 and 0 <= values["iPAE"] <= 1
            and 0 <= values["ipTM"] <= 1 and values["binder_scRMSD"] >= 0)


def _source_attempt_rows(budget, by_action, source_id):
    return [row for key, row in budget["rows"].items()
            if row.get("family") == "structure_refilter"
            and by_action.get(row.get("candidate_id", key)) is not None
            and by_action[row.get("candidate_id", key)].parent_result_id == source_id]


def _source_evaluation_status(archive, control, state, cards, budget, existing_actions):
    """Count each projected native pose, including portfolio-excluded sequences."""
    from ..capability_registry import default_registry
    from ..schemas import ResultRecord
    registry = default_registry()
    records = {record.result_id: record for record in archive.iter_records(ResultRecord)}
    by_action = {action.candidate_id: action for action in existing_actions}
    pending = []
    for card in cards:
        verified_ids = {observation.reference_id.removeprefix("result:")
                        for observation in card.observations if observation.status == "computed"}
        complete = {result_id for result_id in verified_ids
                    if result_id in records and _complete_canonical_metrics(records[result_id], control)}
        scored_sources = {records[result_id].bins.get("refilter_source") for result_id in complete
                          if records[result_id].method_family == "structure_refilter"}
        for source in sorted(card.sources, key=lambda item: item["result_id"]):
            source_id = source["result_id"]
            capability = registry.get(source["method"])
            if (source["method"] == "structure_refilter"
                    or (capability is not None and capability.role == "refilter")
                    or source["state_id"] != control.bundle.primary_state
                    or not source.get("artifact_path")
                    or source_id in complete or source_id in scored_sources):
                continue
            rows = _source_attempt_rows(budget, by_action, source_id)
            active = any(row["status"] in {"reserved", "started", "uncertain"} for row in rows)
            pending.append({"card": card, "source": source, "attempts": len(rows),
                            "active": active,
                            "exhausted": not active and len(rows) >= control.max_evaluations_per_candidate})
    return pending


def _execution_event(archive, control, row, **changes):
    row = {**row, **changes, "schema": "trex.task-execution.v1", "updated_at": time.time()}
    record_event(archive.root, control.bundle.sha256, "execution", row)
    return row


def guarded_dispatch(candidate, archive, target, target_pdb, dispatch):
    from ..execution.dispatch import PermanentDispatchSkip
    from ..capability_registry import default_registry, validate_config_delta
    from ..schemas import ActionCandidate, ResultRecord

    control = active_control()
    bind_target(control, target.target_id, target_pdb)
    capability = default_registry().get(candidate.method_family)
    if capability is None or not validate_config_delta(capability, candidate.config_delta)[0]:
        raise PermanentDispatchSkip("task: unsupported effective configuration")
    with locked(archive.root):
        if stop_requested(archive, control):
            raise PermanentDispatchSkip("task: recorded campaign stop")
        state, cards = snapshot(archive, control)
        from ..candidate_hypotheses import complete_hypothesis_sources, hypothesis_revision_index, load_observation_input_refs
        from ..identity import archive_uuid
        source_cards = complete_hypothesis_sources([], [candidate], archive)
        request = request_for(candidate, control, state, cards,
                              hypothesis_index=hypothesis_revision_index(source_cards),
                              archive_id=archive_uuid(archive.root) if source_cards else None,
                              observation_inputs=load_observation_input_refs(archive, [candidate]))
        if request is None:
            raise PermanentDispatchSkip("task: no valid supported portfolio decision")
        budget = ledger(archive, control)
        queue = evaluation_queue(archive, control, state, budget, cards=cards)
        key = work_key(candidate, request)
        now = datetime.now(timezone.utc)
        if key in budget["work_keys"] or candidate.candidate_id in budget["rows"]:
            raise PermanentDispatchSkip("task: already reserved, executed or unresolved work; explicit recovery required")
        if budget["pending"] >= budget["max_pending"]:
            raise PermanentDispatchSkip("task: pending reservation cap")
        if request.action != "generate":
            existing = list(archive.iter_records(ActionCandidate))
            if candidate.candidate_id.startswith("task_eval_src_") and not any(
                    status["source"]["result_id"] == candidate.parent_result_id
                    for status in _source_evaluation_status(archive, control, state, cards, budget, existing)):
                raise PermanentDispatchSkip("task: source already has canonical AF2 evidence")
            rows = _source_attempt_rows(budget, {action.candidate_id: action for action in existing},
                                        candidate.parent_result_id)
            if any(row["status"] in {"reserved", "started", "uncertain"} for row in rows):
                raise PermanentDispatchSkip("task: source already reserved for evaluation")
            if len(rows) >= control.max_evaluations_per_candidate:
                raise PermanentDispatchSkip("task: source or candidate evaluation cap")
        if request.action == "generate" and now >= control.generation_stop:
            raise PermanentDispatchSkip("task: generation cutoff")
        if request.action == "generate" and (queue["generation_paused"] or request.cost_gpu_hours
                + queue["protected_evaluation_debt_gpu_hours"] > budget["remaining_gpu_hours"]):
            raise PermanentDispatchSkip("task: evaluation backlog/debt pauses generation")
        deadline = control.generation_stop if request.action == "generate" else control.deadline
        allocation = os.environ.get("TREX_PLANNING_DEADLINE_EPOCH")
        if allocation:
            deadline = min(deadline, datetime.fromtimestamp(float(allocation), timezone.utc))
        admission = admit_requests(control.bundle, state, [request],
            AdmissionBudget(control.budget_gpu_hours, budget["spent_gpu_hours"], budget["committed_gpu_hours"],
                            control.protected_gpu_hours if request.action == "generate" else 0.0,
                            now, deadline), available_capabilities={candidate.method_family})
        if not admission["decisions"][0]["accepted_for_review"]:
            raise PermanentDispatchSkip("task: " + ",".join(admission["decisions"][0]["reasons"]))
        record_event(archive.root, control.bundle.sha256, "request", request)
        row = _execution_event(archive, control, {}, candidate_id=candidate.candidate_id,
            sequence_candidate_id=request.candidate_id, request_id=request.request_id, request=asdict(request),
            before=state.as_dict(), work_key=key, family=candidate.method_family,
            reserved_gpu_hours=request.cost_gpu_hours, status="reserved", actual_gpu_hours=0.0)
    try:
        outcome = dispatch()
    except Exception:
        _execution_event(archive, control, row, status="uncertain")
        raise
    if outcome is None:
        _execution_event(archive, control, row, status="failed", actual_gpu_hours=0.0)
    else:
        _execution_event(archive, control, row, status="started", worker_pid=outcome[0].pid,
                         started_at=time.time(), output_dir=str(outcome[1]))
    return outcome


def settle(archive, candidate_id, elapsed_gpu_hours, return_code):
    control = active_control()
    finite_nonnegative(elapsed_gpu_hours, "elapsed worker GPU hours")
    with locked(archive.root):
        row = execution_rows(archive, control).get(candidate_id)
        if row is None:
            return
        if row["status"] in {"completed", "failed"}:
            return
        _execution_event(archive, control, row, status="completed" if return_code == 0 else "failed",
                         actual_gpu_hours=elapsed_gpu_hours, return_code=return_code)
    state, cards = snapshot(archive, control)
    from .contracts import DecisionOutcome
    changed = [(entry.candidate_id, entry.rank) for entry in state.ranked] != [
        (entry["candidate_id"], entry["rank"]) for entry in row["before"]["ranked"]]
    outcome = DecisionOutcome(row["request_id"], "completed" if return_code == 0 else "failed",
                              "not_assessed", (), row["request"]["based_on_snapshot"], state.snapshot_id, changed,
                              "Execution reconciled with the archive; scientific interpretation requires evidence review.")
    record_event(archive.root, control.bundle.sha256, "outcome", outcome)


def stop_requested(archive, control=None):
    control = control or active_control()
    return any(event.kind == "request" and event.bundle_sha256 == control.bundle.sha256
               and event.payload.get("action") == "stop"
               # A stop request carrying a one-tick Supervisor abstention is
               # not an operator stop and must not poison archive continuation.
               and event.payload.get("uncertainty") != "Supervisor abstained"
               for event in archive.iter_records(TaskEvent))
