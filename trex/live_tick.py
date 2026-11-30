"""Run a planning cycle and append its evidence, hypotheses, candidates, and decisions.

Worker dispatch is handled separately by the controller.
"""

from __future__ import annotations
from .schemas import launch_mode, launch_recorded_reason, launch_status_is_selected
from .evaluation_policy import record_policy, archive_policy
from .dispatch_outcomes import (is_dispatch_deferred,
    dispatch_recorded_reason,
    unambiguous_launch_index as _unambiguous_launch_index,
    resolve_dispatch_launch as _resolve_dispatch_launch)

import hashlib
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from .archive import Archive
from .output_identity import prepare_archive_results
from .cross_campaign_memory import cross_campaign_memory_prompt_audit
from .candidate_builder import configured_warmstart_families
from .capability_registry import CapabilityRegistry
from .evidence_reducer import ReducerConfig
from .planner import call_planner, evidence_tldr
from .provenance import model_digest_from_env
from .schemas import ActionCandidate, DispatchRecord, EvidenceSummary, HypothesisCard, LLMCallRecord, LaunchDecision, SupervisorDecision, SupervisorOutput, TargetConstraint, to_jsonable
from .success_criteria import (
    NEAR_PASS_MARGINS,
    STRICT_SUCCESS,
    is_near_miss,
    is_strict_success,
)
from .supervisor import call_supervisor
from .tick.config import (
    FoldseekConfig,
    LiveTickConfig,
    SequenceDedupConfig,
    SkipConfig,
)
from .tick import (
    CandidatePhaseRequest,
    EvidenceAssemblyRequest,
    LiveTickSummaryRequest,
    ProposalPhaseDependencies,
    ProposalPhaseRequest,
    ResultClusteringRequest,
    SelectionPhaseRequest,
    SupervisionPhaseDependencies,
    SupervisionPhaseRequest,
    assemble_tick_evidence,
    build_candidate_phase,
    build_evidence_only_summary,
    build_live_tick_summary,
    build_recent_tick_trajectory,
    cluster_evidence_results,
    index_actions_by_spawned_result as _index_actions_by_spawned_result,
    load_tick_archive_snapshot,
    resolve_warmstart_coverage,
    run_proposal_phase,
    run_supervision_phase,
    select_live_tick_launches,

)


def _archived_evidence(evidence):
    """Archive the compact decision context (rows/refs live in the immutable snapshot)."""
    if not getattr(evidence, "task_context", None):
        return evidence
    from dataclasses import replace
    from .execution.campaign_runtime import archived_context
    return replace(evidence, task_context=archived_context(evidence.task_context))

def _charged_gpu_count_from_env() -> tuple[float | None, str]:
    """Reserved GPU count retained as raw run-level audit metadata."""
    raw = os.environ.get("TREX_CHARGED_GPUS")
    if raw:
        try:
            n = float(raw)
            if n > 0:
                return n, "env:TREX_CHARGED_GPUS"
        except ValueError:
            pass
    raw = os.environ.get("SLURM_GPUS_ON_NODE")
    if raw:
        try:
            n = float(raw.split(",", 1)[0])
            if n > 0:
                return n, "env:SLURM_GPUS_ON_NODE"
        except ValueError:
            pass
    raw = os.environ.get("SLURM_JOB_GPUS")
    if raw:
        toks = [t for t in raw.replace(",", " ").split() if t]
        if toks:
            return float(len(toks)), "env:SLURM_JOB_GPUS"
    return None, "unavailable"


def _compact_prompt_audit_value(value: Any, *, depth: int = 0) -> Any:
    if depth >= 4:
        return "<truncated>"
    value = to_jsonable(value)
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for idx, key in enumerate(sorted(value, key=str)):
            if idx >= 24:
                out["_truncated_keys"] = len(value) - idx
                break
            out[str(key)] = _compact_prompt_audit_value(value[key], depth=depth + 1)
        return out
    if isinstance(value, list):
        return [_compact_prompt_audit_value(v, depth=depth + 1) for v in value[:24]]
    if isinstance(value, str) and len(value) > 5000:
        return value[:5000] + "<truncated>"
    return value


def _compact_prompt_audit_for_archive(prompt_audit: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(prompt_audit, dict):
        return {}
    out = _compact_prompt_audit_value(prompt_audit)
    for key in ("evidence_ref", "planner_assessment_source"):
        if isinstance(prompt_audit.get(key), dict):
            out[key] = dict(prompt_audit[key])
    if isinstance(prompt_audit.get("snapshot_id"), str):
        out["snapshot_id"] = prompt_audit["snapshot_id"]
    return out

def _prompt_audit_snapshot(
    evidence: EvidenceSummary,
    *,
    role: str,
    family_signals=None,
    **extra: Any,
) -> dict[str, Any]:
    """Bounded snapshot of the prompt headers that drive decisions.

    Full prompt archiving would add tens of thousands of tokens per tick to the
    JSONL archive. This compact audit preserves the evidence digest, diagnostic
    TL;DR and objective values needed for later forensics without turning prompt
    logging into a controller bottleneck.
    """
    from .evidence.family_signals import SignalContext
    signal_context = SignalContext(evidence, family_signals or {})
    try:
        target_dry_gpu_h = float(getattr(evidence, "gpu_h_since_last_su", 0.0) or 0.0)
    except (TypeError, ValueError):
        target_dry_gpu_h = 0.0

    def _route_value_prompt_rate(row: Any) -> tuple[Any, str, Any]:
        lifetime = getattr(row, "new_su_per_route_gpu_h", None)
        value = getattr(row, "gpu_recent_new_su_per_route_gpu_h", None)
        if value is not None:
            return value, "gpu_recent", lifetime
        value = getattr(row, "medium_recent_new_su_per_route_gpu_h", None)
        if value is not None:
            return value, "medium_recent", lifetime
        role = str(getattr(row, "route_role", "") or "")
        try:
            canonical_refilter_gpu_h = float(getattr(row, "canonical_refilter_gpu_h", 0.0) or 0.0)
        except (TypeError, ValueError):
            canonical_refilter_gpu_h = 0.0
        record_rate = getattr(row, "record_recent_new_su_per_route_gpu_h", None)
        if (
            record_rate is not None
            and canonical_refilter_gpu_h <= 0.0
            and "score_conversion" not in role
            and target_dry_gpu_h < 12.0
        ):
            return record_rate, "record_recent", lifetime
        return None, "lifetime_memory", lifetime

    route_diag = []
    for row in getattr(evidence, "route_values", None) or []:
        score = float(getattr(row, "diagnostic_improvement_score", 0.0) or 0.0)
        if score <= 0.0:
            continue
        value_rate, value_rate_source, lifetime_rate = _route_value_prompt_rate(row)
        route_diag.append({
            "strategy_key": str(getattr(row, "strategy_key", ""))[:120],
            "family": getattr(row, "family", None),
            "scope": getattr(row, "scope", None),
            "new_su": getattr(row, "new_su", 0),
            "value_rate": value_rate,
            "value_rate_source": value_rate_source,
            "lifetime_su_per_route_gpu_h": lifetime_rate,
            "diagnostic_improvement_score": round(score, 3),
            "diagnostic_improvement_axes": list(getattr(row, "diagnostic_improvement_axes", []) or [])[:3],
        })
    route_diag.sort(key=lambda x: (-float(x.get("diagnostic_improvement_score") or 0.0), str(x.get("strategy_key") or "")))

    audit: dict[str, Any] = {
        "role": role,
        "evidence_ref": (getattr(evidence, "task_context", None) or {}).get("summary_ref"),
        "snapshot_id": (getattr(evidence, "task_context", None) or {}).get("snapshot_id"),
        "evidence_tldr": evidence_tldr(signal_context),
        "route_diagnostic_support": route_diag[:6],
        "run_su_count": evidence.run_su_count,
        "run_su_count_delta": evidence.run_su_count_delta,
        "run_su_hwm": getattr(evidence, "run_su_hwm", None),
        "run_su_hwm_delta": getattr(evidence, "run_su_hwm_delta", None),
        "su_per_gpu_h_recent": evidence.su_per_gpu_h_recent,
        "recorded_gpu_h_total": evidence.recorded_gpu_h_total,
        "allocated_worker_gpu_h_total": getattr(evidence, "allocated_worker_gpu_h_total", None),
        "run_su_per_allocated_worker_gpu_h_total": getattr(evidence, "run_su_per_allocated_worker_gpu_h_total", None),
        "gpu_h_since_last_su": getattr(evidence, "gpu_h_since_last_su", None),
        "near_miss_count": evidence.near_miss_count,
        "duplicate_fraction": evidence.duplicate_fraction,
        "top_bin_share": evidence.top_bin_share,
    }
    memory_audit = cross_campaign_memory_prompt_audit()
    if memory_audit is not None:
        audit["cross_campaign_memory"] = memory_audit
    audit.update(extra)
    return _compact_prompt_audit_for_archive(audit)

def _llm_call_record(
    role: str,
    *,
    tick_id: str,
    cfg_model: str,
    prompt_text: str,
    raw_text: str,
    valid: bool,
    fail_reason: str | None,
    abstain: bool,
    fallback: bool,
    latency_s: float,
    usage: dict,
    prompt_audit: dict[str, Any] | None = None,
    attempt: int | None = None,
) -> LLMCallRecord:
    # Compatibility identity of the caller's reconstructed pre-pack text. The
    # exact wire identity is provider_usage.input_artifact.sha256 (and one per
    # context_calls entry); these are different scopes, particularly after lookup.
    prompt_hash = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:16]
    usage = {**usage, "prompt_hash_scope": "reconstructed_prepack_text"}
    if attempt is not None:
        # The rejection re-invocation attempt (0 first call, 1 re-ask), the control-review usage field.
        usage["rejection_reinvocation"] = attempt
    # The T-REX LLM adapter normalizes provider usage as input_tokens/output_tokens
    # (prefill/generation), while some test fakes and OpenAI raw payloads use
    # prompt_tokens/completion_tokens. Accept both so appendix token accounting
    # does not silently zero out on vLLM/OpenAI-compatible clients.
    # Missing counts are unknown (None), never zero.
    from .llm.call_outcome import annotate_call, token_count
    tokens_in = token_count(usage, "input_tokens", "prompt_tokens")
    tokens_out = token_count(usage, "output_tokens", "completion_tokens")
    usage = annotate_call(usage, role=role, valid=valid, abstain=abstain,
                          fail_reason=fail_reason, raw_text=raw_text)
    return LLMCallRecord(
        # A re-ask in the same second is a distinct call (auth health dedups by ID).
        # The call second stays last; external monitors read the call time from it.
        call_id=f"llm_{tick_id}_{role}_{uuid.uuid4().hex[:8]}_{int(time.time())}",
        tick_id=tick_id,
        role=role,  # type: ignore[arg-type]
        model=cfg_model,
        model_digest=None if cfg_model.startswith("claude-cli/") else model_digest_from_env(),
        prompt_hash=prompt_hash,
        latency_s=round(latency_s, 3),
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        parse_status="ok" if valid else (fail_reason.split(":")[0] if fail_reason else "parse_fail"),  # type: ignore[arg-type]

        abstain=abstain,
        fallback_triggered=fallback,
        fail_reason=fail_reason,
        prompt_audit=_compact_prompt_audit_for_archive(prompt_audit),
        provider_usage=usage,
        response_text=raw_text,
    )


def _compact_selector_debug_for_archive(sel_debug: dict[str, Any] | None) -> dict[str, Any]:
    # Persist only the launch-alignment fields needed for forensics; no prompt reads them.
    if not isinstance(sel_debug, dict):
        return {}
    keys = (
        "source", "quota_realization", "raw_mixture", "clamped_mixture",
        "global_priority_used", "global_priority_order",
        "global_priority_backfill_ids", "global_priority_not_launched",
        "quotas_raw", "quotas_final", "mode_credit_before",
        "mode_credit_after_quota", "mode_credit_cap",
        "redistribute_log", "clamp_log",
        "forced_repeated_support_probe", "forced_near_miss_rescue_floor",
        "forced_cross_family_escape_floor",
        "effective_mode_window_k", "rank1_not_launched",
        "capacity_blocked_families", "capacity_block_reasons",
        "capacity_pressure_families", "capacity_pressure_reasons",
        "n_capacity_pressure_candidates", "capacity_deferred_candidate_ids",
        "stop_reason", "ranked_without_continue", "launch_rule",
        "cost_deferred_families", "n_cost_deferred_candidates",
        "route_deferred_candidate_ids", "n_route_deferred_candidates",
        "selected_candidate_ids", "launch_modes",
        "standby_candidate_ids",  # present only when standby was offered; audit record only
    )
    out: dict[str, Any] = {}
    for k in keys:
        if k not in sel_debug:
            continue
        v = sel_debug[k]
        if k in {
            "rank1_not_launched", "global_priority_order",
            "global_priority_backfill_ids", "global_priority_not_launched",
            "route_deferred_candidate_ids",
            "selected_candidate_ids", "redistribute_log", "clamp_log",
        } and isinstance(v, list):
            out[k] = v[:12]
        else:
            out[k] = v
    return out


def _supervisor_decision_record(
    sup_out: SupervisorOutput, *, tick_id: str, fallback_used: bool, clamps: list[str],
    selector_debug: dict[str, Any] | None = None,
    transaction_rejection: dict[str, Any] | None = None,
) -> SupervisorDecision:
    mode_mixture = dict(sup_out.mode_mixture)
    if not mode_mixture and isinstance(selector_debug, dict):
        raw_mixture = selector_debug.get("raw_mixture")
        if isinstance(raw_mixture, dict):
            mode_mixture = {
                str(k): float(v)
                for k, v in raw_mixture.items()
                if k in {"exploit", "rescue", "explore"} and isinstance(v, (int, float))
            }
    return SupervisorDecision(
        tick_id=tick_id,
        mode_mixture=mode_mixture,
        candidate_decisions=list(sup_out.candidate_decisions),
        clamps_applied=clamps,
        fallback_used=fallback_used,
        rationale=sup_out.rationale[:1000],

        selector_debug=_compact_selector_debug_for_archive(selector_debug),
        transaction_rejection=transaction_rejection or {},
    )


def _role_rejections(adapter, evidence, sup, *, decision_id, attempt, apply, control_only=False):
    """Supervisor output -> committed ActionResult, recorded typed rejections, or [] (no authority).

    LLM transport/parse failure and abstention are not validation rejections:
    they authorize nothing and trigger no re-invocation.
    """
    from .execution import control_actions as ca
    context = evidence.task_context
    verified = sup.usage.get("resolved_model_status") == "verified"
    alias_rejections = (sup.usage.get("reference_restoration") or {}).get("rejections") or []
    if sup.valid and verified and alias_rejections:
        ca.record_rejections(adapter, ca.rejection_rows(adapter, context, [ca.ActionRejected(
            "invalid_alias_reference",
            f"{row['proposal']}: {row['reason']}. Use shown R aliases in typed record-reference "
            "fields, including reason_refs; keep hashless action subject_ref unchanged.",
            subject_ref={"archive_id": adapter.origin, "kind": "supervisor_output", "local_id": decision_id},
            decision_id=decision_id, details=row) for row in alias_rejections],
            role="supervisor", stage="schema", decision_id=decision_id, attempt=attempt))
    dropped = [*(sup.usage.get("evidence_reference_drops") or []), *(sup.usage.get("decision_citation_rejections") or [])]
    if sup.valid and verified and dropped:
        # The dropped citation strings and rejected decisions, as one receipt for the
        # next decision; recorded only, so it never triggers the re-invocation below.
        ca.record_rejections(adapter, ca.rejection_rows(adapter, context, [ca.ActionRejected(
            ca.CITATION_DROP_CODE, ca.citation_drop_reason(dropped),
            subject_ref={"archive_id": adapter.origin, "kind": "supervisor_output", "local_id": decision_id},
            decision_id=decision_id, details={"evidence_reference_drops": dropped})],
            role="supervisor", stage="schema", decision_id=decision_id, attempt=attempt))
    if sup.valid and verified and sup.usage.get("decision_unit_rejections"):
        ca.record_rejections(adapter, ca.rejection_rows(adapter, context, [ca.ActionRejected(
            "supervisor_choice_invalid", row["reason"],
            subject_ref={"archive_id": adapter.origin, "kind": "supervisor_output", "local_id": decision_id},
            decision_id=decision_id, details=row) for row in sup.usage["decision_unit_rejections"]],
            role="supervisor", stage="schema", decision_id=decision_id, attempt=attempt))
    if sup.valid and not sup.abstain and verified:
        try:
            if control_only and sup.candidate_decisions:
                raise ca.ActionRejected("control_scope", "Control review cannot select new candidates",
                                        decision_id=decision_id)
            result = apply()
            if getattr(result, "rejected", None):
                # Structural campaigns: the committed actions stand; each rejected one gets its typed
                # receipt for the next decision (previous_rejections), with no re-invocation.
                receipts = result.rejection_receipts or ca.rejection_rows(
                    adapter, context, result.rejected, role="supervisor", stage="transaction",
                    decision_id=decision_id, attempt=attempt)
                ca.record_rejections(adapter, receipts)
            return result
        except ca.ActionRejected as exc:
            rows = ca.rejection_rows(adapter, context, exc, role="supervisor", stage="transaction",
                                     decision_id=decision_id, attempt=attempt)
    elif verified and not sup.valid and str(sup.fail_reason or "").startswith("schema_fail"):
        rows = ca.rejection_rows(adapter, context, [ca.ActionRejected("supervisor_output_invalid", sup.fail_reason,
            subject_ref={"archive_id": adapter.origin, "kind": "supervisor_output", "local_id": decision_id},
            decision_id=decision_id, details={key: sup.usage[key] for key in (
                "decision_unit_rejections", "decision_citation_rejections", "output_object_selection")
                if key in sup.usage})], role="supervisor", stage="schema", decision_id=decision_id, attempt=attempt)
    elif verified and not sup.valid and sup.fail_reason == "parse_fail" and ca._a5x():
        # Structural campaigns: an unparseable response is re-asked once within the provider budget
        # (the caller's single re-invocation); this receipt tells the model why.
        rows = ca.rejection_rows(adapter, context, [ca.ActionRejected("supervisor_output_unparseable",
            "parse_fail: the response was not one JSON object; return the JSON object only",
            subject_ref={"archive_id": adapter.origin, "kind": "supervisor_output", "local_id": decision_id},
            decision_id=decision_id)], role="supervisor", stage="schema", decision_id=decision_id, attempt=attempt)
    else:
        return []
    return ca.record_rejections(adapter, rows)


def campaign_active_view(hypotheses, limit: int = 8) -> list:
    """Show recent proposals; omitted cards remain available in exact archive lookup."""
    key = lambda card: (card.tick_created, card.hypothesis_id)
    shown = sorted(hypotheses, key=key, reverse=True)[:limit]
    return sorted(shown, key=key)


def _planner_rejections(adapter, evidence, proposal_phase, *, attempt, tick_id):
    """Typed receipts for rejected Planner output/cards (schema and build stage).

    Rejected proposals keep typed rejection receipts without changing hypothesis state.
    """
    from . import campaign_contract
    from .execution import control_actions as ca
    decision_id = f"plan:{tick_id}" + (f":r{attempt}" if attempt else "")
    context = evidence.task_context
    schema = [ca.ActionRejected(r["code"], r["reason"], decision_id=decision_id, details=r.get("details", {}),
                                subject_ref={"archive_id": adapter.origin, "kind": r.get("subject_kind", "planner_card"),
                                             "local_id": f"{decision_id}:{r.get('subject_local_id', 'output')}"})
              for r in proposal_phase.rejections]
    _, build = campaign_contract.build_with_rejections(list(proposal_phase.hypotheses), evidence)
    for error in build:
        error.decision_id = decision_id
    rows = (ca.rejection_rows(adapter, context, schema, role="planner", stage="schema", decision_id=decision_id, attempt=attempt)
            + ca.rejection_rows(adapter, context, build, role="planner", stage="build", decision_id=decision_id, attempt=attempt))
    return rows


_ERE_MODES = {"exploit", "rescue", "explore"}


def _candidate_family(cand: ActionCandidate | None, dispatch: DispatchRecord | None = None) -> str:
    """Best available family label for realization/provenance summaries."""
    if cand is not None and cand.method_family:
        return cand.method_family
    fam = getattr(dispatch, "method_family", None) if dispatch is not None else None
    return str(fam or "unknown")


def _execution_realization_summary(
    actions: list[ActionCandidate],
    launches: list[LaunchDecision],
    dispatches: list[DispatchRecord],
    supervisors: list[SupervisorDecision],
    *,
    recent_started_window_k: int = 10,
) -> dict[str, Any]:
    """Join execution identities once for overall and E/R/E-scoped views.

    Review appearances, selected launches and started dispatches retain their
    existing units. Unstarted membership is candidate-scoped. The recent window
    bounds displayed starts only; it is not an execution or allocation limit.
    """
    recent_started_window_k = max(1, int(recent_started_window_k))
    by_action = {c.candidate_id: c for c in actions}
    by_launch_id = _unambiguous_launch_index(launches)
    rows: dict[str, dict[str, Any]] = {}

    def _row(fam: str) -> dict[str, Any]:
        return rows.setdefault(str(fam or "unknown"), {
            "proposed": 0, "selected": 0, "started": 0,
            "automatic_selected": 0, "automatic_started": 0,
            "dispatch_deferred": 0, "selected_not_started": 0, "defer_reasons": {}})

    def _bump(table: dict[str, int], key: str | None) -> None:
        if key:
            table[key] = table.get(key, 0) + 1

    mode_counts = {key: {mode: 0 for mode in sorted(_ERE_MODES)} for key in (
        "selected_by_mode", "started_by_mode", "stale_dropped_by_mode",
        "dispatch_deferred_by_mode", "selected_not_started_by_mode")}
    mode_families = {key: {} for key in (
        "selected_by_family", "started_by_family", "stale_dropped_by_family",
        "dispatch_deferred_by_family", "selected_not_started_by_family")}
    mode_reasons: dict[str, int] = {}
    recent_started: list[dict[str, Any]] = []
    for supervisor in supervisors:
        for decision in supervisor.candidate_decisions or []:
            _row(_candidate_family(by_action.get(decision.candidate_id)))["proposed"] += 1

    selected = []
    for launch in launches:
        if launch.candidate_id.startswith("chain_"):
            continue
        mode = launch_mode(launch)
        family = _candidate_family(by_action.get(launch.candidate_id))
        if launch_status_is_selected(launch.status):
            selected.append((launch, mode, family))
            row = _row(family)
            row["selected"] += 1
            if launch.candidate_id.startswith("task_eval_src_"):
                row["automatic_selected"] += 1
            if mode in _ERE_MODES:
                mode_counts["selected_by_mode"][mode] += 1
                _bump(mode_families["selected_by_family"], family)
        elif launch.status == "rejected" and mode != "chain_refilter":
            reason = (launch_recorded_reason(launch) or launch.status or "rejected").split(":", 1)[0]
            _bump(_row(family)["defer_reasons"], reason)

    started_ids: set[str] = set()
    mode_started_ids: set[str] = set()
    for dispatch in dispatches:
        launch = _resolve_dispatch_launch(dispatch, by_launch_id)
        mode = launch_mode(launch) if launch else None
        family = _candidate_family(by_action.get(dispatch.candidate_id), dispatch)
        chain_candidate = dispatch.candidate_id.startswith("chain_")
        automatic = dispatch.candidate_id.startswith("task_eval_src_")
        overall_scope = not chain_candidate and (mode != "chain_refilter" or automatic)
        mode_scope = not chain_candidate and mode != "chain_refilter"
        if overall_scope:
            if dispatch.status == "started":
                started_ids.add(dispatch.candidate_id)
                row = _row(family)
                row["started"] += 1
                if automatic:
                    row["automatic_started"] += 1
            elif is_dispatch_deferred(dispatch):
                row = _row(family)
                row["dispatch_deferred"] += 1
                reason = (dispatch_recorded_reason(dispatch) or dispatch.status).split(":", 1)[0]
                _bump(row["defer_reasons"], reason)
        if dispatch.status == "started" and mode_scope:
            # A real start still resolves candidate-scoped backlog without an E/R/E mode.
            mode_started_ids.add(dispatch.candidate_id)
            if mode in _ERE_MODES or launch is None:
                mode_key = mode if mode in _ERE_MODES else "unknown"
                _bump(mode_counts["started_by_mode"], mode_key)
                _bump(mode_families["started_by_family"], family)
                recent_started.append({
                    "dispatch_id": dispatch.dispatch_id,
                    "candidate_id": dispatch.candidate_id,
                    "launch_id": dispatch.launch_id,
                    "method_family": family, "mode": mode_key})
        elif (dispatch.status == "dispatch_failed" or is_dispatch_deferred(dispatch)) and mode_scope and (
                mode in _ERE_MODES or launch is None):
            mode_key = mode if mode in _ERE_MODES else "unknown"
            why = dispatch_recorded_reason(dispatch) or dispatch.status
            _bump(mode_reasons, why.split(":", 1)[0])
            if is_dispatch_deferred(dispatch):
                _bump(mode_counts["dispatch_deferred_by_mode"], mode_key)
                _bump(mode_families["dispatch_deferred_by_family"], family)
            elif "stale scientific prefetch" in why:
                _bump(mode_counts["stale_dropped_by_mode"], mode_key)
                _bump(mode_families["stale_dropped_by_family"], family)

    for launch, mode, family in selected:
        if launch.candidate_id not in started_ids:
            _row(family)["selected_not_started"] += 1
        if mode in _ERE_MODES and launch.candidate_id not in mode_started_ids:
            mode_counts["selected_not_started_by_mode"][mode] += 1
            _bump(mode_families["selected_not_started_by_family"], family)

    under_started = []
    for family, row in rows.items():
        proposed = int(row.get("proposed", 0) or 0)
        started = int(row.get("started", 0) or 0)
        selected_count = int(row.get("selected", 0) or 0)
        proposed_started = max(0, started - row["automatic_started"])
        gap = max(0, proposed - proposed_started)
        selection_gap = max(0, selected_count - started)
        row["proposal_to_start_gap"] = gap
        row["selection_to_start_gap"] = selection_gap
        row["started_fraction_of_proposals"] = min(1.0, proposed_started / proposed) if proposed else None
        row["started_fraction_of_selected"] = started / max(1, selected_count)
        if selected_count >= 2 and selection_gap >= 2 and (started / max(1, selected_count)) <= 0.50:
            under_started.append(family)
    return {
        "by_family": dict(sorted(rows.items())),
        "under_started_families": sorted(under_started),
        "mode_summary": {**mode_counts,
            **{key: dict(sorted(value.items())) for key, value in mode_families.items()},
            "dispatch_defer_reason_counts": dict(sorted(mode_reasons.items()))},
        "recent_started": {"window_k": recent_started_window_k,
                           "items": recent_started[-recent_started_window_k:]},
    }


def _charged_gpu_h_recent_for_window(
    prior_evs: list,
    window_start_count: int,
    charged_gpu_h_total: float,
) -> float:
    """Compute charged GPU-hours over the SU window using archived tick boundaries.

    Use the latest available preceding boundary and clamp the difference to zero. The
    tick-aligned span can exceed the exact record window.
    """
    baseline_charged: float | None = None
    for e in prior_evs:  # chronological (oldest→newest)
        cc = getattr(e, "completed_children", None)
        if cc is None:
            continue
        if cc <= window_start_count:
            ch = getattr(e, "charged_gpu_h_total", None)
            if ch is not None:
                baseline_charged = ch
        else:
            break
    return (
        max(0.0, charged_gpu_h_total - baseline_charged)
        if baseline_charged is not None else charged_gpu_h_total
    )


def run_live_tick(*args, **kwargs):
    """One planning tick (``_run_live_tick``); the live re-clustering cadence ends with it."""
    try:
        return _run_live_tick(*args, **kwargs)
    finally:
        from .clustering_cache import end_live_clustering
        end_live_clustering()


def _run_live_tick(
    archive: Archive,
    target: TargetConstraint,
    *,
    tick_id: str,
    tick_id_int: int,
    elapsed_wall_h: float,
    remaining_wall_h: float,
    pending_children: int = 0,
    cfg: LiveTickConfig | None = None,
    available_slots_override: int | None = None,
    inflight_gpu_h: float = 0.0,
    current_work: dict[str, Any] | None = None,
    evidence_only: bool = False,
    control_review_only: bool = False,
    review_batch_ids: tuple[str, ...] = (),
    standby_slots: int = 0,
    standby_requested: int = 0,
    standby: tuple = (),
    on_published_evidence: Callable[[EvidenceSummary], None] | None = None,
) -> dict[str, Any]:
    """Run one full T-REX tick on a real archive.

    `standby_slots` bounds the forecast of additional free workers. Structural adaptive campaigns
    persist funded candidates beyond the immediate wave and return them as ``summary["standby_launches"]``.
    `standby_requested`: GPU workers beyond the dispatch slots the controller expects to be free,
    with nothing queued for them, when this decision arrives (``controller._standby_requested``); shown to both roles as
    ``task_context.standby_requested`` when standby is offered.
    `standby`: ``(planning decision ID, candidate ID)`` of the pending standby launches;
    a control review lists them so its Supervisor may stop one before it starts.

    Returns a JSON-serializable summary. Side effect: appends records to
    the archive. Does NOT actually launch SLURM jobs.

    `available_slots_override`: when set (including zero), used as the Selector's
    `available_slots` and the LiveTickConfig's `available_slots` for
    this single call only. Allows the event-driven controller to ask
    for exactly N launches when N slots are free, instead of always
    planning for the fixed batch size.

    `evidence_only`: compute the current EvidenceSummary and return before
    appending evidence or calling Planner/Supervisor. This supports read-only
    archive inspection and monitoring refreshes.

    Writing planning calls require a valid campaign goal profile and the
    archive's prepared T-REX controller adapter. Evidence-only inspection
    only validates the goal profile.
    """
    from .campaign_profiles import goal_profile
    if not evidence_only:
        from .execution.tranche_controller import active as active_tranches
        planning_adapter = active_tranches(archive)
        goal_profile()  # profile validation: raises on ``legacy`` or an unknown value
        if planning_adapter is None:
            raise ValueError(
                "Writing live-tick planning requires a prepared T-REX controller "
                "campaign and its active archive adapter."
            )
        from .execution.allocation_accounting import validate_authority
        validate_authority(planning_adapter)
    goal_profile()  # profile validation (the evidence-only entry's first check)
    archive.bind_target(target.target_id)
    cfg = cfg or LiveTickConfig()
    if available_slots_override is not None and available_slots_override >= 0:
        from dataclasses import replace as _dc_replace
        cfg = _dc_replace(
            cfg,
            available_slots=available_slots_override,
            selector=_dc_replace(
                cfg.selector, available_slots=available_slots_override,
            ),
        )

    # ----- 1. Load one read-only pre-tick archive snapshot ----------------
    from .phase_timing import PhaseTiming
    timing = PhaseTiming()
    archive_snapshot = load_tick_archive_snapshot(archive, target.target_id, borrow_history=True)
    from .identity import archive_uuid
    from .candidate_comparisons import result_ref
    timing.mark('archive_load')
    if not evidence_only:
        # Live re-clustering cadence (clustering_cache.begin_live_clustering), then the
        # structural-root clustering starts beside this tick's evidence preparation.
        from .clustering_cache import begin_live_clustering
        from .evidence.attribution import is_canonical_su_record
        spawning_now = archive_snapshot.spawning_action_by_result_id
        begin_live_clustering(f"{archive.root}::{target.target_id}", tick_id,
                              sum(1 for r in archive_snapshot.target_results
                                  if is_canonical_su_record(r, spawning_now)))
        from .execution.campaign_runtime import prefetch_root_map
        prefetch_root_map(planning_adapter, tick_id)
    comparison_archive_id = archive_uuid(archive.root)
    source_result_refs = ({row.result_id: result_ref(row, archive_id=comparison_archive_id)
                           for row in archive_snapshot.target_results}
                          if comparison_archive_id else {})
    timing.mark('result_references')
    all_results = prepare_archive_results(archive_snapshot.target_results, archive.root)
    timing.mark('output_identity')
    # Blinded lambda>0 L results stay out of every evidence view until tau is frozen.
    from .proton.blinding import visible_results
    all_results = visible_results(archive, all_results)
    all_actions = list(archive_snapshot.actions)
    all_hypotheses = list(archive_snapshot.latest_target_hypotheses)
    spawning = dict(archive_snapshot.spawning_action_by_result_id)
    prior_evidence = list(archive_snapshot.prior_target_evidence)
    previous_evidence = prior_evidence[-1] if prior_evidence else None

    # Track cold-start coverage by family. A one-slot tick may select only one of
    # the four seed families; the next tick must emit the missing families rather
    # than treating the whole warm-start as complete.
    warmstart_coverage = resolve_warmstart_coverage(
        actions=archive_snapshot.actions,
        launched_decisions=archive_snapshot.launched_decisions,
        required_families=(family for family, _ in configured_warmstart_families()),
        unavailable_families=(
            cfg.unavailable_families or ()
        ),
    )
    warmstart_completed_families = set(
        warmstart_coverage.completed_families
    )
    warmstart_missing_families = set(warmstart_coverage.missing_families)
    warmstart_seen = warmstart_coverage.seen

    from .evidence.recent_window import bounds, select
    recent_window = None
    recent_cost = None
    window_size, recent_allocated_worker_gpu_h = cfg.window_size, None
    if cfg.recent_window_h is not None:
        recent_window = bounds(time.time(),cfg.recent_window_h)
        selected_recent = select(all_results,recent_window,spawning)
        window_size = len(selected_recent)
        from .execution.tranche_controller import active as active_recent_adapter
        from .execution.allocation_accounting import recent_gpu_h
        recent_adapter = active_recent_adapter(archive)
        recent_cost = recent_gpu_h(recent_adapter.ledger.read(),recent_window) if recent_adapter is not None else {'worker':None,'allocated':None}
        recent_allocated_worker_gpu_h = recent_cost['worker']
    timing.mark('window_and_coverage')
    clustering_phase = cluster_evidence_results(
        ResultClusteringRequest(
            results=all_results,
            target=target,
            spawning_actions=spawning,
            window_size=window_size,
            foldseek_config=cfg.foldseek,
            sequence_config=cfg.sequence_dedup,
            recent_result_ids=frozenset(r.result_id for r in selected_recent) if recent_window is not None else None,
        )
    )

    timing.mark('clustering')
    window_results = selected_recent if recent_window is not None else all_results[len(all_results)-window_size:]
    active_hyps = campaign_active_view(all_hypotheses)

    # Build archive-derived execution context before assembling current evidence.
    charged_gpu_count, charged_gpu_h_scope = _charged_gpu_count_from_env()
    charged_gpu_h_total: float | None = None
    charged_gpu_h_recent: float | None = None
    if charged_gpu_count is not None:
        charged_gpu_h_total = max(0.0, elapsed_wall_h * charged_gpu_count)
        # Use the same exact allocation overlap as the recent evidence window.
        # The record-count library path retains its existing audit calculation.
        window_start_count = max(0, len(all_results) - window_size)
        charged_gpu_h_recent = (recent_cost['allocated'] if recent_window is not None else
            _charged_gpu_h_recent_for_window(prior_evidence,window_start_count,charged_gpu_h_total))
    prior_launches = list(archive_snapshot.launched_decisions)
    prior_dispatches = list(archive_snapshot.dispatch_records)
    prior_supervisors = list(archive_snapshot.supervisor_decisions)
    execution_realization = _execution_realization_summary(
        all_actions, prior_launches, prior_dispatches, prior_supervisors,
        recent_started_window_k=cfg.selector.mode_window_k,
    )
    # Bounded history preserves exact-source Planner state and realized work.
    timing.mark('execution_history')
    recent_tick_history = build_recent_tick_trajectory(
        prior_evidence=prior_evidence,
        actions=all_actions,
        dispatch_records=prior_dispatches,
        max_ticks=20,
        llm_call_records=archive_snapshot.llm_call_records,
        archive_id=comparison_archive_id,
    )
    timing.mark('recent_tick_history')
    # Current campaign history is built once by project_evidence before source freeze.
    if evidence_only:
        from .tick.archive_snapshot import build_work_records
        execution_realization = {**execution_realization, "work_records":
            build_work_records(all_actions, prior_dispatches, prior_launches, current_work=current_work, selected_candidate_ids=[],
                interrupted_candidate_ids={p for r in all_results if r.exit_status == "interrupted"
                                           for p in r.parent_ids})}

    tranche_summary, invalid_final_health = {}, {}
    if (archive.root / "sequence_tranches.json").is_file():
        from .execution.tranches import TrancheLedger
        _ledger = TrancheLedger(archive.root)
        summary_state = _ledger.read()
        tranche_summary = _ledger.summary(state=summary_state)
        # Whole-archive invalid finals by label and by family, so a family whose
        # draws are mostly rejected cannot keep looking cheap per design.
        invalid_final_health = _ledger.invalid_final_health(state=summary_state)
        del summary_state
    from .candidate_hypotheses import complete_hypothesis_sources
    diagnosis_hypotheses = all_hypotheses
    if comparison_archive_id is not None:
        diagnosis_hypotheses = complete_hypothesis_sources(
            all_hypotheses,
            (spawning[result.result_id] for result in all_results if result.result_id in spawning),
            archive,
        )
    evidence_phase = assemble_tick_evidence(
        EvidenceAssemblyRequest(
            archive_id=comparison_archive_id,
            source_result_refs=source_result_refs,
            evaluation_policy=archive_policy(archive),
            evaluation_state=tranche_summary,
            target=target,
            tick_id=tick_id,
            tick_id_int=tick_id_int,
            elapsed_wall_h=elapsed_wall_h,
            remaining_wall_h=remaining_wall_h,
            pending_children=pending_children,
            inflight_gpu_h=inflight_gpu_h,
            results=all_results,
            hypotheses=diagnosis_hypotheses,
            spawning_actions=spawning,
            prior_evidence=prior_evidence,
            clustering=clustering_phase,
            window_size=window_size,
            recent_window_h=cfg.recent_window_h,
            recent_window=recent_window,
            recent_allocated_worker_gpu_h=recent_allocated_worker_gpu_h,
            worker_wall_gpu_count=cfg.worker_wall_gpu_count,

            enable_exemplars=cfg.enable_exemplars,
            charged_gpu_count=charged_gpu_count,
            charged_gpu_h_total=charged_gpu_h_total,
            charged_gpu_h_recent=charged_gpu_h_recent,
            charged_gpu_h_scope=charged_gpu_h_scope,
            recent_ticks_history=recent_tick_history,

            invalid_final_health=invalid_final_health,
            execution_realization=execution_realization,
        )
    )
    evidence = evidence_phase.evidence
    advisory_rows = {}
    if (archive.root / "sequence_tranches.json").is_file():
        # Cumulative advisory memory of complex-prediction (R) and mouse observations: every
        # design entry carries exact refs; blinded rows are excluded as in task_context.
        # Advisory only: never an input to strict/SU counting or selection.
        from dataclasses import replace as _replace
        from .observations.memory import build as advisory_memory
        from .execution.tranche_controller import active as active_tranches
        try:
            # The campaign target structure names the hotspots in each prediction.
            memory_fields = advisory_memory(_ledger.read(), {r.result_id: r for r in all_results},
                                            hotspots=list(target.hotspots or ()), rows=True,
                                            target_pdb=getattr(active_tranches(archive), "target_pdb", None))
        except Exception as exc:  # noqa: BLE001 - advisory evidence never blocks planning
            memory_fields = {"advisory_observation_summary": {
                "status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"[:300]}}
        # Each design's results go on its input row (project_evidence), not into the evidence record.
        advisory_rows = memory_fields.pop("advisory_by_ref", {})
        evidence = _replace(evidence, **memory_fields)
    timing.mark('evidence_assembly')
    print('[tick_preparation]', json.dumps({'tick_id': tick_id, 'evidence_only': evidence_only,
          **timing.document()}), file=sys.stderr, flush=True)
    from . import decision_phase
    if decision_phase.current() is not None:  # only inside a controller decision
        decision_phase.set_phase(decision_phase.BUILDING_REQUEST)
    planner_call, supervisor_call = call_planner, call_supervisor
    from . import campaign_contract
    # The controller's evidence-only state probe needs no campaign projection
    # (snapshot write, Proton admission, root clustering, pH reservation review).
    if not evidence_only:
        from dataclasses import replace
        from functools import partial
        from .execution.tranche_controller import active as active_tranches
        from .execution.campaign_runtime import project_evidence, resolve_context_refs
        from .execution import control_actions as rejections
        from .execution.provider_budget import reinvocation_allowed
        if cfg.unified_reasoner:
            raise ValueError("Unified reasoner is not qualified for campaign intents/actions")
        adapter = active_tranches(archive)
        if adapter is None:
            raise ValueError("Campaign tick requires an active sequence-tranche controller")
        # A control-only review launches nothing, so it never offers standby.
        standby_option = ({"standby_slots": int(standby_slots)}
                          if standby_slots > 0 and not control_review_only else {})
        # A control review lists the pending standby launches it may stop (a re-projection,
        # ``refreshed_context``, takes them from the context it re-projects).
        pending_standby = {"standby": tuple(standby)} if standby else {}
        evidence = project_evidence(adapter, evidence, actions=archive_snapshot.actions, current_work=current_work,
                                    slots=cfg.available_slots, control_only=control_review_only,
                                    review_batch_ids=review_batch_ids,
                                    near_miss_clusters=clustering_phase.near_miss_cluster_by_result_id,
                                    classified_results=all_results, spawning_actions=spawning,
                                    dispatch_records=prior_dispatches, launch_records=prior_launches,
                                    advisory_rows=advisory_rows, **standby_option, **pending_standby,
                                    **({"standby_requested": int(standby_requested)} if standby_option else {}))
        from .observations.automatic import ensure as ensure_automatic_observations
        automatic_changed = ensure_automatic_observations(
            adapter, evidence, all_results, spawning_actions=spawning, remaining_wall_h=remaining_wall_h)
        if adapter.review_ph_reservation(evidence.task_context) or automatic_changed:
            evidence = rejections.refreshed_context(adapter, evidence, classified_results=all_results, spawning_actions=spawning,
                                                    **standby_option)

        shared_contexts = {}
        role_cycles = {}  # One deadline per role, including refresh and semantic rewrite.

        def bind_roles(current):
            # Bounded lookups resolve against the exact context each role call receives.
            resolver = partial(resolve_context_refs, adapter, current.task_context)
            shared = shared_contexts.setdefault(current.task_context['context_sha256'], {})
            shared['role_cycles'] = role_cycles
            return (partial(call_planner, context_resolver=resolver, shared_context=shared),
                    partial(call_supervisor, context_resolver=resolver, shared_context=shared))

        def refresh(current):
            return rejections.refreshed_context(adapter, current, classified_results=all_results, spawning_actions=spawning,
                                                **standby_option)
        planner_call, supervisor_call = bind_roles(evidence)
    naive_strict_total = evidence_phase.strict_total
    naive_strict_window = evidence_phase.strict_window

    if control_review_only:
        from .supervisor import build_user_prompt as control_prompt, supervisor_system_prompt
        archive.append(_archived_evidence(evidence))
        if on_published_evidence is not None:
            on_published_evidence(evidence)
        applied_action_count, rejected, responses, attempt = 0, {}, {}, 0
        while True:
            started = time.time()
            sup = supervisor_call(evidence, active_hyps, [], cfg=cfg.supervisor)
            archive.append(_llm_call_record("supervisor", tick_id=tick_id, cfg_model=cfg.supervisor.model,
                prompt_text=supervisor_system_prompt(campaign_context=getattr(evidence, "task_context", None))
                + "\n" + control_prompt(evidence, active_hyps, []),
                raw_text=sup.raw_text, valid=sup.valid, fail_reason=sup.fail_reason,
                # A valid no-op in a control-only tick executes no fallback policy.
                abstain=sup.abstain, fallback=not sup.valid, latency_s=time.time() - started,
                usage={**sup.usage, "invoked": True, "invocation_path": "existing_work_control",
                       "rejection_reinvocation": attempt}))
            decision_id = f"control:{tick_id}" + (f":r{attempt}" if attempt else "")
            rows = _role_rejections(adapter, evidence, sup, decision_id=decision_id, attempt=attempt,
                                    apply=lambda: rejections.apply_actions(adapter, evidence.task_context,
                                        sup.actions, [], decision_id=decision_id, source_hypotheses=active_hyps, attempt=attempt,
                                        reference_origin=(sup.usage.get("reference_restoration") or {}).get("reference_origin")), control_only=True)
            if isinstance(rows, rejections.ActionResult):
                applied_action_count, responses = len(rows.responses), rows.responses
                rejected = rejections.partial_summary(rows) if rows.rejected else {}
                break
            if not rows:
                break
            rejected = rejections.decision_summary(rows)
            archive.append(_supervisor_decision_record(sup, tick_id=tick_id,
                fallback_used=False, clamps=[], transaction_rejection=rejected))
            sup = replace(sup, valid=False, abstain=True, fail_reason=rows[0]["reason"], actions=[])
            if attempt or not reinvocation_allowed(archive.root):
                break
            attempt += 1
            evidence = refresh(evidence)
            planner_call, supervisor_call = bind_roles(evidence)
        return {"tick_id": tick_id, "control_review_only": True, "valid": sup.valid, "abstain": sup.abstain,
                "applied_action_count": applied_action_count,
                "transaction_rejection": rejected, "rejection_reinvocations": attempt,
                "action_responses": responses,
                "resolved_model_status": sup.usage.get("resolved_model_status", "unknown")}

    if evidence_only:
        return build_evidence_only_summary(
            tick_id=tick_id,
            target_id=target.target_id,
            evidence=evidence,
            all_result_count=len(all_results),
            window_result_count=len(window_results),
            strict_total=naive_strict_total,
            strict_window=naive_strict_window,
        )

    # Initialize the shared phase inputs for the T-REX controller.
    skip_llm = False
    reuse_mixture: dict[str, float] | None = None
    archive.append(_archived_evidence(evidence))
    if on_published_evidence is not None:
        on_published_evidence(evidence)

    # ----- 2. Planner proposal ---------------------
    proposal_request = (
        ProposalPhaseRequest(
            archive=archive,
            evidence=evidence,
            active_hypotheses=active_hyps,
            warmstart_missing_families=frozenset(
                warmstart_missing_families
            ),
            warmstart_seen=warmstart_seen,
            unavailable_families=frozenset(
                cfg.unavailable_families or ()
            ),
            planner_config=cfg.planner,
            tick_id=tick_id,
            tick_number=tick_id_int,
            reuse_prior_plan=skip_llm,
            bootstrap_seed_action_families=(
                [family for family, _ in configured_warmstart_families()]
            ),
            critic_config=cfg.critic,

        )
    )
    proposal_dependencies = ProposalPhaseDependencies(
        call_planner=planner_call,
        # Role call records carry their attempt number (0 first call, 1 re-ask).
        build_llm_call_record=partial(_llm_call_record, attempt=0),
        build_prompt_audit_snapshot=partial(
            _prompt_audit_snapshot, family_signals=evidence_phase.family_signals
        ),
    )
    proposal_phase = run_proposal_phase(proposal_request, proposal_dependencies)
    for proposal_record in proposal_phase.records_to_append:
        archive.append(proposal_record)

    # ----- 3. Candidate validation ---------------------------------------
    candidate_request = (
        CandidatePhaseRequest(
            hypotheses=list(proposal_phase.hypotheses),
            evidence=evidence,
            include_warmstart=not warmstart_seen,
            warmstart_completed_families=frozenset(
                warmstart_completed_families
            ),
            results=all_results,
            existing_actions=all_actions,
            prior_launches=prior_launches,
            spawning_actions=spawning,
        )
    )
    candidate_phase = build_candidate_phase(candidate_request)
    if not skip_llm:
        # Typed receipts for rejected Planner output/cards; at most one
        # informed re-invocation in this tick when no valid candidate survived.
        from dataclasses import replace
        for planner_attempt in (0, 1):
            rows = _planner_rejections(adapter, evidence, proposal_phase, attempt=planner_attempt, tick_id=tick_id)
            rejections.record_rejections(adapter, rows)
            # A citation-drop receipt informs the next decision; it is not a rejection to re-ask on.
            rejected_rows = [row for row in rows if row["code"] != rejections.CITATION_DROP_CODE]
            if (not rejected_rows or planner_attempt or candidate_phase.feasible_candidates
                    or not reinvocation_allowed(archive.root)):
                if planner_attempt and rows:
                    # The view was refreshed before this re-ask; show the Supervisor
                    # the receipts the re-ask itself just recorded.
                    evidence = refresh(evidence)
                    planner_call, supervisor_call = bind_roles(evidence)
                break
            from .llm.planner_repair import repair_context
            repair = repair_context(proposal_phase.planner_output, rows, evidence.task_context)
            evidence = refresh(evidence)
            planner_call, supervisor_call = bind_roles(evidence)
            planner_call = partial(planner_call, attempt=planner_attempt + 1)  # the re-ask gets its own card IDs
            if repair is not None:
                planner_call = partial(planner_call, repair_context=repair)
            proposal_phase = run_proposal_phase(replace(proposal_request, evidence=evidence),
                                                replace(proposal_dependencies, call_planner=planner_call,
                                                        build_llm_call_record=partial(
                                                            _llm_call_record, attempt=planner_attempt + 1)))
            for proposal_record in proposal_phase.records_to_append:
                archive.append(proposal_record)
            candidate_phase = build_candidate_phase(replace(candidate_request, evidence=evidence,
                                                            hypotheses=list(proposal_phase.hypotheses)))
    planner_out = proposal_phase.planner_output
    from .state_assessment import for_call as planner_state_for_call
    planner_record = next((row for row in proposal_phase.records_to_append
                           if isinstance(row, LLMCallRecord) and row.role == "planner"), None)
    planner_assessment = (planner_state_for_call(planner_record, campaign_contract.shared_context(evidence)["archive_id"])
                          if planner_record is not None else None)
    planner_lat = proposal_phase.planner_latency_seconds
    hyps = list(proposal_phase.hypotheses)
    planner_fb_reason = proposal_phase.fallback_reason
    candidates = list(candidate_phase.candidates)
    selector_pool = list(candidate_phase.feasible_candidates)
    pending_chain = list(candidate_phase.pending_chain_candidates)
    for candidate in candidates:
        archive.append(candidate)

    if candidate_phase.infeasible_candidate_count:
        print(
            "  [candidate_filter] "
            f"{candidate_phase.infeasible_candidate_count} infeasible "
            "candidate(s) archived but hidden from Supervisor/Selector",
            flush=True,
        )
    if pending_chain:
        print(
            f"  [auto_chain] {len(pending_chain)} pending chain candidate(s) "
            "handled by bounded reserve/backfill lane",
            flush=True,
        )

    # ----- 4. Supervisor --------------------------------------------------
    from .candidate_hypotheses import load_observation_input_refs
    supervision_hypotheses = complete_hypothesis_sources(hyps, selector_pool, archive)
    supervision_observation_inputs = load_observation_input_refs(archive, selector_pool)
    supervision_request = (
        SupervisionPhaseRequest(
            evidence=evidence,
            hypotheses=hyps,
            candidates=selector_pool,
            planner_assessment=planner_assessment,
            planner_fallback_reason=planner_fb_reason,
            supervisor_config=cfg.supervisor,
            tick_id=tick_id,
            reuse_prior_plan=skip_llm,
            reuse_mode_mixture=reuse_mixture,
        )
    )
    supervision_dependencies = SupervisionPhaseDependencies(
        call_supervisor=supervisor_call,
        build_llm_call_record=partial(_llm_call_record, attempt=0),
        build_prompt_audit_snapshot=partial(
            _prompt_audit_snapshot, family_signals=evidence_phase.family_signals
        ),
    )

    def supervise_and_select(current, dependencies):
        from .execution.active_work import waiting_for_first_results
        context = current.task_context
        skip_empty = (not skip_llm and not supervision_hypotheses and not selector_pool
                      and waiting_for_first_results(context, now=time.time())
                      and adapter.ledger.read()["revision"] == context["ledger_revision"])
        phase = run_supervision_phase(replace(supervision_request, evidence=current), dependencies,
            skip_empty=skip_empty,
            **({"source_hypotheses": supervision_hypotheses}
               if len(supervision_hypotheses) > len(hyps) else {}),
            **({"observation_inputs": supervision_observation_inputs} if supervision_observation_inputs else {}))
        archive.append(phase.llm_call_record)
        # ----- 5. Selection -----------------------------------------------
        selection = select_live_tick_launches(
            SelectionPhaseRequest(
                evidence=current,
                candidates=selector_pool,
                supervisor_output=phase.supervisor_output,
                selector_config=cfg.selector,
                tick_id=tick_id,
                fallback_reason=phase.fallback_reason,
            )
        )
        return phase, selection

    from dataclasses import replace
    supervision_phase, selection_phase = supervise_and_select(evidence, supervision_dependencies)
    sup_out = supervision_phase.supervisor_output
    launches = list(selection_phase.launches)
    rejected = {}
    standby = ()
    for supervisor_attempt in (0, 1):
        selected_ids = {launch.candidate_id for launch in launches}
        decision_id = f"tick:{tick_id}" + (f":r{supervisor_attempt}" if supervisor_attempt else "")
        if not (sup_out.valid and not sup_out.abstain
                and sup_out.usage.get("resolved_model_status") == "verified") and launches:
            raise ValueError("Unverified provider cannot grant dispatch authority")
        pool_ids = {c.candidate_id for c in selector_pool}
        adaptive_pool = adapter.adaptive and rejections._a5x() and not control_review_only
        def ready_offers(result):
            return rejections.standby_launches(
                result, sup_out, selector_pool, context=evidence.task_context, tick_id=tick_id,
                decision_id=decision_id, limit=int(standby_slots), source_hypotheses=hyps, adaptive=adaptive_pool,
                reference_origin=(sup_out.usage.get("reference_restoration") or {}).get("reference_origin"))

        def stage_ready(result):
            from .execution.ready_pool import ReadyPool
            nonlocal standby
            standby = ready_offers(result)
            return ReadyPool(archive.root).stage(standby) if standby else None

        rows = _role_rejections(adapter, evidence, sup_out, decision_id=decision_id, attempt=supervisor_attempt,
            apply=lambda: rejections.apply_actions(adapter, evidence.task_context, sup_out.actions,
                [c for c in selector_pool if c.candidate_id in selected_ids], decision_id=decision_id,
                source_hypotheses=hyps, reference_origin=(sup_out.usage.get("reference_restoration") or {}).get("reference_origin"),
                selected_launches=launches, candidate_decisions=sup_out.candidate_decisions,
                dispatch_slots=cfg.selector.available_slots, attempt=supervisor_attempt,
                stage_ready=stage_ready if adaptive_pool else None,
                startup_offers=rejections.ranked_startup_offers(sup_out, selector_pool, evidence.task_context) if adaptive_pool else None,
                ranked_candidate_ids=[d.candidate_id for d in sup_out.candidate_decisions
                                      if d.candidate_id in pool_ids]))
        if not isinstance(rows, rejections.ActionResult):
            standby = ()
        elif (adaptive_pool and rows.replayed) or (standby_slots > 0 and not (adaptive_pool or control_review_only)):
            standby = ready_offers(rows)
        if isinstance(rows, rejections.ActionResult):
            approved = set(rows)
            launches = [launch for launch in launches if launch.candidate_id in approved]
            rejected = rejections.partial_summary(rows) if rows.rejected else {}
            break
        if not rows:
            launches = []
            rejected = {}
            break
        rejected = rejections.decision_summary(rows)
        launches = []
        sup_out = replace(sup_out, valid=False, abstain=True, fail_reason=rows[0]["reason"],
                          candidate_decisions=[], actions=[])
        if supervisor_attempt or not reinvocation_allowed(archive.root):
            break
        archive.append(_supervisor_decision_record(sup_out, tick_id=tick_id, fallback_used=False, clamps=[],
            selector_debug={**selection_phase.selector_debug, "selected_candidate_ids": [],
                            "transaction_rejected": True}, transaction_rejection=rejected))
        evidence = refresh(evidence)
        planner_call, supervisor_call = bind_roles(evidence)
        supervision_phase, selection_phase = supervise_and_select(
            evidence, replace(supervision_dependencies, call_supervisor=supervisor_call,
                              build_llm_call_record=partial(
                                  _llm_call_record, attempt=supervisor_attempt + 1)))
        sup_out = supervision_phase.supervisor_output
        launches = list(selection_phase.launches)
    sup_lat = supervision_phase.supervisor_latency_seconds
    sup_fb_reason = supervision_phase.fallback_reason
    sel_debug = selection_phase.selector_debug
    if rejected:
        sel_debug = {**sel_debug, "selected_candidate_ids": [launch.candidate_id for launch in launches],
                     "transaction_rejected": True}
    if standby:
        sel_debug = {**sel_debug, "standby_candidate_ids": [item.candidate.candidate_id for item in standby]}
    for launch in launches:
        archive.append(launch)

    archive.append(
        _supervisor_decision_record(
            sup_out,
            tick_id=tick_id,
            fallback_used=sup_fb_reason is not None,
            clamps=list(sel_debug.get("clamp_log", [])),
            selector_debug=sel_debug,
            transaction_rejection=rejected,
        )
    )

    # ----- 6. User-facing summary ----------------------------------------
    summary = build_live_tick_summary(
        LiveTickSummaryRequest(
            tick_id=tick_id,
            target_id=target.target_id,
            evidence=evidence,
            all_result_count=len(all_results),
            window_result_count=len(window_results),
            strict_total=naive_strict_total,
            strict_window=naive_strict_window,
            critic_enabled=cfg.critic.enabled,
            critic_flags=list(proposal_phase.critic_flags),
            planner_output=planner_out,
            planner_assessment=planner_assessment,
            planner_latency_seconds=planner_lat,
            candidates=candidates,
            supervisor_output=sup_out,
            supervisor_latency_seconds=sup_lat,
            selector_debug=sel_debug,
            launches=launches,
            fallback_reason=sup_fb_reason,
        )
    )
    if standby:
        summary["standby_launches"] = standby
    return summary


# ---------------------------------------------------------------------------
# Standalone planning entry point (refused)
# ---------------------------------------------------------------------------

def main() -> None:
    """Refuse standalone planning; campaigns use the T-REX controller entry."""
    import argparse

    message = (
        "Standalone live-tick planning is not supported. Use 'trex design <campaign.yaml>' "
        "with a prepared T-REX controller campaign."
    )
    parser = argparse.ArgumentParser(description=message)
    parser.parse_known_args()
    parser.exit(4, message + "\n")


if __name__ == "__main__":
    main()
