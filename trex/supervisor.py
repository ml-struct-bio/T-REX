"""Supervisor calls and validation of candidate rankings; typed actions are checked in trex.execution.control_actions."""

from __future__ import annotations
from .prompt_resources import text as _prompt_text

import json
import time
from dataclasses import dataclass
from typing import Any

from trex.llm import create_client
from .target_context import context_for_prompt, context_refs

from .cross_campaign_memory import (
    cross_campaign_memory_evidence_refs,
    cross_campaign_memory_for_prompt,
)
from .evidence_refs import EVIDENCE_REF_PREFIXES, evidence_ref_allowed
from .candidate_hypotheses import (candidate_hypothesis_refs, candidate_hypothesis_ids, hypothesis_ref, candidate_evidence_refs,
                                   hypothesis_revision_index, candidate_source_hypotheses, candidate_intent_contracts)
from .refilter_roles import infer_refilter_role
from .candidate_comparisons import local_baseline_id
from .schemas import hypothesis_proposals, hypothesis_action_families, ActionCandidate, CandidateDecision, EvidenceSummary, HypothesisCard, SupervisorOutput, hypothesis_description



def supervisor_system_prompt(*, compact_output=False, output_profile="supervisor_explanation", campaign_context=None) -> str:
    """Use the current ranking/action contract in every supported mode."""
    from . import campaign_contract
    prompt = campaign_contract.system_prompt("supervisor", campaign_context=campaign_context)
    prompt += "\n" + _prompt_text("state.assessment")
    prompt += "\nplanner_assessment is the Planner assessment of its exact input_ref snapshot, not a measurement or action authority. Review the source observations; explain disagreement in your existing rationale without emitting a replacement label."
    if compact_output:
        from .output_compaction import supervisor_prompt
        prompt = supervisor_prompt(prompt, profile=output_profile)
    return prompt


def _generation_headroom(candidate, evidence):
    """Standalone GPU generation ceiling in the decision snapshot, before other new launches."""
    from .execution.deadline import single_worker_gpu_cap
    from .decision_rule_profiles import a5x_decision_rules
    from .methods.resolve import initial_l_quota
    context = evidence.task_context
    capability = context.get("capabilities", {}).get(candidate.method_family, {})
    if (not capability.get("executable") or candidate.method_family == "structure_refilter"
            or (capability.get("native_setup") or {}).get("native_resource") == "cpu"):
        return None
    focus = context.get("decision_focus", {})
    resources = focus.get("resources", {})
    remaining = resources.get("remaining_unreserved_GPU_h", resources.get("remaining_gpu_h"))
    options = focus.get("affordable_options", {})
    bound = capability.get("output_bound_semantics")
    unit = options.get("canonical_evaluation_reservation_per_unique_sequence_gpu_h")
    if candidate.method_family.startswith("complexa_") and "complexa_inline_evaluation_reservation_gpu_h" in options:
        # Judged by Complexa's own AF2 check: the launch reserves no canonical L.
        unit = options["complexa_inline_evaluation_reservation_gpu_h"]
    size = options.get("initial_tranche_max_unique_sequences")
    if remaining is None or unit is None or size is None or not bound:
        return None
    try:
        quota = initial_l_quota(bound, candidate.config_delta, tranche_size=size, family=candidate.method_family)
    except (KeyError, ValueError):
        return None
    headroom = max(0., remaining - quota * unit)
    allocation = evidence.evaluation_state.get("allocation_accounting", {})
    if allocation.get("deadline") is None or not a5x_decision_rules():
        return headroom
    return single_worker_gpu_cap(headroom, deadline=allocation["deadline"], start=context["current_time_unix"])


def _candidate_for_prompt(c: ActionCandidate, *, evidence: EvidenceSummary | None=None, source_index=None) -> dict[str, Any]:
    try:
        from .capability_registry import default_registry
        cap = default_registry().get(c.method_family)
    except Exception:
        cap = None
    outputs_diagnostic_only = bool(getattr(cap, 'outputs_diagnostic_only', False))
    refilter_role = infer_refilter_role(c)
    prompt_row = {'candidate_id': c.candidate_id, **({'hypothesis_refs': [ref.to_dict() for ref in candidate_hypothesis_refs(c)]}), 'method_family': c.method_family, 'config_delta': dict(c.config_delta or {}), 'refilter_role': refilter_role, 'parent_result_id': c.parent_result_id, 'baseline_result_id': local_baseline_id(c, archive_id=(getattr(evidence, 'task_context', None) or {}).get('archive_id')), 'requires_parent_pdb': bool(getattr(cap, 'requires_parent_pdb', False)), 'outputs_diagnostic_only': outputs_diagnostic_only}
    from .campaign_profiles import goal_profile
    goal_profile()  # profile validation: raises on ``legacy`` or an unknown value
    try:
        contracts = candidate_intent_contracts(c, source_index, archive_id=(getattr(evidence, 'task_context', None) or {}).get('archive_id'))
        rendered = [_contract_for_prompt(contract) for contract in contracts]
        prompt_row['intent_contract'] = rendered[0] if len(rendered) == 1 else rendered
    except ValueError as exc:
        prompt_row['intent_contract'] = {**_contract_for_prompt(c.intent_contract), 'source_unavailable': str(exc)}
    if evidence is not None:
        from .evidence.route_ledger import candidate_history
        headroom = _generation_headroom(c, evidence)
        if headroom is not None:
            prompt_row['max_generation_gpu_h_now'] = headroom
        prompt_row['recorded_setup_history'] = candidate_history(c, evidence.route_ledger)
        prompt_row['subject_ref'] = {'archive_id': evidence.task_context['archive_id'], 'kind': 'candidate', 'local_id': c.candidate_id}
    return prompt_row


def _contract_for_prompt(contract):
    """Campaign intent contract without file paths or duplicated card narrative."""
    if not isinstance(contract, dict):
        return contract
    out = dict(contract)
    for key in ("frozen_parent", "frozen_metric_reference"):
        if isinstance(out.get(key), dict):
            out[key] = {"sha256": out[key].get("sha256")}
    execution = out.get("proton_execution")
    if isinstance(execution, dict):
        from .proton.contracts import execution_metadata
        metadata = execution_metadata(execution)
        out["proton_execution"] = {k: metadata[k] if k in metadata else execution.get(k) for k in (
            "comparison_group_id", "stage", "family", "solver_profile_id", "origin_parent_key", "parent_ref")}
    out["narrative_fields"] = "hypotheses[] source entry; match exact hypothesis_refs when present"
    return out


def _hypothesis_for_prompt(h: HypothesisCard) -> dict[str, Any]:
    from . import campaign_contract
    from .campaign_contract import intent_fields
    from .campaign_profiles import goal_profile
    goal_profile()  # profile validation: raises on ``legacy`` or an unknown value
    intent = intent_fields(h)
    return {**intent, 'hypothesis_id': h.hypothesis_id, 'evidence_refs': list(h.evidence_refs or []), **{'description': h.description}, **{'proposals': hypothesis_proposals(h)}}


def build_user_prompt(evidence: EvidenceSummary, hypotheses: list[HypothesisCard], candidates: list[ActionCandidate], *, selector_context: dict[str, Any] | None=None, observation_inputs=None, source_index=None, planner_assessment=None) -> str:
    from .planner import build_evidence_for_prompt
    from . import campaign_contract
    observation_context = {'observation_inputs': {oid: {'ref': ref.to_dict()} if ref is not None else {'status': 'unavailable'} for (oid, ref) in observation_inputs.items()}} if observation_inputs else {}
    source_index = hypothesis_revision_index(hypotheses) if source_index is None else source_index
    payload = {**observation_context, **campaign_contract.historical_memory_context(), 'evidence': build_evidence_for_prompt(evidence), 'task_context': campaign_contract.prompt_context(evidence), 'hypotheses': [{**_hypothesis_for_prompt(h), 'ref': hypothesis_ref(h, archive_id=campaign_contract.shared_context(evidence)['archive_id']).to_dict()} for h in hypotheses], 'candidates': [_candidate_for_prompt(c, evidence=evidence, source_index=source_index) for c in candidates]}
    if planner_assessment is not None:
        payload["planner_assessment"] = planner_assessment
    proposals = campaign_contract.observation_proposals(hypotheses, campaign_contract.shared_context(evidence))
    if proposals:
        payload['observation_proposals'] = proposals
    return json.dumps(payload, sort_keys=True, separators=(',', ':'))


# ---------------------------------------------------------------------------
# Parsing + validation
# ---------------------------------------------------------------------------


def _extract_json(text: str) -> dict | None:
    """Read the outer response, never an inner object of malformed JSON.

    """
    from .llm.response_objects import select
    def validate(obj):
        ids = {d.get("candidate_id") for d in obj.get("candidate_decisions", []) if isinstance(d, dict)}
        return _validate_schema(obj, ids)
    return select(text, role="supervisor", validate=validate)[0]


VALID_MODES = {"exploit", "rescue", "explore"}


def _allowed_evidence_refs(
    evidence: EvidenceSummary,
    hypotheses: list[HypothesisCard],
    candidates: list[ActionCandidate],
    *,
    source_hypotheses=None,
    observation_inputs=None,
) -> set[str]:
    from .planner import build_evidence_for_prompt, route_evidence_refs_for_validation
    refs = {evidence.tick_id, "EvidenceSummary", "evidence", "summary"}
    refs.add(f"tick_{evidence.tick_id}")
    # Candidate rows may contain this Supervisor-only exact route join. The
    # prompt explicitly tells the model to use it, so citing either the block
    # or a dotted field within it must not trigger schema fallback.
    refs.add("matched_exact_route_value")
    # Normalization checks that full candidate paths exist in this call before
    # they reach the schema validator (including matched_exact_route_value).
    refs.add("candidates")
    refs.add("planner_assessment")
    refs.update(EVIDENCE_REF_PREFIXES)
    refs.update(cross_campaign_memory_evidence_refs())
    refs.update(context_refs(evidence.target_id))
    if evidence.task_context:
        # Parity with planner._allowed_evidence_refs (planner.py). The shared campaign
        # prompt tells BOTH roles that an exact typed ref from task_context.detail_refs is a
        # valid citation, so both allowlists must carry the same keys. Otherwise the
        # Supervisor could cite only the typed refs on a card or a hypothesis, and citing
        # any other supplied row would make the whole response unknown_evidence_refs ->
        # schema fallback, after a full paid role call. These are
        # this call's own hash-bound refs: RecordRef validates the archive UUID, the kind and
        # the row digest, so an unsupplied or foreign row is still not allowed.
        from .identity import RecordRef
        refs.update(RecordRef(**r).key for r in evidence.task_context["detail_refs"])
        refs.add("task_context")
    refs.update(route_evidence_refs_for_validation(evidence))
    # Keep this validator synchronized with the exact curated evidence payload
    # sent in build_user_prompt (including compacted/renamed scalars such as
    # recent_allocated_worker_gpu_h and dedup_trust).
    refs.update(str(k) for k in build_evidence_for_prompt(evidence).keys())
    origin = (evidence.task_context or {}).get("archive_id")
    for h in hypotheses:
        refs.add(h.hypothesis_id)
        refs.update(str(x) for x in (h.evidence_refs or []) if str(x))
        if origin:
            refs.add(hypothesis_ref(h, archive_id=origin).key)  # the exact hypotheses[].ref shown
    source_index = hypothesis_revision_index(source_hypotheses if source_hypotheses is not None else hypotheses)
    for c in candidates:
        refs.add(c.candidate_id)
        refs.add(f"candidate:{c.candidate_id}")
        refs.add(f"candidate::{c.candidate_id}")
        refs.update(str(x) for x in candidate_evidence_refs(c, source_index,
            archive_id=origin, observation_inputs=observation_inputs) if str(x))
        for card in candidate_source_hypotheses(c, source_index, archive_id=origin):
            refs.update(str(x) for x in (card.evidence_refs or []) if str(x))
        refs.update(str(x) for x in candidate_hypothesis_ids(c) if str(x))
        # The exact source-card refs shown on this candidate (this tick's cards are not
        # in task_context.detail_refs, which is built before the Planner runs).
        refs.update(ref.key for ref in candidate_hypothesis_refs(c))
        if c.parent_result_id:
            refs.add(c.parent_result_id)
        baseline = local_baseline_id(c, archive_id=origin)
        if baseline:
            refs.add(baseline)
    from .design_examples import design_evidence_ids
    refs.update(design_evidence_ids(evidence.design_examples))
    for item in evidence.recent_ticks_history or []:
        if isinstance(item, dict) and item.get("tick_id"):
            refs.add(str(item["tick_id"]))
    return refs


def _evidence_ref_allowed(ref: Any, allowed_refs: set[str]) -> bool:
    return evidence_ref_allowed(ref, allowed_refs)


def _validate_schema(obj: dict, known_candidate_ids: set[str], *,
                     allowed_evidence_refs: set[str] | None = None,
                     candidate_by_id: dict | None = None,
                     hypothesis_by_id: dict | None = None,
                     defer_action_shapes: bool = False,
                     allow_rank_gaps: bool = False,
                     require_explicit_trace: bool = False,
                     standby_candidate_ids=()) -> tuple[bool, str]:
    """Malformed model fields must activate fallback, not abort a controller tick."""
    try:
        return _validate_schema_impl(
            obj, known_candidate_ids, allowed_evidence_refs=allowed_evidence_refs,
            candidate_by_id=candidate_by_id, hypothesis_by_id=hypothesis_by_id,
            defer_action_shapes=defer_action_shapes,
            allow_rank_gaps=allow_rank_gaps,
            require_explicit_trace=require_explicit_trace,
            standby_candidate_ids=standby_candidate_ids,
        )
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError) as exc:
        return False, f"malformed_schema:{type(exc).__name__}"


def _validate_schema_impl(obj: dict, known_candidate_ids: set[str], *, allowed_evidence_refs: set[str] | None=None, candidate_by_id: dict[str, ActionCandidate] | None=None, hypothesis_by_id: dict[str, HypothesisCard] | None=None, defer_action_shapes: bool=False, allow_rank_gaps: bool=False, require_explicit_trace: bool=False, standby_candidate_ids=()) -> tuple[bool, str]:
    from . import campaign_contract
    from .execution.control_actions import validate_shape, validate_resource_increment
    if 'needs_context_refs' in obj or 'needs_context_pages' in obj:
        return (False, 'context_request_requires_bounded_lookup_not_action_repair')
    if not isinstance(obj.get('actions'), list) or len(obj['actions']) > 32:
        return (False, 'actions_must_be_bounded_list')
    for (action_index, action) in enumerate(obj['actions']):
        try:
            validate_shape(action, standby=standby_candidate_ids)
        except (ValueError, KeyError, TypeError) as exc:
            if defer_action_shapes:
                continue
            return (False, f'invalid_scientific_action:actions[{action_index}]:{exc}')
    for k in ('abstain', 'candidate_decisions'):
        if k not in obj:
            return (False, f'missing_top:{k}')
    if not isinstance(obj['abstain'], bool):
        return (False, 'abstain_not_bool')
    decs = obj['candidate_decisions']
    if not isinstance(decs, list):
        return (False, 'candidate_decisions_not_list')
    for (i, d) in enumerate(decs):
        if 'candidate_id' not in d:
            return (False, f'dec[{i}]:missing:candidate_id')
        if d['candidate_id'] not in known_candidate_ids:
            return (False, f"dec[{i}]:unknown_candidate_id:{d['candidate_id']}")
        from .output_compaction import explicit_trace
        if not explicit_trace(d):
            return (False, f'dec[{i}]:explicit_reasoning_trace_required')
        for k in ('candidate_id', 'mode', 'global_rank', 'evidence_refs'):
            if k not in d:
                return (False, f'dec[{i}]:missing:{k}')
        if not isinstance(d['evidence_refs'], list) or not d['evidence_refs']:
            return (False, f'dec[{i}]:evidence_refs_empty')
        if d['mode'] not in VALID_MODES:
            return (False, f'dec[{i}]:bad_mode')
        if type(d['global_rank']) is not int or d['global_rank'] < 1:
            return (False, f'dec[{i}]:bad_global_rank')
        if d.get('startup_grant') is not None:
            try:
                validate_resource_increment(d['startup_grant'])
            except ValueError as exc:
                return False, f'dec[{i}]:invalid_startup_grant:{exc}'
        if allowed_evidence_refs is not None:
            bad_refs = [str(ref) for ref in d['evidence_refs'] if not _evidence_ref_allowed(ref, allowed_evidence_refs)]
            if bad_refs:
                return (False, f'dec[{i}]:unknown_evidence_refs:{bad_refs[:3]}')
    seen_candidates: dict[str, str] = {}
    for d in decs:
        cid = d['candidate_id']
        if cid in seen_candidates:
            return (False, f"duplicate_candidate_across_modes:{cid}({seen_candidates[cid]} and {d['mode']})")
        seen_candidates[cid] = d['mode']
    global_ranks = [d['global_rank'] for d in decs]
    if len(set(global_ranks)) != len(global_ranks):
        return (False, 'dup_global_rank')
    if not allow_rank_gaps and sorted(global_ranks) != list(range(1, len(global_ranks) + 1)):
        return (False, 'noncontiguous_global_rank')
    return (True, '')


def _independent_decisions(obj, known_ids, *, payload, allowed_refs, candidate_by_id, hypothesis_by_id, source_expansions=(), current_time_unix=None):
    """Reject only invalid choices; never complete fields or renumber accepted ranks.

    Actions retain their raw form for the existing transactional per-action validator.
    Whole-object ambiguity is resolved before this function, never by salvaging or
    combining competing objects.
    """
    from collections import Counter
    from .evidence_refs import normalize_input_references
    kwargs = dict(allowed_evidence_refs=allowed_refs, candidate_by_id=candidate_by_id,
                  hypothesis_by_id=hypothesis_by_id, defer_action_shapes=True, require_explicit_trace=True)
    if not isinstance(obj.get("candidate_decisions"), list):
        return obj, {}, _validate_schema(obj, known_ids, **kwargs)
    outside = {**obj, "candidate_decisions": []}
    top_ok = _validate_schema(outside, known_ids, **kwargs)
    if not top_ok[0]:
        return obj, {}, top_ok
    decisions = obj["candidate_decisions"]
    counts = Counter(d.get("candidate_id") for d in decisions if isinstance(d, dict)
                     and isinstance(d.get("candidate_id"), str))
    ranks = Counter(d.get("global_rank") for d in decisions if isinstance(d, dict)
                    and type(d.get("global_rank")) is int)
    kept, invalid, drops, rejected = [], [], [], []
    for index, original in enumerate(decisions):
        cited, local_drops, local_rejected = _drop_invalid_decision_citations(
            {**outside, "actions": [], "candidate_decisions": [original]}, payload, allowed_refs,
            source_expansions=source_expansions)
        drops.extend({**row, "decision_index": index} for row in local_drops)
        rejected.extend({**row, "decision_index": index} for row in local_rejected)
        if local_rejected:
            continue
        decision = cited["candidate_decisions"][0]
        if isinstance(decision, dict) and decision.get("startup_grant") is not None:
            from .execution.control_actions import validate_resource_increment
            try:
                validate_resource_increment(decision["startup_grant"], clock=current_time_unix)
            except ValueError as exc:
                # Keep the ranking and any independently valid explicit action.
                invalid.append({"decision_index": index, "candidate_id": decision.get("candidate_id"),
                                "field": "startup_grant", "reason": str(exc)})
                decision = {key: value for key, value in decision.items() if key != "startup_grant"}
        probe = {**outside, "candidate_decisions": [decision]}
        ok, reason = _validate_schema(probe, known_ids, allow_rank_gaps=True, **kwargs)
        if ok and (counts[decision["candidate_id"]] > 1 or ranks[decision["global_rank"]] > 1):
            ok, reason = False, "ambiguous_candidate_or_rank"
        if ok and decision["global_rank"] > len(decisions):
            ok, reason = False, "noncontiguous_global_rank"
        if ok and normalize_input_references(
                decision, payload, allowed_refs, source_expansions=source_expansions)[2]:
            ok, reason = False, "unresolved_input_evidence_refs"
        if ok:
            kept.append(decision)
        else:
            invalid.append({"decision_index": index, "candidate_id": decision.get("candidate_id")
                            if isinstance(decision, dict) else None, "reason": reason})

    result = {**obj, "candidate_decisions": kept}
    audit = {"evidence_reference_drops": drops, "decision_citation_rejections": rejected,
             "decision_unit_rejections": invalid}
    if obj["candidate_decisions"] and not kept and not obj["actions"]:
        return result, audit, (False, "no_valid_candidate_decisions:" + (invalid[0]["reason"] if invalid else "no_resolvable_evidence_refs"))
    return result, audit, _validate_schema(result, known_ids, allow_rank_gaps=True, **kwargs)


def _materialize_decisions(obj: dict) -> list[CandidateDecision]:
    """Materialize the validated ranking and one explanation per decision."""
    return [CandidateDecision(candidate_id=d["candidate_id"], mode=d["mode"],
        evidence_refs=list(d["evidence_refs"]), global_rank=int(d["global_rank"]),
        reasoning_trace=d["reasoning_trace"], startup_grant=d.get("startup_grant")) for d in obj["candidate_decisions"]]


# ---------------------------------------------------------------------------
# Top-level call
# ---------------------------------------------------------------------------


def _drop_invalid_decision_citations(obj: dict, payload: str, allowed_refs: set[str], *, source_expansions=()):
    """Drop only invalid citation strings from Supervisor decisions.

    A decision left with no valid citation, or citing an unresolved typed ref (typed refs
    stay hash-checked), is removed alone; ranks are kept and nothing is rewritten.
    Returns (obj, drops, rejected_decisions); unchanged when an invalid ref lies outside
    the decisions.
    """
    from .evidence_refs import invalid_citation_code, normalize_input_references
    decisions = obj.get("candidate_decisions") if isinstance(obj, dict) else None
    if not isinstance(decisions, list):
        return obj, [], []
    outside = {k: v for k, v in obj.items() if k != "candidate_decisions"}
    if normalize_input_references(outside, payload, allowed_refs, source_expansions=source_expansions)[2]:
        return obj, [], []
    kept, drops, rejected = [], [], []
    for index, decision in enumerate(decisions):
        refs = decision.get("evidence_refs") if isinstance(decision, dict) else None
        if not isinstance(refs, list):
            kept.append(dict(decision) if isinstance(decision, dict) else decision)
            continue
        good, bad, typed_bad = [], [], []
        for ref in refs:
            probe = {"candidate_id": decision.get("candidate_id"), "evidence_refs": [ref]}
            fixed, _, invalid = normalize_input_references(
                probe, payload, allowed_refs, source_expansions=source_expansions)
            value = fixed["evidence_refs"][0] if fixed["evidence_refs"] else ref
            typed = isinstance(ref, dict) or (isinstance(ref, str) and ref.lstrip().startswith("{"))
            if invalid or not _evidence_ref_allowed(value, allowed_refs):
                (typed_bad if typed else bad).append(ref if isinstance(ref, str) else json.dumps(ref, sort_keys=True))
            else:
                good.append(value)
        if not bad and not typed_bad:
            kept.append({**decision, "evidence_refs": good})
            continue
        entry = {"decision_index": index, "candidate_id": decision.get("candidate_id"),
                 "dropped": [*bad, *typed_bad][:8], "kept": len(good) if not typed_bad else 0,
                 "reasons": [{"ref": ref, "code": invalid_citation_code(ref)} for ref in [*bad, *typed_bad][:8]]}
        if typed_bad or not good:
            rejected.append({**entry, "rejected": True})
            continue
        drops.append(entry)
        kept.append({**decision, "evidence_refs": good})
    return {**obj, "candidate_decisions": kept}, drops, rejected


@dataclass(frozen=True)
class SupervisorCallConfig:
    model: str = "claude-cli/claude-opus-5"
    base_url: str = ""  # Compatibility field; no endpoint is used.
    # Bound output length while allowing complete structured responses.
    max_tokens: int = 16384
    enable_thinking: bool = True
    effort: str | None = "medium"
    capture_thinking: bool = True
    timeout_s: float = 300.0
    max_retries: int = 1
    # CLI repeatability is measured empirically; temperature is unavailable.
    temperature: float | None = None


def call_supervisor(
    evidence: EvidenceSummary,
    hypotheses: list[HypothesisCard],
    candidates: list[ActionCandidate],
    *,
    cfg: SupervisorCallConfig | None = None,
    selector_context: dict[str, Any] | None = None,
    context_resolver=None,
    shared_context=None,
    source_hypotheses: list[HypothesisCard] | None = None,
    observation_inputs=None,
    planner_assessment=None,
) -> SupervisorOutput:
    cfg = cfg or SupervisorCallConfig()
    known_ids = {c.candidate_id for c in candidates}
    candidate_by_id = {c.candidate_id: c for c in candidates}
    hypothesis_by_id = {h.hypothesis_id: h for h in hypotheses}
    presented_hypotheses = source_hypotheses if source_hypotheses is not None else hypotheses
    source_index = hypothesis_revision_index(presented_hypotheses)
    allowed_refs = _allowed_evidence_refs(evidence, hypotheses, candidates,
        **({"source_hypotheses": source_hypotheses} if source_hypotheses is not None else {}),
        **({"observation_inputs": observation_inputs} if observation_inputs else {}))
    user_payload = build_user_prompt(
        evidence, presented_hypotheses, candidates, selector_context=selector_context, source_index=source_index,
        **({"planner_assessment": planner_assessment} if planner_assessment else {}),
        **({"observation_inputs": observation_inputs} if observation_inputs else {}),
    )
    from .evidence_refs import lookup_sources
    lookup_context = shared_context if shared_context is not None else {}
    citation_input = user_payload

    def citation_sources():
        return lookup_sources(citation_input, lookup_context)

    # Bound call latency so a timeout returns to deterministic fallback.

    from .context_profiles import (SUPERVISOR_EXPLANATION, uses_supervisor_explanation,
                                   uses_explicit_explanation)
    output_profile = (getattr(evidence, "task_context", None) or {}).get("output_profile")
    compact_output = uses_supervisor_explanation(output_profile)
    system_prompt = supervisor_system_prompt(compact_output=compact_output,
                                            output_profile=output_profile or SUPERVISOR_EXPLANATION,
                                            campaign_context=getattr(evidence, "task_context", None))
    started = time.time()
    input_audit = {}
    try:
        from .campaign_profiles import goal_profile
        goal_profile()  # profile validation (inside the call's error handling)
        from .llm.lookup_dialogue import chat
        def complete_response(obj, payload):
            from .evidence_refs import prompt_reference_roots
            from .llm.response_objects import validate_in_input
            from .execution.control_actions import standby_view
            refs = allowed_refs | prompt_reference_roots(payload)
            return validate_in_input(obj, payload, refs,
                lambda candidate: _validate_schema(candidate, known_ids, allowed_evidence_refs=refs,
                    candidate_by_id=candidate_by_id, hypothesis_by_id=hypothesis_by_id,
                    standby_candidate_ids=standby_view(evidence.task_context)["candidate_ids"]),
                source_expansions=citation_sources())
        resp, user_payload = chat(evidence=evidence, user_payload=user_payload,
            system_prompt=system_prompt, cfg=cfg, create_client=create_client,
            parse_json=_extract_json, resolver=context_resolver, role="supervisor", candidates=candidates,
            shared_context=lookup_context, validate_response=complete_response,
            source_hypotheses=source_index)
        input_audit = resp.usage["input_artifact"]
    except Exception as exc:  # noqa: BLE001
        from .llm.call_outcome import call_failure_reason
        return SupervisorOutput(
            valid=False,
            abstain=False,

            fail_reason=call_failure_reason(exc, role="supervisor"),
            mode_mixture={},
            candidate_decisions=[],
            rationale="",
            raw_text="",
            usage={"input_artifact": input_audit, **(getattr(exc, "usage", {}) or {})},
        )

    resp.usage = {**(resp.usage or {}), "input_artifact": input_audit}
    raw = resp.text or ""
    from .llm.response_objects import selected_output
    obj = selected_output(raw, resp.usage, _extract_json)
    if obj is None:
        return SupervisorOutput(
            valid=False,
            abstain=False,

            fail_reason="parse_fail",
            mode_mixture={},
            candidate_decisions=[],
            rationale="",
            raw_text=raw,
            usage=resp.usage or {},
        )

    if "dependency_deferrals" in resp.usage:
        from .decision_dependencies import defer
        obj = defer(obj, resp.usage["dependency_deferrals"])
    from .evidence_refs import prompt_reference_roots
    if compact_output:
        from .output_compaction import adapt_supervisor
        obj, adaptation = adapt_supervisor(obj, candidate_by_id, profile=output_profile,
            archive_id=(evidence.task_context or {}).get("archive_id"))
        resp.usage["output_adapter_attempts"] = [adaptation]
    allowed_refs.update(prompt_reference_roots(user_payload))
    obj, audit, (ok, why) = _independent_decisions(obj, known_ids, payload=user_payload,
        allowed_refs=allowed_refs, candidate_by_id=candidate_by_id, hypothesis_by_id=hypothesis_by_id,
        source_expansions=citation_sources(), current_time_unix=evidence.task_context.get("current_time_unix"))
    resp.usage.update({k: v for k, v in audit.items() if v})

    if not ok:
        return SupervisorOutput(
            valid=False,
            abstain=False,

            fail_reason=f"schema_fail:{why}",
            mode_mixture={},
            candidate_decisions=[],
            rationale=str(obj.get("rationale", "")),
            raw_text=raw,
            usage=resp.usage or {},
        )

    from .evidence_refs import cited_strings, unverified_citations, wire_path_citations
    citations = cited_strings(obj.get("candidate_decisions"))
    unverified = unverified_citations(citations, user_payload, allowed_refs)
    unverified.extend(row for row in wire_path_citations(citations, usage=resp.usage)
                      if row["status"] == "unverified")
    if unverified:
        resp.usage = {**(resp.usage or {}), "unverified_citations": unverified}
    decs = _materialize_decisions(obj)
    abstain = bool(obj.get("abstain"))

    fail_reason = None
    if abstain:
        fail_reason = "abstain"


    return SupervisorOutput(
        valid=True,
        abstain=abstain,

        fail_reason=fail_reason,
        mode_mixture={},
        candidate_decisions=decs,
        rationale=str(obj.get("rationale", "")),
        raw_text=raw,
        usage=resp.usage or {"elapsed_s": time.time() - started},
        actions=obj.get("actions", []),
    )
