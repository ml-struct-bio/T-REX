"""One bounded role call and, at most once, its dependency re-decision.

A decision that cites a frozen snapshot row whose required components (``decision_dependencies``)
were not in the view it was given is never accepted. The controller adds those components
(at most ``decision_dependencies.MAX_REFS`` rows, ``MAX_BYTES`` bytes) and
asks the same role once more; the new response is the decision. If the re-ask cannot run or
fails (role time, provider admission, timeout, a transport/provider error including a CLI
turn-contract breach, a refusal or truncation, or a re-decision input that no longer fits),
the earlier response keeps only its supported proposals (``decision_dependencies.defer``).
Identity mismatch, authentication, a controller stop, a context-integrity breach, the
planning deadline and any non-provider error still fail the call.

* every provider call has its own ``cfg.timeout_s``; under the recovering
  (``modern_reasoning``) profile the role call is bounded by ``DIALOGUE_CALLS x cfg.timeout_s``
  (and by the campaign planning deadline). In a Supervisor control review, the re-ask never
  runs past the earliest running lease's expiry minus ``LEASE_MARGIN_S`` (the first call keeps
  its own full budget). An exhausted budget is the typed failure kind ``timeout``.
* a mandatory context that does not fit after every packing reduction is the
  typed failure kind ``context_ceiling`` (recorded in the call usage), never a
  generic provider error.
"""
from __future__ import annotations

import json
import time

from ..execution.deadline import remaining_call_seconds
from .claude_cli_client import merge_usage
from .input_audit import record_input
from .context_limits import context_limits
from .context_guard import ContextWindowError
from .context_packing import pack, pack_request, request_bytes

#: At most one dependency re-decision per role call.
REDECISIONS = 1
DIALOGUE_CALLS = REDECISIONS + 1
LEASE_MARGIN_S = 60.0
_REASON_CHARS = 300
#: A re-pack aims this fraction below the byte size the serving tokenizer's
#: count implies, so tokenization differences between the two packings stay inside the window.
REPACK_MARGIN = 0.95


def _repack_target(overflow, sent_bytes):
    """The one re-pack after a serving-tokenizer overflow: bytes scaled by the reported room."""
    budget = overflow.usage["context_budget"]
    room = budget["max_model_len"] - budget["reserved_output_tokens"] - budget["safety_margin_tokens"]
    target = max(1, int(sent_bytes * room / max(1, budget["input_tokens"]) * REPACK_MARGIN))
    return target, {"reason": "serving_tokenizer_context_window", "context_budget": dict(budget),
                    "sent_request_bytes": sent_bytes, "repack_max_request_bytes": target,
                    "margin": REPACK_MARGIN}


class _AliasHeaderOverflow(ValueError):
    """The alias-encoded request exceeds the request byte limit (it is never sent)."""


class ContextRequestError(ValueError):
    def __init__(self, message, usage, *, failure_kind=None):
        super().__init__(message)
        usage = dict(usage or {})
        if failure_kind:
            usage["failure_kind"] = failure_kind
        self.usage = usage
        self.failure_kind = failure_kind


def _role_time_exhausted(message, usage, *, failure_kind, recover):
    """The role's shared dialogue clock ended: its own time limit, not a provider failure.

    Recovering (``modern_reasoning``) profiles label it, as they label ``failure_kind``; a
    provider's own timeout scope is kept as ``provider_timeout_scope``. ``target_frame_campaign``
    leaves the usage unchanged."""
    from .call_outcome import ROLE_CYCLE
    if recover:
        provider_scope = usage.get("timeout_scope")
        usage = {**usage, "timeout_scope": ROLE_CYCLE,
                 **({"provider_timeout_scope": provider_scope} if provider_scope not in (None, ROLE_CYCLE) else {})}
    return ContextRequestError(message, usage, failure_kind=failure_kind)


def _recoverable_timeout(exc):
    from ..execution.deadline import PlanningDeadlineReached
    detail = getattr(exc, "usage", {}) or {}
    if (isinstance(exc, PlanningDeadlineReached)
            or detail.get("timeout_scope") == "planning_deadline_reached"
            or detail.get("resolved_model_status") == "mismatch"
            or detail.get("failure_kind") not in {None, "timeout"}):
        return False
    return (isinstance(exc, TimeoutError) or type(exc).__name__ == "APITimeoutError"
            or detail.get("failure_kind") == "timeout")


def _planning_deadline(exc):
    from ..execution.deadline import PlanningDeadlineReached
    return (isinstance(exc, PlanningDeadlineReached)
            or (getattr(exc, "usage", None) or {}).get("timeout_scope") == "planning_deadline_reached")


#: Transient transport failures of an OpenAI-compatible client (its own retry set).
_TRANSIENT_SDK_ERRORS = {"APITimeoutError", "APIConnectionError", "RateLimitError", "InternalServerError"}


def _transient_provider_failure(exc):
    """The failure kind of a transport/provider failure of a sent re-decision, else None.

    A CLI turn-contract breach counts as a provider error. Identity mismatch, authentication,
    a controller stop, a context-integrity breach, the planning deadline and any error that is
    not a provider failure return None: they still fail the whole call."""
    from ..identity import ContextIntegrityError
    from .claude_cli_client import ClaudeCLIError
    try:
        from .openai_client import OpenAIResponseError
        provider_errors = (ClaudeCLIError, OpenAIResponseError)
    except ImportError:  # no OpenAI-compatible transport installed
        provider_errors = (ClaudeCLIError,)
    detail = getattr(exc, "usage", None) or {}
    if (_planning_deadline(exc) or isinstance(exc, ContextIntegrityError)
            or detail.get("resolved_model_status") == "mismatch"):
        return None
    if isinstance(exc, ContextWindowError):
        return "context_ceiling"  # the one re-pack still exceeds the serving window
    if type(exc).__name__ in _TRANSIENT_SDK_ERRORS:
        return "provider_error"
    if isinstance(exc, provider_errors):
        kind = detail.get("failure_kind")
        if kind in {None, "provider_error", "cli_turn_contract"}:
            return "provider_error"  # call_outcome counts a CLI turn-contract breach as one
        if kind in {"refusal", "truncation"}:
            return kind
    return None


def _supported_prior(pending, usage, calls, reason):
    """Return the old response/view; downstream validators remove its blocked choices."""
    previous, payload, assessment, audit_fields = pending
    usage.update(audit_fields, context_calls=calls,
                 dependency_deferrals={**assessment, "reason": reason})
    previous.usage = usage
    return previous, payload


def _admission_denial(exc):
    """Unwrap typed controller denial through provider adapters; never match text."""
    from ..execution.provider_budget import ProviderAdmissionDenied
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, ProviderAdmissionDenied):
            return exc
        exc = exc.__cause__
    return None


def _recovering() -> bool:
    from ..campaign_profiles import goal_profile
    from ..campaign_profiles import modern_reasoning
    return modern_reasoning()


def _lease_bound(context):
    """Earliest expiry of a running (claimed, not stopping) lease, for a control review only."""
    if context.get("review_scope") != "existing_work_control_only":
        return None
    expiries = [lease.get("lease_expires_at") for lease in (context.get("leases") or {}).values()
                if isinstance(lease, dict) and lease.get("dispatch_state") == "claimed"
                and not lease.get("stop_requested")]
    numeric = [float(v) for v in expiries if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return min(numeric) - LEASE_MARGIN_S if numeric else None


def chat(*, evidence, user_payload, system_prompt, cfg, create_client, parse_json,
         role=None, candidates=(), repair_context=None, shared_context=None, validate_response=None,
         source_hypotheses=None):
    """Return the final response and exact expanded payload used for validation.

    The transmitted system prompt is the one
    ``pack_request`` assembles (structural: the role prompt plus the STATIC CONTEXT block); the
    returned payload is the effective input (user message plus that block, merged at their
    own paths), so the citation checks resolve exactly what the model was sent.

    A response that a re-decision replaces grants no action authority. Every actual provider
    attempt uses the existing transport budget; a re-decision cannot extend the role's
    bounded wall-time allowance or silently fall back to a different provider.
    """
    recover = _recovering()
    begun = time.monotonic()
    usage, calls = {}, []
    body = json.loads(user_payload)
    context = evidence.task_context
    pending_decision = None
    from .. import reference_transport
    alias_dialogue = reference_transport.AliasDialogue(context, role) if reference_transport.enabled(context) else None
    if recover:
        # Own per-call timeout; the dialogue as a whole is bounded explicitly.
        dialogue_s = DIALOGUE_CALLS * cfg.timeout_s
        lease = _lease_bound(context)
        if lease is not None:
            dialogue_s = max(cfg.timeout_s, min(dialogue_s, lease - time.time()))
        usage["dialogue_budget"] = {"per_call_s": cfg.timeout_s, "max_calls": DIALOGUE_CALLS,
                                    "dialogue_s": dialogue_s, "lease_bound": lease is not None}
    else:
        dialogue_s = cfg.timeout_s
    cycles = (shared_context if shared_context is not None else {}).setdefault("role_cycles", {})
    cycle = cycles.setdefault(role, {"deadline": begun + dialogue_s})
    usage["role_cycle_deadline_monotonic"] = cycle["deadline"]
    for index in range(REDECISIONS + 1):
        remaining = cycle["deadline"] - time.monotonic()
        if remaining <= 0:
            if pending_decision is not None:
                # The old decision never sees the enrichment. Keep only its
                # already-supported proposals, bound to its actual earlier view.
                return _supported_prior(pending_decision, usage, calls, "role_time_budget_exhausted")
            if recover:
                usage.update(context_calls=calls)
            raise _role_time_exhausted("Role call exhausted its time budget", usage,
                                       failure_kind="timeout" if recover else None, recover=recover)
        call_timeout = min(cfg.timeout_s, remaining) if recover else remaining
        repack_bytes = None  # set once after a serving-tokenizer overflow
        unpacked_payload = user_payload
        for _packing_attempt in range(2):
            original_audit = record_input(system_prompt, [{"role": "user", "content": unpacked_payload}])
            try:
                if repair_context is not None and role == "planner" and alias_dialogue is None:
                    from .planner_repair import pack_with_repair
                    request = pack_with_repair(body, system_prompt, repair_context, max_bytes=repack_bytes, role=role)
                else:
                    request = pack_request(body, system_prompt, role=role, max_bytes=repack_bytes)
                if alias_dialogue is not None:
                    request = alias_dialogue.encode(request)
                    from ..evidence_exposure import inventory
                    request["evidence_exposure"] = inventory(request)
                    wire_bytes = request_bytes(request["system"], request["payload"])
                    if wire_bytes > context_limits(context.get("profile"))["max_request_bytes"]:
                        raise _AliasHeaderOverflow("Alias header exceeds request byte limit")
                    request["receipt"] = {**request["receipt"], "wire_profile": reference_transport.PROFILE,
                                          "wire_system_user_bytes": wire_bytes}
            except ValueError as exc:
                # The request could not be packed, so it was never sent.
                if pending_decision is not None:
                    # A re-decision input that no longer fits (a serving-window re-pack, or the
                    # alias header) keeps the earlier response's supported proposals.
                    return _supported_prior(pending_decision, usage, calls,
                        "redecision_alias_header_overflow" if isinstance(exc, _AliasHeaderOverflow)
                        else "redecision_context_ceiling")
                usage.update(unsent_input_artifact=original_audit, context_calls=calls)
                raise ContextRequestError(("context_ceiling: " if recover else "") + str(exc), usage,
                                          failure_kind="context_ceiling" if recover else None) from exc
            user_payload, packing, sent_system = request["payload"], request["receipt"], request["system"]
            messages = [{"role": "user", "content": user_payload}]
            audit = record_input(sent_system, messages)
            exposure = request.get("evidence_exposure")
            role_remaining = cycle["deadline"] - time.monotonic()
            if role_remaining <= 0:
                # Packing used the rest of the role's time; no provider attempt was made.
                # The call's wire fields keep describing the last input actually sent.
                if pending_decision is not None:
                    return _supported_prior(pending_decision, usage, calls, "role_time_budget_exhausted")
                usage.update(unsent_input_artifact=audit, context_calls=calls)
                raise _role_time_exhausted("Role time budget exhausted during packing", usage,
                                           failure_kind="timeout", recover=recover)
            call_timeout = min(call_timeout, role_remaining)
            called = False
            try:
                client = create_client(cfg.model, base_url=cfg.base_url,
                    enable_thinking=cfg.enable_thinking, effort=cfg.effort,
                    capture_thinking=cfg.capture_thinking, timeout=remaining_call_seconds(call_timeout),
                    max_retries=cfg.max_retries if index == 0 else 0)
                usage.update(unpacked_input_artifact=original_audit, context_packing=packing)
                if exposure is not None:
                    usage["evidence_exposure"] = exposure
                if alias_dialogue is not None:
                    usage["reference_transport"] = request["reference_transport"]
                called = True
                from .. import decision_phase
                in_decision = decision_phase.current() is not None
                if in_decision:
                    decision_phase.set_phase(decision_phase.AWAITING_RESPONSE)
                try:
                    response = client.chat(messages, system=sent_system,
                        max_tokens=cfg.max_tokens, temperature=cfg.temperature)
                finally:
                    if in_decision:
                        decision_phase.set_phase(decision_phase.BUILDING_REQUEST)
            except Exception as exc:
                if not called:
                    # A campaign deadline or client-construction failure precedes
                    # chat: retain the last actual wire, with no invented attempt.
                    usage.update(unsent_input_artifact=audit, context_calls=calls)
                    raise ContextRequestError(f"Provider call failed: {type(exc).__name__}: {exc}", usage) from exc
                if isinstance(exc, ContextWindowError) and repack_bytes is None:
                    # The serving tokenizer counted more input than the model window holds
                    # (no generation ran). Re-pack once to the ratio it reported, then call again.
                    repack_bytes, repack = _repack_target(exc, request_bytes(sent_system, user_payload))
                    usage.setdefault("context_repacks", []).append(repack)
                    continue
                denial = _admission_denial(exc)
                attempts = (getattr(exc, "usage", None) or {}).get("attempt_count")

                def keep_attempt(failure_kind):
                    # The re-decision's attempted input and usage stay on the record; the old
                    # decision is still what is returned.
                    nonlocal usage
                    failed_usage = dict(getattr(exc, "usage", {}) or {})
                    failed_usage.setdefault("cost_usd", None)  # an attempt may have consumed tokens
                    usage = merge_usage(usage, failed_usage)
                    calls.append({"input_artifact": audit, "raw_response": None,
                        "usage": failed_usage, "snapshot_id": context["snapshot_id"],
                        "unpacked_input_artifact": original_audit, "context_packing": packing,
                        "failure_kind": failure_kind, "error": f"{type(exc).__name__}: {exc}"[:_REASON_CHARS],
                        **({"reference_transport": request["reference_transport"]} if alias_dialogue else {}),
                        **({"evidence_exposure": exposure} if exposure is not None else {})})
                if pending_decision is not None and denial is not None:
                    # Do not promote the blocked proposal or bind the re-decision to the enriched view.
                    # Only a retry refused after a reported attempt adds that attempt to the record;
                    # without a reported attempt nothing is invented.
                    if attempts:
                        keep_attempt((getattr(exc, "usage", None) or {}).get("failure_kind"))
                    usage["dependency_redecision_admission"] = {
                        "status": "not_admitted", "reason": denial.reason}
                    return _supported_prior(pending_decision, usage, calls,
                                            "redecision_provider_budget_exhausted")
                if pending_decision is not None and _recoverable_timeout(exc):
                    keep_attempt("timeout")
                    return _supported_prior(pending_decision, usage, calls, "redecision_timeout")
                transient = _transient_provider_failure(exc) if pending_decision is not None else None
                if transient is not None:
                    # A transport/provider failure of the re-decision (it runs with max_retries=0)
                    # keeps the earlier response's supported proposals; every other error still
                    # fails the call.
                    # The attempt record keeps the observed failure kind (e.g. cli_turn_contract).
                    keep_attempt((getattr(exc, "usage", None) or {}).get("failure_kind") or transient)
                    return _supported_prior(pending_decision, usage, calls, f"redecision_{transient}")
                usage = merge_usage(usage, getattr(exc, "usage", {}))
                if denial is not None and attempts == 0:
                    # Refused by provider admission with no attempt of this request (the client
                    # reports zero): nothing was sent, so the call keeps its last actual wire.
                    # A retry refused after an attempt, or a refusal without an attempt count,
                    # keeps this request as the attempted input.
                    _keep_last_wire(usage, calls)
                    usage.update(unsent_input_artifact=audit, context_calls=calls)
                else:
                    usage.update(input_artifact=audit, context_calls=calls)
                # Observed, not inferred: the call was cut off because the role's time ran out.
                if recover and _recoverable_timeout(exc) and time.monotonic() >= cycle["deadline"]:
                    raise _role_time_exhausted(f"Provider call reached the role time budget: "
                                               f"{type(exc).__name__}: {exc}", usage,
                                               failure_kind="timeout", recover=True) from exc
                raise ContextRequestError(f"Provider call failed: {type(exc).__name__}: {exc}", usage) from exc
            break
        else:
            raise AssertionError("unreachable: the second packing attempt breaks or raises")
        usage = merge_usage(usage, response.usage)
        calls.append({"input_artifact": audit, "raw_response": response.text,
                      "usage": response.usage, "snapshot_id": context["snapshot_id"],
                      "unpacked_input_artifact": original_audit, "context_packing": packing})
        if alias_dialogue is not None:
            calls[-1]["reference_transport"] = request["reference_transport"]
        if exposure is not None:
            calls[-1]["evidence_exposure"] = exposure
            usage["evidence_exposure"] = exposure
        usage.update(input_artifact=audit, context_calls=calls)
        if response.tool_calls:
            raise ContextRequestError("Campaign decision transport must be tool-free", usage)
        from .call_outcome import termination_failure
        failure = termination_failure(response.stop_reason, [(response.usage or {}).get("stop_reason")])
        if failure is None and (response.usage or {}).get("failure_kind") in {"refusal", "truncation"}:
            failure = response.usage["failure_kind"]
        if failure is not None:
            if pending_decision is not None:
                # A refused or truncated re-decision grants nothing; the earlier response keeps
                # only its supported proposals.
                calls[-1]["failure_kind"] = failure
                return _supported_prior(pending_decision, usage, calls, f"redecision_{failure}")
            usage["failure_kind"] = failure
            raise ContextRequestError(f"Provider {failure} cannot authorize a decision", usage)
        if (response.usage or {}).get("resolved_model_status") in {"unknown", "mismatch"}:
            raise ContextRequestError("Provider identity is unverified; cannot authorize a decision", usage)
        if validate_response is not None:
            from .response_objects import select
            def restore_candidate(candidate):
                restored_candidate, receipt = reference_transport.restore(
                    candidate, request["reference_transport"], role=role)
                if receipt.get("rejections"):
                    raise ValueError("incomplete_reference_bindings")
                return restored_candidate
            validation_payload = request.get("wire_validation_payload", request["validation_payload"])
            obj, selection = select(response.text or "", role=role,
                validate=lambda candidate: validate_response(candidate, validation_payload),
                restore=restore_candidate if alias_dialogue is not None else None)
            usage["output_object_selection"] = calls[-1]["output_object_selection"] = selection
        else:
            obj = parse_json(response.text or "")
        usage.pop("reference_restored_output", None)
        usage.pop("reference_restoration", None)
        if alias_dialogue is not None and obj is not None:
            try:
                obj, restored = reference_transport.restore(obj, request["reference_transport"], role=role)
            except ValueError as exc:
                raise ContextRequestError(str(exc), usage) from exc
            calls[-1]["reference_restoration"] = restored
            usage.update(reference_restored_output=obj, reference_restoration=restored)
        from .. import decision_dependencies as dependencies
        if dependencies.enabled(context) and role in {"planner", "supervisor"} and isinstance(obj, dict):
            assessment = dependencies.assess(obj, role=role, context=context,
                payload=request["validation_payload"], candidates=candidates,
                source_hypotheses=source_hypotheses)
            calls[-1]["decision_dependencies"] = assessment
            usage["decision_dependencies"] = assessment
            if any(not p["eligible"] for p in assessment["proposals"]):
                reason = "redecision_limit_reached"
                enriched = None
                if index < REDECISIONS:
                    if (response.usage or {}).get("resolved_model_status") != "verified":
                        raise ContextRequestError("Dependency request provider identity is unverified", usage)
                    try:
                        enriched = dependencies.enrich(body, context, assessment,
                            max_refs=dependencies.MAX_REFS)
                        if enriched is None:
                            reason = "no_new_required_evidence"
                        else:
                            # The added components are bounded; the rest of the view is re-packed
                            # around them within the whole-request ceiling.
                            expanded_bytes = len(json.dumps(enriched[dependencies.KEY], sort_keys=True).encode())
                            if expanded_bytes > dependencies.MAX_BYTES:
                                raise ValueError("expanded_bytes_over_limit")
                            pack(enriched, system_prompt)
                    except ValueError as exc:
                        if "source context hash mismatch" in str(exc):
                            raise ContextRequestError(str(exc), usage) from exc
                        reason, enriched = f"dependency_context_unavailable:{exc}", None
                if enriched is not None:
                    # This old response stays ineligible. Only the next response
                    # to the enriched final packed view can supply new authority.
                    calls[-1]["dependency_redecision_required"] = True
                    pending_decision = (response, request.get("wire_validation_payload", request["validation_payload"]), assessment,
                        {**{k: usage[k] for k in ("input_artifact", "unpacked_input_artifact", "context_packing",
                              "evidence_exposure", "decision_dependencies", "reference_transport",
                              "reference_restoration", "reference_restored_output", "output_object_selection", "resolved_model_status",
                              "resolved_model", "execution") if k in usage},
                         "decision_response_call_index": len(calls) - 1})
                    body = enriched
                    user_payload = json.dumps(body, sort_keys=True, separators=(",", ":"))
                    continue
                usage["dependency_deferrals"] = {**assessment, "reason": reason}
        response.usage = usage
        return response, request.get("wire_validation_payload", request["validation_payload"])
    raise AssertionError("Unreachable bounded role call")


#: Call-level fields describing the last input actually transmitted (one per context_calls entry).
_WIRE_FIELDS = ("input_artifact", "unpacked_input_artifact", "context_packing", "evidence_exposure",
                "reference_transport")


def _keep_last_wire(usage, calls):
    """Point the call-level wire fields at the last request actually sent (none: absent)."""
    last = calls[-1] if calls else {}
    for key in _WIRE_FIELDS:
        if key in last:
            usage[key] = last[key]
        else:
            usage.pop(key, None)
