"""A bounded, audited receipt lookup inside one role-call budget.

Under the recovering (``modern_reasoning``) profile, structural
(``target_frame_campaign`` fails the call instead):

* a lookup the controller cannot serve (row/page larger than the lookup limit,
  transmitted reserve, cumulative expansion bytes, a lookup that does not fit next to
  the mandatory packed core, malformed/repeated/stale requests, resolver errors) is
  returned to the model as a typed ``context_lookup_refused`` entry and the model is
  asked again inside the same bounded round budget. A lookup requested when no round
  remains ends the call with the typed error ``context_lookup_budget_exhausted``.
  Provider-identity, resolver-binding and frozen-hash integrity failures still end
  the call (they cannot be corrected by the model).
* every provider call has its own ``cfg.timeout_s``; the whole dialogue is bounded
  by ``DIALOGUE_CALLS x cfg.timeout_s`` (and by the campaign planning deadline). In a
  Supervisor control review, lookups never run past the earliest running lease's
  expiry minus ``LEASE_MARGIN_S`` (the first call keeps its own full budget). An
  exhausted dialogue budget is the typed failure kind ``timeout``.
* a mandatory context that does not fit after every packing reduction is the
  typed failure kind ``context_ceiling`` (recorded in the call usage), never a
  generic provider error.
"""
from __future__ import annotations

import json
import time
from copy import deepcopy

from ..decision_context import LIMITS
from ..execution.deadline import remaining_call_seconds
from ..identity import ContextIntegrityError, RecordRef, SnapshotReadError, digest
from ..evidence_pages import validate_request, verify_page
from .claude_cli_client import merge_usage
from .input_audit import record_input
from .context_limits import context_limits
from .context_guard import ContextWindowError
from .context_blocks import LOOKUP_REQUEST_KEYS  # one shared definition
from ..structure_summary import REQUEST_KEY as STRUCTURE_REQUEST, RESULT_KEY as STRUCTURE_RESULTS
from .context_packing import REFUSAL_KEY, REFUSAL_MAX_BYTES, lookup_cost, pack, pack_request, request_bytes

REFUSAL_SCHEMA = "trex.context-lookup-refusal.v1"
# One initial call plus at most max_lookup_rounds re-asks (granted or refused lookups).
DIALOGUE_CALLS = LIMITS["max_lookup_rounds"] + 1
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
_LOOKUP_HINT = ("No evidence was added for this request. Decide from the presented context, or (while "
                "context_lookup_rounds_remaining > 0) request fewer refs, or page an oversized row with "
                "needs_context_pages {ref, field: exact top-level key or key-array path, offset, limit 1..16}; "
                'e.g. field: ["independent_evaluations", "protocols"].')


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


class _Refused(ValueError):
    """A model-correctable lookup failure (recovering profiles: returned to the model, then re-asked)."""

    def __init__(self, code, message, *, size=None, limit=None, detail=None):
        super().__init__(message)
        self.code, self.size, self.limit, self.detail = code, size, limit, detail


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


def _refusal(exc, *, index, lookup_key, refs, rounds_remaining):
    entry = {"schema": REFUSAL_SCHEMA, "round": index + 1, "request_kind": lookup_key,
             "refs_requested": len(refs) if isinstance(refs, list) else None,
             "reason_code": exc.code, "reason": str(exc)[:_REASON_CHARS],
             "bytes": exc.size, "limit": exc.limit, "lookup_rounds_remaining": rounds_remaining,
             "hint": _LOOKUP_HINT}
    if exc.detail:
        entry["oversized_rows"] = exc.detail
    # Bounded: one refusal can follow a maximal granted lookup (growth tests reserve this room).
    for key in ("oversized_rows", "hint"):
        if len(json.dumps(entry, sort_keys=True)) > REFUSAL_MAX_BYTES // 2:
            entry.pop(key, None)
    return entry


def _shared_facts(shared, context, body, *, remember=False):
    """Share verified lookup facts within one bound snapshot, never authority.

    The caller owns this small per-tick dictionary. Only accepted resolver or
    dependency-enrichment output enters it, and each next role transmits the
    facts again through its normal packing/input-audit path.
    """
    if shared is None:
        return body
    binding = [context.get(k) for k in ('archive_id', 'snapshot_id', 'context_sha256')]
    if shared.setdefault('binding', binding) != binding:
        raise ContextIntegrityError('Shared lookup facts belong to another context')
    from ..decision_dependencies import KEY
    keys = ('context_expansions', 'context_pages', 'context_scope_results', STRUCTURE_RESULTS, KEY)
    if remember:
        shared['facts'] = deepcopy({key: body[key] for key in keys if key in body})
        if KEY in shared['facts']:
            shared['facts'][KEY].pop('instruction', None)
        return body
    out = dict(body)
    for key, value in (shared.get('facts') or {}).items():
        if key not in out:
            out[key] = deepcopy(value)
        elif out[key] != value:
            # Explicit repair inputs may already carry newer facts. Do not
            # overwrite either set or silently change which evidence was read.
            if isinstance(value, list) and isinstance(out[key], list):
                out[key] = list({digest(item): item for item in [*value, *out[key]]}.values())
            else:
                raise ContextIntegrityError('Conflicting shared lookup facts')
    return out


def chat(*, evidence, user_payload, system_prompt, cfg, create_client, parse_json, resolver=None,
         role=None, candidates=(), repair_context=None, shared_context=None, validate_response=None,
         source_hypotheses=None):
    """Return the final response and exact expanded payload used for validation.

    The transmitted system prompt is the one
    ``pack_request`` assembles (structural: the role prompt plus the STATIC CONTEXT block); the
    returned payload is the effective input (user message plus that block, merged at their
    own paths), so the citation checks resolve exactly what the model was sent.

    Intermediate lookup responses grant no action authority. Every actual provider
    attempt uses the existing transport budget; lookups cannot extend the role's
    bounded wall-time allowance or silently fall back to a different provider.
    """
    recover = _recovering()
    begun = time.monotonic()
    usage, calls, seen, refusals = {}, [], set(), []
    body = json.loads(user_payload)
    context = evidence.task_context
    body = _shared_facts(shared_context, context, body)
    user_payload = json.dumps(body, sort_keys=True, separators=(",", ":"))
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
    # Facts already received (e.g. from the other role) must not be looked up again.
    seen.update(_received_lookups(body))
    for index in range(LIMITS["max_lookup_rounds"] + 1):
        remaining = cycle["deadline"] - time.monotonic()
        if remaining <= 0:
            if pending_decision is not None:
                # The old decision never sees the enrichment. Keep only its
                # already-supported proposals, bound to its actual earlier view.
                return _supported_prior(pending_decision, usage, calls, "role_time_budget_exhausted")
            if recover:
                usage.update(context_calls=calls, context_lookup_refusals=refusals)
            raise _role_time_exhausted("Context lookup exhausted role time budget", usage,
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
                    request = alias_dialogue.encode(request, source_expansions=body.get("context_expansions") or ())
                    from ..evidence_exposure import inventory
                    request["evidence_exposure"] = inventory(request, source_expansions=body.get("context_expansions") or ())
                    wire_bytes = request_bytes(request["system"], request["payload"])
                    if wire_bytes > context_limits(context.get("profile"))["max_request_bytes"]:
                        raise ValueError("Alias header exceeds request byte limit")
                    request["receipt"] = {**request["receipt"], "wire_profile": reference_transport.PROFILE,
                                          "wire_system_user_bytes": wire_bytes}
            except ValueError as exc:
                # The request could not be packed, so it was never sent.
                usage.update(unsent_input_artifact=original_audit, context_calls=calls)
                if recover:
                    usage["context_lookup_refusals"] = refusals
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
                if recover:
                    usage["context_lookup_refusals"] = refusals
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
                    if recover:
                        usage["context_lookup_refusals"] = refusals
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
                if recover:
                    usage["context_lookup_refusals"] = refusals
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
        if recover:
            usage["context_lookup_refusals"] = refusals
        if response.tool_calls:
            raise ContextRequestError("Campaign decision transport must be tool-free", usage)
        from .call_outcome import termination_failure
        failure = termination_failure(response.stop_reason, [(response.usage or {}).get("stop_reason")])
        if failure is None and (response.usage or {}).get("failure_kind") in {"refusal", "truncation"}:
            failure = response.usage["failure_kind"]
        if failure is not None:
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
            except reference_transport.LookupAliasError as exc:
                if not recover or (response.usage or {}).get("resolved_model_status") != "verified":
                    raise ContextRequestError(str(exc), usage) from exc
                if index == LIMITS["max_lookup_rounds"]:
                    raise ContextRequestError("context_lookup_budget_exhausted: invalid alias lookup", usage,
                                              failure_kind="context_lookup_budget_exhausted") from exc
                lookup_key = next(k for k in LOOKUP_REQUEST_KEYS if k in obj)
                rounds_remaining = LIMITS["max_lookup_rounds"] - index - 1
                refusals.append(_refusal(_Refused("invalid_alias_reference", str(exc)), index=index,
                    lookup_key=lookup_key, refs=obj.get(lookup_key), rounds_remaining=rounds_remaining))
                calls[-1].update(lookup_kind=lookup_key, lookup_refused=refusals[-1])
                body = {**body, REFUSAL_KEY: list(refusals), "context_lookup_rounds_remaining": rounds_remaining}
                user_payload = json.dumps(body, sort_keys=True, separators=(",", ":"))
                continue
            except ValueError as exc:
                raise ContextRequestError(str(exc), usage) from exc
            calls[-1]["reference_restoration"] = restored
            usage.update(reference_restored_output=obj, reference_restoration=restored)
        if not isinstance(obj, dict) or not set(LOOKUP_REQUEST_KEYS).intersection(obj):
            from .. import decision_dependencies as dependencies
            if dependencies.enabled(context) and role in {"planner", "supervisor"} and isinstance(obj, dict):
                assessment = dependencies.assess(obj, role=role, context=context,
                    payload=request["validation_payload"], candidates=candidates,
                    source_hypotheses=source_hypotheses,
                    source_expansions=body.get("context_expansions") or ())
                calls[-1]["decision_dependencies"] = assessment
                usage["decision_dependencies"] = assessment
                if any(not p["eligible"] for p in assessment["proposals"]):
                    reason = "lookup_budget_exhausted"
                    enriched = None
                    if index < LIMITS["max_lookup_rounds"]:
                        if (response.usage or {}).get("resolved_model_status") != "verified":
                            raise ContextRequestError("Dependency request provider identity is unverified", usage)
                        try:
                            enriched = dependencies.enrich(body, context, assessment,
                                max_refs=LIMITS["max_refs_per_lookup"])
                            if enriched is None:
                                reason = "no_new_required_evidence"
                            else:
                                enriched["context_lookup_rounds_remaining"] = LIMITS["max_lookup_rounds"] - index - 1
                                expanded_bytes = len(json.dumps([*enriched.get("context_expansions", []),
                                    *enriched.get("context_pages", []), *enriched.get("context_scope_results", []),
                                    enriched[dependencies.KEY]], sort_keys=True).encode())
                                if expanded_bytes > LIMITS["max_expanded_bytes"]:
                                    raise ValueError("expanded_bytes_over_limit")
                                if lookup_cost(enriched, system_prompt) > context_limits(context.get("profile"))["lookup_reserve_bytes"]:
                                    raise ValueError("lookup_reserve_exceeded")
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
                        _shared_facts(shared_context, context, body, remember=True)
                        user_payload = json.dumps(body, sort_keys=True, separators=(",", ":"))
                        continue
                    usage["dependency_deferrals"] = {**assessment, "reason": reason}
            response.usage = usage
            return response, request.get("wire_validation_payload", request["validation_payload"])
        lookup_key = next(k for k in LOOKUP_REQUEST_KEYS if k in obj)
        refs = obj.get(lookup_key)
        try:
            candidate, keys, cost, details = _lookup(
                obj, lookup_key, refs, index=index, context=context, body=body, seen=seen,
                response=response, resolver=resolver, system_prompt=system_prompt, recover=recover)
        except _Refused as exc:
            if not recover:
                raise ContextRequestError(str(exc), usage) from exc
            if index == LIMITS["max_lookup_rounds"]:
                raise ContextRequestError(
                    f"context_lookup_budget_exhausted: lookup requested with no lookup round remaining "
                    f"({exc.code}: {str(exc)[:200]})", usage, failure_kind="context_lookup_budget_exhausted") from exc
            rounds_remaining = LIMITS["max_lookup_rounds"] - index - 1
            refusals.append(_refusal(exc, index=index, lookup_key=lookup_key, refs=refs,
                                     rounds_remaining=rounds_remaining))
            calls[-1]["lookup_kind"] = lookup_key
            calls[-1]["lookup_refused"] = refusals[-1]
            body = {**body, REFUSAL_KEY: list(refusals), "context_lookup_rounds_remaining": rounds_remaining}
            user_payload = json.dumps(body, sort_keys=True, separators=(",", ":"))
            continue
        except (ValueError, TypeError, KeyError) as exc:
            raise ContextRequestError(str(exc), usage) from exc
        body = candidate
        _shared_facts(shared_context, context, body, remember=True)
        seen.update(keys)
        calls[-1]["expanded_refs"] = refs
        calls[-1]["lookup_kind"] = lookup_key
        calls[-1]["expanded_sha256"] = digest(details)
        calls[-1]["lookup_transmitted_bytes"] = cost
        user_payload = json.dumps(body, sort_keys=True, separators=(",", ":"))
    raise AssertionError("Unreachable bounded dialogue")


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


def _lookup_identity(lookup_key, ref, field="ref"):
    """What makes two lookup requests the same request (raises ValueError on a malformed ref)."""
    from .. import context_discovery
    if lookup_key == "needs_context_scopes":
        return digest(context_discovery.validate(ref))
    if lookup_key == "needs_context_pages":
        return digest(validate_request(ref))
    if lookup_key == STRUCTURE_REQUEST:
        return digest({"structure_summary_of": RecordRef.from_json(ref, field).to_dict()})
    return digest(RecordRef.from_json(ref, field).to_dict())


def _received_lookups(body):
    """Lookups whose complete results this input already carries: identity -> input path.

    A full row counts only when the row itself is present and matches its hash, so
    partial facts (e.g. dependency enrichment) still allow the full-row lookup; a
    different page, scope or summary is a different request."""
    from .. import context_discovery
    received = []
    for index, item in enumerate(body.get("context_expansions", [])):
        ref, row = item.get("ref"), item.get("row")
        if isinstance(ref, dict) and isinstance(row, dict) and digest(row) == ref.get("row_sha256"):
            received.append(("needs_context_refs", ref, f"context_expansions[{index}]"))
    for key, lookup_key, field in (("context_pages", "needs_context_pages", "request"),
                                   (context_discovery.KEY, "needs_context_scopes", "request"),
                                   (STRUCTURE_RESULTS, STRUCTURE_REQUEST, "ref")):
        received += [(lookup_key, item.get(field), f"{key}[{index}]") for index, item in enumerate(body.get(key, []))]
    identities = {}
    for lookup_key, ref, path in received:
        try:
            identities.setdefault(_lookup_identity(lookup_key, ref), path)
        except (ValueError, TypeError, KeyError, AttributeError):
            continue  # not a complete received lookup; it can still be requested
    return identities


def _lookup(obj, lookup_key, refs, *, index, context, body, seen, response, resolver, system_prompt, recover):
    """Validate and resolve one lookup request; model-correctable failures raise ``_Refused``.

    Integrity failures (provider identity, resolver binding, frozen hashes) raise plain
    ValueError and end the call on every profile.
    """
    paged = lookup_key == "needs_context_pages"
    scoped = lookup_key == "needs_context_scopes"
    structural = lookup_key == STRUCTURE_REQUEST
    from .. import context_discovery, decision_dependencies
    if set(obj) != {lookup_key, "snapshot_id", "rationale"}:
        raise _Refused("malformed_request", "A context request cannot contain decisions or other fields")
    if obj["snapshot_id"] != context["snapshot_id"]:
        raise _Refused("stale_snapshot", "Context request belongs to another snapshot")
    if not isinstance(refs, list) or not 1 <= len(refs) <= LIMITS["max_refs_per_lookup"]:
        raise _Refused("ref_count", "Context request exceeds ref count limit",
                       size=len(refs) if isinstance(refs, list) else None, limit=LIMITS["max_refs_per_lookup"])
    if scoped and (len(refs) != 1 or not context_discovery.enabled(
            context, refs[0].get("collection") if isinstance(refs[0], dict) else None)):
        raise _Refused("unsupported_scope_request", "One scope selector is required; parent discovery needs shared_evidence or goal_context")
    if not isinstance(obj["rationale"], str) or not obj["rationale"].strip():
        raise _Refused("missing_rationale", "Context request needs a reason")
    if structural and context.get("reference_profile") not in (None, "full_refs"):
        raise _Refused("unsupported_lookup", "Structure summaries need exact typed refs (full_refs transport)")
    try:
        keys = [_lookup_identity(lookup_key, ref, f"refs[{i}]") for i, ref in enumerate(refs)]
        if structural and any(ref.get("kind") != "result" for ref in refs):
            raise ValueError("A structure summary needs an exact result ref (a canonical L row)")
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise _Refused("invalid_ref", str(exc)) from exc
    repeated = [index for index, key in enumerate(keys) if key in seen or keys.index(key) != index]
    if repeated:
        present = _received_lookups(body)
        where = ", ".join(f"refs[{i}] " + (f"is already in this input at {present[keys[i]]}" if keys[i] in present
                                           else "repeats an earlier request") for i in repeated)
        raise _Refused("repeated_request", f"No new evidence: {where}. Use that content or request only new refs.")
    if index == LIMITS["max_lookup_rounds"]:
        raise _Refused("round_limit", "Context lookup round limit reached")
    if (response.usage or {}).get("resolved_model_status") != "verified":
        raise ValueError("Context request provider identity is unverified")
    if resolver is None:
        raise ValueError("No controller-bound context resolver")
    try:
        details = resolver([{"structure_summary_of": ref} for ref in refs] if structural else refs)
    except (ContextIntegrityError, SnapshotReadError):
        # Binding failed, or the bound snapshot could not be read from storage: ends the call
        # (never a refusal); a storage error is retried as an ordinary planning-tick error.
        raise
    except (ValueError, TypeError, KeyError, OSError) as exc:
        if not recover:
            raise
        size, limit = getattr(exc, "size", None), getattr(exc, "limit", None)
        code = "row_over_lookup_limit" if size is not None else "resolver_error"
        raise _Refused(code, f"{type(exc).__name__}: {exc}", size=size, limit=limit,
                       detail=getattr(exc, "detail", None)) from exc
    if not isinstance(details, list) or len(details) != len(refs):
        raise ValueError("Context resolver returned mismatched refs")
    if scoped:
        for entry, ref in zip(details, refs):
            context_discovery.verify(entry, context, ref)
    elif structural:
        if [entry.get("ref") for entry in details] != refs or any(
                not isinstance(entry.get("structure_summary"), dict) for entry in details):
            raise ValueError("Structure summaries do not match their requested refs")
    elif paged:
        for entry, ref in zip(details, refs):
            verify_page(entry, context["snapshot_id"], ref)
    else:
        if [entry.get("ref") for entry in details] != refs:
            raise ValueError("Context resolver returned mismatched refs")
        if any(digest(entry["row"]) != entry["ref"]["row_sha256"] for entry in details):
            raise ValueError("Expanded context row does not match its frozen hash")
    # Verified against the frozen rows above; the drawn AF2 model stays with the controller.
    from ..af2_models import redact_drawn_model
    details = [redact_drawn_model(entry) for entry in details]
    destination = (context_discovery.KEY if scoped else "context_pages" if paged
                   else STRUCTURE_RESULTS if structural else "context_expansions")
    expanded = [*body.get(destination, []), *details]
    others = [entry for key in ("context_pages", "context_expansions", context_discovery.KEY, STRUCTURE_RESULTS)
              if key != destination for entry in body.get(key, [])]
    total = len(json.dumps([*expanded, *others], sort_keys=True).encode())
    if decision_dependencies.KEY in body:
        total += len(json.dumps(body[decision_dependencies.KEY], sort_keys=True).encode())
    if total > LIMITS["max_expanded_bytes"]:
        raise _Refused("expanded_bytes_over_limit", "Requested details exceed bounded context bytes",
                       size=total, limit=LIMITS["max_expanded_bytes"])
    candidate = {**body, destination: expanded,
                 "context_lookup_rounds_remaining": LIMITS["max_lookup_rounds"] - index - 1}
    # The reserve is counted in transmitted (JSON-escaped) bytes, so a
    # bounded lookup always fits next to the packed presentation core.
    cost = lookup_cost(candidate, system_prompt)
    reserve = context_limits(context.get("profile"))["lookup_reserve_bytes"]  # per profile
    if cost > reserve:
        raise _Refused("lookup_reserve_exceeded",
                       f"Requested details exceed the {reserve}-byte transmitted lookup "
                       f"reserve ({cost} bytes); request fewer refs or a smaller page",
                       size=cost, limit=reserve)
    if recover:
        # Never accept a lookup that cannot be sent next to the mandatory packed core.
        try:
            pack(candidate, system_prompt)
        except ValueError as exc:
            raise _Refused("context_ceiling", f"Lookup does not fit next to the packed core: {exc}",
                           size=cost, limit=reserve) from exc
    return candidate, keys, cost, details
