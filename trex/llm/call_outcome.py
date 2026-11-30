"""Provider-neutral classification of one LLM role call.

Refusal, abstention, timeout, truncation and invalid JSON are distinct
outcomes. They are neither merged into one parse failure nor converted into
biological evidence. Missing token counts remain unknown (None), never zero.
"""
from __future__ import annotations

import math
from typing import Any


_TIMEOUT_MARKERS = ("timeout", "timed out", "timeoutexpired", "deadline")
_TRUNCATION_STOPS = {"max_tokens", "length", "model_context_window_exceeded"}
_REFUSAL_STOPS = {"refusal", "content_filter"}
#: ``timeout_scope`` of a role call that used up its own shared dialogue time.
ROLE_CYCLE = "role_cycle"
#: Failures of the role's response or request, not of the provider connection.
RESPONSE_FAILURES = frozenset({"refusal", "truncation", "empty_response", "cli_turn_contract",
                               "context_lookup_budget_exhausted", "context_ceiling"})


def call_failure_reason(exc: BaseException, *, role: str | None = None) -> str:
    """``fail_reason`` of a role call that returned no response.

    The role's own time limit is a timeout. A Supervisor whose response or request could
    not be accepted is ``schema_fail``: a valid Planner result then waits for a state change
    or the replan interval instead of a Planner rerun. The Planner keeps its
    label, so its own failures keep the Planner retry delay. Anything else stays a
    provider/call error; ``call_outcome`` keeps the precise class either way.
    """
    usage = getattr(exc, "usage", None) or {}
    if usage.get("timeout_scope") == ROLE_CYCLE:
        prefix = "timeout"
    elif role == "supervisor" and usage.get("failure_kind") in RESPONSE_FAILURES:
        prefix = "schema_fail"
    else:
        prefix = "call_error"
    return f"{prefix}:{type(exc).__name__}:{exc}"


def termination_failure(stop_reason, observed_stops=()) -> str | None:
    """Normalize observed provider termination before interpreting response JSON."""
    stops = {str(value or '').lower() for value in (stop_reason, *observed_stops)}
    if stops & _REFUSAL_STOPS:
        return 'refusal'
    if stops & _TRUNCATION_STOPS:
        return 'truncation'
    return None


def token_count(usage: dict | None, *keys: str) -> int | None:
    """Return the first reported non-negative integer count; unknown stays None."""
    for key in keys:
        value = (usage or {}).get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        if not math.isfinite(float(value)) or value < 0:
            return None
        return int(value)
    return None


def classify_call(
    *,
    valid: bool,
    abstain: bool,
    fail_reason: str | None,
    usage: dict | None,
    raw_text: str = "",
) -> str:
    usage = usage or {}
    if usage.get("invoked") is False and usage.get("skip_reason") == "no_decision_required":
        return "not_invoked"
    kind = str(usage.get("failure_kind") or "")
    stop = str(usage.get("stop_reason") or "").lower()
    reason = str(fail_reason or "")
    lowered = reason.lower()
    if kind == "refusal" or stop in _REFUSAL_STOPS:
        return "refusal"
    if kind == "timeout":
        return "timeout"
    if kind == "truncation" or stop in _TRUNCATION_STOPS:
        return "truncation"
    if kind == "authentication":
        return "authentication_error"
    if usage.get("resolved_model_status") in {"unknown", "mismatch"} and not valid:
        return "identity_unverified"
    if kind == "empty_response":
        return "empty_response"
    if kind == "context_ceiling":
        return "context_ceiling"
    if kind == "context_lookup_budget_exhausted":
        return "schema_invalid"  # the model asked for a lookup after its last lookup round
    if kind == "cli_turn_contract":
        return "provider_error"  # a CLI continuation fragment, whatever its fail_reason label
    if reason.startswith("call_error") or (not valid and not raw_text and not reason):
        if any(marker in lowered for marker in _TIMEOUT_MARKERS):
            return "timeout"
        if "truncat" in lowered:
            return "truncation"
        if "resolved model unknown" in lowered or "model substitution" in lowered:
            return "identity_unverified"
        if "authentication" in lowered:
            return "authentication_error"
        return "provider_error"
    if abstain or reason == "abstain":
        return "abstain"
    if reason == "parse_fail":
        return "invalid_json" if raw_text.strip() else "empty_response"
    if reason.startswith(("schema_fail", "materialize_fail", "malformed_schema", "context_request")):
        return "schema_invalid"
    if valid:
        return "ok"
    return "provider_error"


def annotate_call(usage: dict | None, *, role: str, valid: bool, abstain: bool,
                  fail_reason: str | None, raw_text: str = "") -> dict[str, Any]:
    """Return provider usage with the call outcome and run LLM profile recorded."""
    from .profiles import call_identity
    out = dict(usage or {})
    out["call_outcome"] = classify_call(valid=valid, abstain=abstain, fail_reason=fail_reason,
                                        usage=out, raw_text=raw_text)
    for key, value in call_identity(out, role=role).items():
        out.setdefault(key, value)
    return out
