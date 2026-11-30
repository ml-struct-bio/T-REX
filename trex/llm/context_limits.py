"""Per-profile LLM context limits: the one place the request ceiling and the full-row cap live.

The structural profile (the default goal profile) has a 270,000-byte whole-request
ceiling and a 24-row full-view cap. target-frame and any unnamed profile use the fallback
200,000 bytes and 16 full rows. All profiles reserve 98,304 bytes for lookups and
4,096 bytes for refusals.

``max_request_bytes`` covers the system prompt and the messages together (transmitted,
JSON-escaped bytes). ``core_request_bytes`` is derived, never stated: the ceiling minus the
two reserves, so ``core + lookup + refusal == ceiling`` holds by construction.

A campaign's ``tranche_controller.provider_limits.max_prompt_bytes`` must equal the profile's
``max_request_bytes`` (the packer counts transmitted bytes, ProviderBudget raw bytes, so the
packer stays the stricter gate); ``ProviderBudget.initialize`` refuses a changed ceiling on
resume, so a changed value applies to new campaigns only.
"""
from __future__ import annotations

REFUSAL_RESERVE_BYTES = 4096
DEFAULT = "default"
LIMITS = {
    DEFAULT: {"max_request_bytes": 200000, "lookup_reserve_bytes": 98304, "full_row_cap": 16},
    "structural_campaign": {"max_request_bytes": 270000, "lookup_reserve_bytes": 98304, "full_row_cap": 24},
}


def context_limits(profile=None) -> dict:
    """The limits of ``profile`` (an unknown or absent profile gets the default ones)."""
    limits = dict(LIMITS.get(profile) or LIMITS[DEFAULT])
    limits["refusal_reserve_bytes"] = REFUSAL_RESERVE_BYTES
    limits["core_request_bytes"] = (limits["max_request_bytes"] - limits["lookup_reserve_bytes"]
                                    - REFUSAL_RESERVE_BYTES)
    limits["profile"] = profile if profile in LIMITS else DEFAULT
    return limits


def profile_of(body) -> str | None:
    """The goal profile a request body declares (``task_context.profile``)."""
    context = body.get("task_context") if isinstance(body, dict) else None
    return (context.get("profile")) if isinstance(context, dict) else None
