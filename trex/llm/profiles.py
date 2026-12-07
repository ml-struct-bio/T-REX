"""Named, frozen LLM execution profiles and decoding resolution.

CAMPAIGN_LLM_PROFILES lists the campaign profiles. Current campaigns use qwen_32k, qwen_32k_nothink, sonnet55_32k_medium or opus5_32k_medium; qwen_v1, sonnet55_v1, opus5_v1 and the other names are kept for archived runs. Each fixes the requested model,
provider/transport, auth and billing contract, effort, timeout, token limits
and decoding. ``anthropic_api`` is declared so that an API-credit run can never
be selected implicitly; it is unqualified and fails closed under campaign
profiles until a separate qualification exists.

``legacy_public_qwen`` records the Qwen decoding of the first public T-REX
release: Planner temperature 0.2, Supervisor 0.0, thinking off, 3072 output
tokens, 90 s, first-parseable JSON object. It is kept as a named profile;
campaign goal profiles reject it.

Selecting a profile is a configuration statement. It does not establish
account access, server availability, checkpoint identity or reasoning quality;
those are verified per call and in run provenance.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Mapping

LOCAL_QWEN_MODEL = "vllm/Qwen/Qwen3.6-27B-FP8"
LOCAL_QWEN4_MODEL = "vllm/Qwen/Qwen4-35B-A3B-FP8"
LOCAL_QWEN_MODELS = frozenset({LOCAL_QWEN_MODEL, LOCAL_QWEN4_MODEL})
CAMPAIGN_LLM_PROFILES = frozenset({
    "qwen_v1", "sonnet55_v1", "opus5_v1", "opus5_32k_v1",
    "sonnet55_medium_v1", "opus5_medium_v1", "opus5_32k_medium",
    "sonnet55_32k_medium", "qwen_32k", "qwen_32k_nothink", "qwen4_32k_nothink",
})
JSON_OUTER_OBJECT = "outer_object_v1"
JSON_FIRST_PARSEABLE_OBJECT = "first_parseable_object_v0"


@dataclass(frozen=True)
class LLMProfile:
    name: str
    provider: str
    requested_model: str
    auth_billing_profile: str
    effort: str | None
    timeout_s: float
    max_tokens: int
    max_retries: int
    enable_thinking: bool
    capture_thinking: bool
    planner_temperature: float | None
    supervisor_temperature: float | None
    json_extraction: str
    identity_requirement: str
    campaign_status: str
    decoding: Mapping[str, Any] = field(default_factory=dict)
    notes: str = ""

    def as_record(self) -> dict[str, Any]:
        body = asdict(self)
        body["decoding"] = dict(self.decoding)
        body["profile_sha256"] = hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return body


_CLAUDE_CLI_DECODING = {
    "temperature_supported": False,
    "sampling": "provider default; Claude Code exposes no sampling temperature",
    "thinking": "adaptive",
}

PROFILES: dict[str, LLMProfile] = {
    "qwen_v1": LLMProfile(
        name="qwen_v1", provider="vllm", requested_model=LOCAL_QWEN_MODEL,
        auth_billing_profile="local_loopback_no_credentials", effort=None,
        timeout_s=300.0, max_tokens=16384, max_retries=1,
        enable_thinking=True, capture_thinking=True,
        planner_temperature=None, supervisor_temperature=None,
        json_extraction=JSON_OUTER_OBJECT,
        identity_requirement="served_alias_exact_match_and_weights_manifest_digest",
        campaign_status="candidate_unqualified",
        decoding={
            "temperature_supported": True,
            "request_sampling_parameters": "none sent",
            "sampling_defaults_source": (
                "served checkpoint generation_config.json applied by the vLLM server "
                "(--generation-config auto); values recorded from the pinned weights"),
            "chat_template_kwargs": {"enable_thinking": True},
            "server_reasoning_parser": "qwen3",
        },
        notes="Local Qwen serving GPU-h is charged separately from scientific workers.",
    ),
    "sonnet55_v1": LLMProfile(
        name="sonnet55_v1", provider="claude_cli", requested_model="claude-cli/claude-sonnet-5-5",
        auth_billing_profile="subscription_oauth", effort="high",
        timeout_s=300.0, max_tokens=16384, max_retries=1,
        enable_thinking=True, capture_thinking=True,
        planner_temperature=None, supervisor_temperature=None,
        json_extraction=JSON_OUTER_OBJECT,
        identity_requirement="cli_modelUsage_exact_match",
        campaign_status="candidate_unqualified",
        decoding=dict(_CLAUDE_CLI_DECODING, thinking="mandatory_adaptive"),
    ),
    "opus5_v1": LLMProfile(
        name="opus5_v1", provider="claude_cli", requested_model="claude-cli/claude-opus-5",
        auth_billing_profile="subscription_oauth", effort="high",
        timeout_s=300.0, max_tokens=16384, max_retries=1,
        enable_thinking=True, capture_thinking=True,
        planner_temperature=None, supervisor_temperature=None,
        json_extraction=JSON_OUTER_OBJECT,
        identity_requirement="cli_modelUsage_exact_match",
        campaign_status="candidate_unqualified",
        decoding=dict(_CLAUDE_CLI_DECODING),
    ),
    "anthropic_api": LLMProfile(
        name="anthropic_api", provider="anthropic", requested_model="claude-opus-5",
        auth_billing_profile="anthropic_api_key", effort=None,
        timeout_s=300.0, max_tokens=16384, max_retries=1,
        enable_thinking=False, capture_thinking=False,
        planner_temperature=None, supervisor_temperature=None,
        json_extraction=JSON_OUTER_OBJECT,
        identity_requirement="api_response_model_exact_match",
        campaign_status="declared_unqualified",
        decoding={"temperature_supported": False},
        notes=("Declared API-credit option only. No adapter qualification, billing "
               "receipt or resolved-identity contract exists; rejected under campaign profiles."),
    ),
    "legacy_public_qwen": LLMProfile(
        name="legacy_public_qwen", provider="vllm", requested_model=LOCAL_QWEN_MODEL,
        auth_billing_profile="local_loopback_no_credentials", effort=None,
        timeout_s=90.0, max_tokens=3072, max_retries=1,
        enable_thinking=False, capture_thinking=False,
        planner_temperature=0.2, supervisor_temperature=0.0,
        json_extraction=JSON_FIRST_PARSEABLE_OBJECT,
        # Plain OpenAI-compatible client: no response-model check; the
        # launcher-verified weights digest is recorded per call.
        identity_requirement="original_public_client_launcher_weights_digest",
        campaign_status="not_campaign_profile",
        decoding={
            "temperature_supported": True,
            "planner_temperature": 0.2, "supervisor_temperature": 0.0,
            "request_chat_template_kwargs": "sent only when thinking is requested",
            "server_default_chat_template_kwargs": {"enable_thinking": False},
            "source": "first public T-REX release",
        },
    ),
}


# Shared call ceiling of the 32k campaign profiles below. This is a ceiling, not
# requested reasoning length; the base profiles above keep their serialized values
# and hashes.
COMMON_CAMPAIGN_CALL_LIMITS = {"timeout_s": 600.0, "max_tokens": 32768}

# Opt-in 32K transport budget; the base profiles remain frozen. Qualification must establish actual one-turn output on saved inputs;
# neither the larger requested limit nor parseable JSON bypasses the CLI guard.
PROFILES["opus5_32k_v1"] = replace(
    PROFILES["opus5_v1"], name="opus5_32k_v1", **COMMON_CAMPAIGN_CALL_LIMITS,
    notes="Restart transport candidate: 32K requested output, 600s total call budget; one-turn and exact-model checks unchanged.",
)

# Claude campaigns use medium effort; the high-effort profile names and hashes
# stay intact for archived campaigns.
for _source, _name in (
    ("sonnet55_v1", "sonnet55_medium_v1"),
    ("opus5_v1", "opus5_medium_v1"),
    ("opus5_32k_v1", "opus5_32k_medium"),
):
    PROFILES[_name] = replace(PROFILES[_source], name=_name, effort="medium")

# Same scientific/controller contracts and repair policy; only the call ceilings
# change for these two opt-in profiles. Existing frozen runs retain their names.
for _source, _name in (
    ("sonnet55_medium_v1", "sonnet55_32k_medium"),
    ("qwen_v1", "qwen_32k"),
):
    PROFILES[_name] = replace(PROFILES[_source], name=_name,
                              **COMMON_CAMPAIGN_CALL_LIMITS)

# qwen_32k with thinking off and the first public release's role temperatures
# (Planner 0.2, Supervisor 0.0). Same local transport, server flags, call ceilings
# and JSON extraction as qwen_32k; qwen_v1/qwen_32k stay unchanged.
PROFILES["qwen_32k_nothink"] = replace(
    PROFILES["qwen_32k"], name="qwen_32k_nothink",
    enable_thinking=False, capture_thinking=False,
    planner_temperature=0.2, supervisor_temperature=0.0,
    decoding={
        **PROFILES["qwen_32k"].decoding,
        "request_sampling_parameters": "temperature per role: planner 0.2, supervisor 0.0",
        "planner_temperature": 0.2, "supervisor_temperature": 0.0,
        "sampling_defaults_source": (
            "temperature sent per request; other sampling values from the served checkpoint "
            "generation_config.json applied by the vLLM server (--generation-config auto)"),
        "chat_template_kwargs": {"enable_thinking": False},
    },
    notes=(PROFILES["qwen_32k"].notes + " Thinking off with Planner 0.2 / Supervisor 0.0, "
           "as in ORIGINAL_DEFAULTS (enable_thinking False) and legacy_public_qwen "
           "(first public T-REX release)."),
)


# qwen_32k_nothink transport and call ceilings on Qwen4-35B-A3B-FP8: vLLM Qwen4 recipe
# serving (H100, text only) and the Qwen model card's non-thinking sampling, all sent
# per request.
PROFILES["qwen4_32k_nothink"] = replace(
    PROFILES["qwen_32k_nothink"], name="qwen4_32k_nothink", requested_model=LOCAL_QWEN4_MODEL,
    planner_temperature=0.7, supervisor_temperature=0.7,
    decoding={
        **PROFILES["qwen_32k_nothink"].decoding,
        "request_sampling_parameters": "temperature 0.7 per role, top_p 0.8, top_k 20, presence_penalty 1.5",
        "planner_temperature": 0.7, "supervisor_temperature": 0.7,
        "request_sampling": {"top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
        "sampling_defaults_source": "Qwen model card, non-thinking mode; all values sent per request",
        "server_reasoning_parser": "qwen4",
        "server_flags": ["--kv-cache-dtype", "nvfp4", "--attention-config.indexer_kv_dtype", "fp8",
                         "--language-model-only"],
        "server_env": {"VLLM_USE_RUST_FRONTEND": "1"},
        "mtp_options": {"index_share_for_mtp_iteration": True},
    },
    notes=(PROFILES["qwen_32k"].notes + " Qwen4-35B-A3B-FP8, thinking off, Qwen model card "
           "non-thinking sampling; vLLM Qwen4 recipe server flags."),
)


def selected_local_profile() -> LLMProfile | None:
    """The local Qwen profile this process runs under (resolved record, else TREX_LLM_PROFILE)."""
    for name in ((resolved_from_environment() or {}).get("profile"), os.environ.get("TREX_LLM_PROFILE")):
        if qualified_local_profile(name):
            return PROFILES[name]
    return None


def local_qwen_model() -> str:
    """The selected local profile's model; the Qwen3.6 reference model otherwise."""
    selected = selected_local_profile()
    return selected.requested_model if selected else LOCAL_QWEN_MODEL


def qualified_local_profile(name: str | None) -> bool:
    """Select the existing local transport by profile semantics, not one name."""
    return name in CAMPAIGN_LLM_PROFILES and PROFILES[name].provider == "vllm"


def get_profile(name: str) -> LLMProfile:
    try:
        return PROFILES[name]
    except KeyError:
        raise ValueError(f"Unknown LLM profile {name!r}; choose one of {sorted(PROFILES)}") from None


def campaign_contract_active(campaign: bool | None = None) -> bool:
    if campaign is not None:
        return bool(campaign)
    from ..campaign_profiles import goal_profile
    import os
    # A default prompt contract does not opt bare callers into different LLM settings.
    if "TREX_CAMPAIGN_GOAL_PROFILE" not in os.environ:
        return False
    goal_profile()  # validates the configured profile (the ``legacy`` value raises)
    return True


# Defaults for every non-Claude-CLI provider (as in the first public T-REX release).
ORIGINAL_DEFAULTS = {
    "timeout_s": 90.0, "max_tokens": 3072, "max_retries": 1,
    "enable_thinking": False, "effort": None, "capture_thinking": False,
}
# Claude Code CLI defaults for unprofiled calls (medium effort); the defaults
# above stay unchanged for the other providers.
CLAUDE_CLI_DEFAULTS = {
    "timeout_s": 300.0, "max_tokens": 16384, "max_retries": 1,
    "enable_thinking": True, "effort": "medium", "capture_thinking": True,
}
SETTING_KEYS = tuple(ORIGINAL_DEFAULTS)


@dataclass(frozen=True)
class ResolvedLLM:
    """Effective decoding contract for one controller run (both roles)."""

    model: str
    provider: str
    profile: str | None
    timeout_s: float
    max_tokens: int
    max_retries: int
    enable_thinking: bool
    effort: str | None
    capture_thinking: bool
    planner_temperature: float | None
    supervisor_temperature: float | None
    json_extraction: str
    campaign: bool
    profile_record: Mapping[str, Any] | None = None

    def as_record(self) -> dict[str, Any]:
        body = asdict(self)
        body["profile_record"] = dict(self.profile_record) if self.profile_record else None
        return body


def resolve_llm(
    *,
    model: str | None,
    profile: str | None = None,
    explicit: Mapping[str, Any] | None = None,
    campaign: bool | None = None,
) -> ResolvedLLM:
    """Resolve model, provider and decoding; raise ValueError when inconsistent.

    A named profile is frozen: an explicit model or setting may restate a profile
    value but cannot change it. Campaign profiles require either a Claude Code
    CLI model with a full ID or an explicit supported Qwen profile; ``anthropic_api`` and
    other declared-but-unqualified profiles fail closed there.
    """
    from .registry import detect_provider

    campaign = campaign_contract_active(campaign)
    # Callers pass only settings that were actually supplied.
    explicit = dict(explicit or {})
    unknown = set(explicit) - set(SETTING_KEYS)
    if unknown:
        raise ValueError(f"Unknown LLM setting(s): {sorted(unknown)}")
    if profile:
        selected = get_profile(profile)
        if campaign and selected.name not in CAMPAIGN_LLM_PROFILES:
            raise ValueError(
                f"LLM profile {selected.name} is {selected.campaign_status}; campaign "
                f"profiles accept only {sorted(CAMPAIGN_LLM_PROFILES)}")
        if model and model != selected.requested_model:
            raise ValueError(f"LLM profile {selected.name} fixes model {selected.requested_model}; got {model}")
        frozen = {"timeout_s": selected.timeout_s, "max_tokens": selected.max_tokens,
                  "max_retries": selected.max_retries, "enable_thinking": selected.enable_thinking,
                  "effort": selected.effort, "capture_thinking": selected.capture_thinking}
        changed = sorted(k for k, v in explicit.items() if frozen[k] != v)
        if changed:
            raise ValueError(f"LLM profile {selected.name} is frozen; conflicting setting(s): {changed}")
        provider = detect_provider(selected.requested_model, campaign=campaign)\
            if selected.provider != "anthropic" else "anthropic"
        return ResolvedLLM(
            model=selected.requested_model, provider=provider, profile=selected.name,
            planner_temperature=selected.planner_temperature,
            supervisor_temperature=selected.supervisor_temperature,
            json_extraction=selected.json_extraction, campaign=campaign,
            profile_record=selected.as_record(), **frozen)
    if not model:
        if campaign:
            raise ValueError("Campaign runs require an explicit claude-cli/<full model ID> or llm profile")
        model = LOCAL_QWEN_MODEL
    provider = detect_provider(model, campaign=campaign)
    if campaign and provider == "vllm":
        raise ValueError("Set an explicit Qwen campaign profile, such as qwen_32k or qwen_32k_nothink")
    defaults = CLAUDE_CLI_DEFAULTS if provider == "claude_cli" else ORIGINAL_DEFAULTS
    values = {**defaults, **explicit}
    original = provider != "claude_cli" and not campaign
    return ResolvedLLM(
        model=model, provider=provider, profile=None,
        planner_temperature=0.2 if original else None,
        supervisor_temperature=0.0 if original else None,
        json_extraction=JSON_OUTER_OBJECT if campaign else JSON_FIRST_PARSEABLE_OBJECT,
        campaign=campaign, **values)


def resolved_from_environment() -> dict[str, Any] | None:
    raw = os.environ.get("TREX_LLM_RESOLVED", "").strip()
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def call_identity(usage: dict | None, *, role: str | None = None) -> dict[str, Any]:
    """Provider-neutral per-call profile annotation; no fabricated identity."""
    resolved = resolved_from_environment()
    if not resolved:
        return {}
    out = {"llm_profile": resolved.get("profile")}
    record = resolved.get("profile_record") or None
    if isinstance(record, dict):
        out["llm_profile_sha256"] = record.get("profile_sha256")
    if role in {"planner", "supervisor"}:
        out["requested_temperature"] = resolved.get(f"{role}_temperature")
    return out


def explicit_settings_from_environment(environment: Mapping[str, str] | None = None) -> dict[str, Any]:
    """TREX_LLM_* values that were explicitly exported (unset stays unset)."""
    environment = os.environ if environment is None else environment
    out: dict[str, Any] = {}
    for key, name, kind in (("timeout_s", "TREX_LLM_TIMEOUT_S", float),
                            ("max_tokens", "TREX_LLM_MAX_TOKENS", int),
                            ("max_retries", "TREX_LLM_MAX_RETRIES", int),
                            ("enable_thinking", "TREX_LLM_THINKING", lambda v: bool(int(v))),
                            ("capture_thinking", "TREX_LLM_CAPTURE_THINKING", lambda v: bool(int(v)))):
        raw = environment.get(name)
        if raw not in (None, ""):
            out[key] = kind(raw)
    effort = environment.get("TREX_LLM_EFFORT")
    if effort:
        out["effort"] = effort
    return out


def resolve_from_environment(model: str | None) -> ResolvedLLM:
    """Resolve the run's LLM contract from TREX_* variables (launcher view)."""
    return resolve_llm(model=model, profile=os.environ.get("TREX_LLM_PROFILE") or None,
                       explicit=explicit_settings_from_environment())
