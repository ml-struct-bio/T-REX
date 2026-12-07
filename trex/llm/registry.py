"""Model registry: maps model strings to the decision transport.

Without ``TREX_CAMPAIGN_GOAL_PROFILE`` in the environment (bare callers outside a
campaign) the general provider routing applies and keeps the Claude Code CLI:

    "claude-cli/claude-opus-5"  -> Claude Code CLI (subscription OAuth)
    "claude-sonnet-4-6"         -> Anthropic SDK
    "gpt-5.4-mini", "o4-mini"   -> OpenAI
    "gemini-2.5-pro"            -> Gemini
    "vllm/<model>", "ollama/<model>", "http(s)://host:port/model"
                                -> OpenAI-compatible endpoint (any base_url;
                                   includes vllm/Qwen/Qwen3.6-27B-FP8)

Local Qwen through the qualified loopback transport (manifest-verified identity,
context precheck) is used by campaign profiles and the explicit ``qwen_v1``
profile only.

Campaign profiles accept only ``claude-cli/<full Claude model ID>`` or the
local Qwen model (selected through the ``qwen_v1`` profile). Provider SDK
paths and the declared ``anthropic_api`` profile fail closed there.
"""
import json
import os
from pathlib import Path
from urllib.parse import urlparse

from .base import LLMClient
from .claude_cli_client import ClaudeCLIClient, DEFAULT_MODEL
from .profiles import LOCAL_QWEN_MODEL, LOCAL_QWEN_MODELS, campaign_contract_active, local_qwen_model

# Provider detection rules outside campaign profiles (checked in order).
_PROVIDER_PREFIXES = [
    ("claude", "anthropic"),
    ("gpt-", "openai"),
    ("o1", "openai"),
    ("o3", "openai"),
    ("o4", "openai"),
    ("gemini", "gemini"),
    ("ollama/", "openai_compat"),
    ("vllm/", "openai_compat"),
    ("http://", "openai_compat"),
    ("https://", "openai_compat"),
]

# Known local API base URLs.
_LOCAL_ENDPOINTS = {
    "ollama": "http://localhost:11434/v1",
    "vllm": "http://localhost:8000/v1",
}

# Client options that are T-REX call settings, not SDK constructor arguments.
_CALL_ONLY_OPTIONS = ("enable_thinking", "effort", "capture_thinking", "check_local_context")


def validate_local_qwen_endpoint(endpoint: str) -> None:
    parsed = urlparse(endpoint)
    if (parsed.scheme != "http" or parsed.hostname != "127.0.0.1"
            or not parsed.port or parsed.path.rstrip("/") != "/v1"
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("Local Qwen requires http://127.0.0.1:<port>/v1")


def local_qwen_metadata() -> dict:
    from ..provenance import verify_model_manifest
    model = local_qwen_model()
    if not os.environ.get("TREX_QWEN_MODEL_PATH"):
        from .local_server import check_endpoint
        endpoint = os.environ.get("TREX_VLLM_BASE_URL", "")
        check_endpoint(endpoint, model.split("/", 1)[1])
        return {"provider": "vllm", "client_model": model,
                "served_name": model.split("/", 1)[1],
                "content_sha256": None, "weights_available_locally": False,
                "checkpoint_identity_status": "served_alias_only_unverified",
                "base_url": endpoint}

    model_path = Path(os.environ["TREX_QWEN_MODEL_PATH"]).resolve()
    manifest_path = Path(os.environ["TREX_MODEL_MANIFEST"]).resolve()
    digest = verify_model_manifest(model_path, json.loads(manifest_path.read_text()))
    return {"provider": "vllm", "client_model": model,
            "served_name": model.split("/", 1)[1],
            "path": str(model_path), "manifest_path": str(manifest_path),
            "content_sha256": digest, "weights_available_locally": True,
            "checkpoint_identity_status": "weights_manifest_verified",
            "generation_config": served_generation_config(model_path)}


def served_generation_config(model_path: Path) -> dict:
    """Record the checkpoint sampling defaults the vLLM server applies (qwen_v1)."""
    import hashlib
    path = Path(model_path) / "generation_config.json"
    try:
        raw = path.read_bytes()
        values = json.loads(raw)
    except (OSError, ValueError):
        return {"status": "unavailable", "path": str(path)}
    keys = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty",
            "presence_penalty", "do_sample")
    return {"status": "recorded", "path": str(path),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "sampling": {k: values.get(k) for k in keys if isinstance(values, dict) and k in values}}


def _claude_cli_model_ok(model: str) -> bool:
    return model.startswith("claude-cli/claude-") and not any(c.isspace() for c in model)


def detect_provider(model: str, *, campaign: bool | None = None) -> str:
    """Return the transport for ``model``; raise ValueError when not admissible."""
    if model in LOCAL_QWEN_MODELS:
        return "vllm"
    if model.startswith("claude-cli/"):
        if not _claude_cli_model_ok(model):
            raise ValueError("Choose claude-cli/<full Claude model ID>, such as claude-cli/claude-opus-5.")
        return "claude_cli"
    if campaign_contract_active(campaign):
        raise ValueError(
            "Choose claude-cli/<full Claude model ID> or local Qwen (vllm/Qwen/Qwen3.6-27B-FP8, e.g. profile qwen_32k); campaigns accept no SDK/API provider."
        )
    model_lower = model.lower()
    for prefix, provider in _PROVIDER_PREFIXES:
        if model_lower.startswith(prefix):
            return provider
    # Default: OpenAI (most compatible).
    return "openai"


def _sdk_kwargs(kwargs: dict, *, keep_base_url: bool) -> dict:
    """Drop T-REX call options before constructing an SDK client."""
    out = {k: v for k, v in kwargs.items() if k not in _CALL_ONLY_OPTIONS}
    base_url = out.pop("base_url", None)
    if keep_base_url and base_url:
        out["base_url"] = base_url
    return out


def qualified_local_qwen_transport(campaign: bool | None = None) -> bool:
    """True when local Qwen uses the qualified loopback transport.

    That transport (exact served-alias check, serving-tokenizer context
    precheck, explicit chat-template flag, weights identity) belongs to the
    campaign profiles and the explicit ``qwen_v1`` profile. Outside campaign
    profiles the plain OpenAI-compatible client applies.
    """
    if campaign_contract_active(campaign):
        return True
    from .profiles import resolved_from_environment, qualified_local_profile
    resolved = resolved_from_environment() or {}
    return any(qualified_local_profile(name) for name in
               (resolved.get("profile"), os.environ.get("TREX_LLM_PROFILE")))


def create_client(model: str = DEFAULT_MODEL, **kwargs) -> LLMClient:
    campaign = kwargs.pop("campaign", None)
    provider = detect_provider(model, campaign=campaign)
    if provider == "vllm" and not qualified_local_qwen_transport(campaign):
        provider = "openai_compat"  # plain OpenAI-compatible route for vllm/<served model>
    if provider == "vllm":
        endpoint = kwargs.pop("base_url", None) or ""
        validate_local_qwen_endpoint(endpoint)
        from .openai_client import OpenAIClient
        import httpx
        kwargs.pop("effort", None)  # Claude CLI option; Qwen uses enable_thinking.
        return OpenAIClient(model=model.split("/", 1)[1], base_url=endpoint,
                            api_key="local-only", http_client=httpx.Client(trust_env=False),
                            check_local_context=True,
                            **kwargs)
    if provider == "claude_cli":
        if kwargs.pop("base_url", None):
            raise ValueError("API endpoints are disabled for Claude Code CLI")
        return ClaudeCLIClient(model=model.split("/", 1)[1], **kwargs)

    # General provider routing (outside campaign profiles only; detect_provider
    # rejects these under campaign profiles).
    enable_thinking = kwargs.get("enable_thinking", False)
    capture_thinking = kwargs.get("capture_thinking", False)
    if provider == "anthropic":
        from .anthropic_client import AnthropicClient
        return AnthropicClient(model=model, **_sdk_kwargs(kwargs, keep_base_url=False))
    if provider == "openai":
        from .openai_client import OpenAIClient
        return OpenAIClient(model=model, enable_thinking=enable_thinking,
                            capture_thinking=capture_thinking,
                            **_sdk_kwargs(kwargs, keep_base_url=False))
    if provider == "gemini":
        from .gemini_client import GeminiClient
        options = _sdk_kwargs(kwargs, keep_base_url=False)
        return GeminiClient(model=model, **{k: v for k, v in options.items() if k == "api_key"})
    if provider == "openai_compat":
        from .openai_client import OpenAIClient
        options = _sdk_kwargs(kwargs, keep_base_url=False)
        base_url_override = kwargs.get("base_url") or None
        # Parse "provider/model_name" format
        if "/" in model and not model.startswith("http"):
            prefix, actual_model = model.split("/", 1)
            base_url = base_url_override or _LOCAL_ENDPOINTS.get(prefix, "http://localhost:8000/v1")
        else:
            # Custom endpoint: "http://host:port/model_name"
            parts = model.rsplit("/", 1)
            base_url = base_url_override or (parts[0] + "/v1" if len(parts) > 1 else model)
            actual_model = parts[1] if len(parts) > 1 else "default"
        options.pop("api_key", None)
        return OpenAIClient(
            model=actual_model,
            base_url=base_url,
            api_key="not-needed",  # Local models don't need keys
            # Default when unspecified; campaigns pass it.
            enable_thinking=kwargs.get("enable_thinking", True),
            capture_thinking=capture_thinking,
            **options,
        )
    raise ValueError(f"Unknown provider for model: {model}")


def list_providers() -> dict:
    return {
        "vllm": {"examples": [LOCAL_QWEN_MODEL], "env_key": "local loopback server only"},
        "claude_cli": {
            "examples": [DEFAULT_MODEL],
            "env_key": "Claude subscription login via claude auth login",
        },
        "anthropic": {
            "examples": ["claude-haiku-4-5-20251001", "claude-sonnet-4-6", "claude-opus-4-6"],
            "env_key": "ANTHROPIC_API_KEY",
            "scope": "only without TREX_CAMPAIGN_GOAL_PROFILE (campaign profiles reject it); anthropic_api profile is unqualified",
        },
        "openai": {
            "examples": ["gpt-5.4-mini", "gpt-4o", "gpt-4o-mini", "o4-mini"],
            "env_key": "OPENAI_API_KEY",
            "scope": "only without TREX_CAMPAIGN_GOAL_PROFILE (campaign profiles reject it)",
        },
        "gemini": {
            "examples": ["gemini-2.0-flash", "gemini-2.5-pro"],
            "env_key": "GEMINI_API_KEY",
            "scope": "only without TREX_CAMPAIGN_GOAL_PROFILE (campaign profiles reject it)",
        },
        "openai_compat": {
            "examples": ["ollama/gemma3:27b", "vllm/Qwen3.5-32B"],
            "env_key": "None (local)",
            "scope": "only without TREX_CAMPAIGN_GOAL_PROFILE (campaign profiles reject it)",
        },
    }
