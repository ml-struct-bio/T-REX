"""Optional cross-campaign memory injection for Planner/Supervisor prompts."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any


ENV_NAME = "TREX_CROSS_CAMPAIGN_MEMORY"
MEMORY_SCHEMA = "trex.cross-campaign-memory"
ADVISORY_PROFILE = "advisory_prior"
SOURCE_PROFILE = "source_memory"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _memory_path_from_env() -> Path | None:
    raw = os.environ.get(ENV_NAME, "").strip()
    if not raw:
        return None
    return Path(raw).expanduser().resolve()


@lru_cache(maxsize=4)
def _load_memory(path_text: str, expected_sha256: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    path = Path(path_text)
    if not path.is_file():
        raise FileNotFoundError(f"{ENV_NAME} points to missing file: {path}")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Historical memory changed while reading")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"{ENV_NAME} must point to a {MEMORY_SCHEMA} JSON object")
    if data.get("schema") != MEMORY_SCHEMA:
        raise ValueError(
            f"{ENV_NAME} must point to {MEMORY_SCHEMA} JSON, got "
            f"{data.get('schema')!r}"
        )
    for key in ("scope", "usage_contract", "stable_core", "contextual_design_memory"):
        if key not in data:
            raise ValueError(f"{ENV_NAME} missing required top-level key: {key}")
    meta = {
        "enabled": True,
        "path": str(path),
        "sha256": digest,
        "schema": data["schema"],
        "historical_campaign_count": (data.get("scope") or {}).get("historical_campaign_count"),
        "assembled_token_count": (data.get("retrieval_metadata") or {}).get("assembled_token_count"),
        "selected_contextual_entry_ids": (data.get("retrieval_metadata") or {}).get("selected_contextual_entry_ids", []),
    }
    return data, meta


def cross_campaign_memory_metadata(path: Path | str) -> dict[str, Any]:
    """Validate a memory artifact and return its content identity."""

    path = Path(path).expanduser().resolve()
    _, metadata = _load_memory(str(path), _sha256(path))
    return copy.deepcopy(metadata)


def cross_campaign_memory_for_prompt() -> dict[str, Any] | None:
    """Return a copy of the validated LLM-facing memory, or None when disabled.

    The prompt never receives the filesystem path. The path and SHA are kept in
    prompt audit only, so memory-enabled runs are traceable without leaking local
    paths into the model context.
    """
    path = _memory_path_from_env()
    if path is None:
        return None
    data, meta = _load_memory(str(path), _sha256(path))
    from .campaign_profiles import goal_profile
    goal_profile()  # profile validation: raises on an unsupported value
    # Retain observations/priors as quoted data; never replay an earlier campaign's controller instructions.
    payload = {key: copy.deepcopy(data[key]) for key in
               ("schema", "scope", "stable_core", "contextual_design_memory")}
    # SU/worker-GPU-hour primacy text never reaches a campaign role,
    # whichever memory section carries it (path + SHA256 of each removal kept).
    from .target_context import _DROPPED, _strip_su_primacy
    removed = []
    for key in ("scope", "stable_core", "contextual_design_memory"):
        kept = _strip_su_primacy(payload[key], key, removed)
        payload[key] = None if kept is _DROPPED else kept
    payload["presentation_contract"] = {
        "profile": ADVISORY_PROFILE, "knowledge_kind": "historical_advisory_prior",
        "instruction_authority": "none", "measured_current_target_evidence": False,
        "su_primacy_removed": removed,
        "omitted_source_fields": sorted(set(data) - set(payload)),
        "use": "Condition on current compatible evidence; never override current goals, capability, thresholds or resource authority."}
    payload.setdefault("source", {})
    payload["source"]["sha256"] = meta["sha256"]
    return payload


def cross_campaign_memory_prompt_audit() -> dict[str, Any] | None:
    """Report configured/loaded/selected_for_prompt from the actual state.

    configured: the run environment names a memory file. loaded: that file was read
    and validated now. selected_for_prompt: the role builders will place a nonempty
    projection in the user payload. The actually transmitted input artifact is
    still verified per model call.
    """
    path = _memory_path_from_env()
    if path is None:
        return None
    from .identity import digest
    try:
        _, meta = _load_memory(str(path), _sha256(path))
        payload = cross_campaign_memory_for_prompt()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return {"enabled": False, "path": str(path), "configured": True, "loaded": False,
                "selected_for_prompt": False, "load_error": f"{type(exc).__name__}: {exc}",
                "injection_evidence": "No projection; the role prompt builders fail closed"}
    selected = isinstance(payload, dict) and bool(payload)
    return {**copy.deepcopy(meta), "configured": True, "loaded": True,
            "selected_for_prompt": selected,
            "prompt_projection_sha256": digest(payload) if selected else None,
            "projection_profile": (payload.get("presentation_contract", {}).get("profile", SOURCE_PROFILE)
                                   if selected else None),
            "injection_evidence": "Verify actual input artifact for each model call"}


def cross_campaign_memory_evidence_refs() -> set[str]:
    """Evidence-ref labels that the LLM may cite from cross-campaign memory."""
    path = _memory_path_from_env()
    if path is None:
        return set()
    data = cross_campaign_memory_for_prompt()
    prefixes = ("caution:", "config:", "diagnostic:", "state_response:", "target_context:")
    refs = {
        "cross_campaign_memory",
        "stable_core",
        "contextual_design_memory",
    }

    def visit(obj: Any) -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                if isinstance(key, str) and key.strip():
                    refs.add(key)
                if key in {"entry_id", "id", "evidence_ref"} and isinstance(value, str):
                    refs.add(value)
                visit(value)
        elif isinstance(obj, list):
            for value in obj:
                visit(value)
        elif isinstance(obj, str) and obj.startswith(prefixes):
            refs.add(obj)

    visit(data)
    base_refs = set(refs)
    refs.update(f"cross_campaign_memory:{ref}" for ref in base_refs if ref)
    refs.update(f"cross_campaign_memory::{ref}" for ref in base_refs if ref)
    return refs
