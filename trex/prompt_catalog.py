"""Auditable catalog of available LLM prompt implementations.

The runtime prompt constants and builder functions are the single source of
truth.  This module renders them for the publication supplement and records
compact hashes in every run-provenance artifact. Catalog membership does not
mean that an implementation is invoked by a campaign: the standalone LLM
Critic is distinct from the campaign's deterministic advisory guard.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

from . import critic, planner, supervisor
from .cross_campaign_memory import ADVISORY_PROFILE, cross_campaign_memory_prompt_audit


PROMPT_CATALOG_SCHEMA = "trex.prompt-catalog"
PROMPT_USAGE_SCOPE = {
    "planner": "campaign_llm",
    "supervisor": "campaign_llm",
    "critic": "standalone_optional_llm",
}
PROMPT_FLOW = {
    "critic": [
        "system instructions",
        "current evidence summary",
        "Planner recommendation",
        "flag-only audit response",
    ],
}


# Campaign goal profiles (target-frame, structural) have no campaign Critic and no Critic-flag feedback.
PACKING_STEP = "<packing>"  # filled per goal profile by prompt_flow (trex.llm.context_limits)
CAMPAIGN_PROMPT_FLOW = {
    "planner": [
        "system instructions (shared contract and addendum)",
        "compact decision evidence view",
        "shared task_context: goal, reviewed priors, methods (descriptions and current settings), executable observation protocols, working examples, decision memory, supply signals, rejection receipts (capped; index rows name every member)",
        "active hypothesis stubs (full cards are snapshot rows)",
        f"optional {ADVISORY_PROFILE}",
        PACKING_STEP,
        "at most one dependency re-decision when a decision cites a shown row whose required components were omitted",
    ],
    "supervisor": [
        "system instructions (shared contract and addendum)",
        "the same compact decision evidence view",
        "the same shared task_context",
        "this tick's HypothesisCards with intent contracts",
        "validated ActionCandidates, observation_proposals and action schema (launch = rank + continue)",
        f"optional {ADVISORY_PROFILE}",
        PACKING_STEP,
        "at most one dependency re-decision when a decision cites a shown row whose required components were omitted",
    ],
}


def _packing_step() -> str:
    """The packing line of the campaign prompt flow, stated with the profile's own limits."""
    from .campaign_profiles import goal_profile
    from .llm.context_limits import context_limits
    limits = context_limits(goal_profile())
    text = (f"tiered packing within {limits['max_request_bytes']} bytes, "
            "by a declared per-key retention policy")
    if limits["profile"] in {"structural_campaign"}:
        text += ("; system prompt + messages counted together; static members (reviewed priors, method cards, "
                 "capability notes, constant action schema, legends) travel in a system-prompt STATIC CONTEXT "
                 "block; rows in evidence-first priority order with an exact index of the rows not sent in full")
    return text


CAMPAIGN_SYSTEM_STEP = "system instructions (shared contract and addendum)"


def prompt_flow(role: str) -> list[str]:
    from .campaign_profiles import goal_profile
    goal_profile()  # profile validation: raises on ``legacy`` or an unknown value
    if role in CAMPAIGN_PROMPT_FLOW:
        system_step = CAMPAIGN_SYSTEM_STEP
        if goal_profile() == "structural_campaign":
            system_step = "system instructions (common SU contract, target facts and selected optional goals/tools)"
        return [_packing_step() if step == PACKING_STEP else system_step if step == CAMPAIGN_SYSTEM_STEP
                else step for step in CAMPAIGN_PROMPT_FLOW[role]]
    return list(PROMPT_FLOW[role])


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _source_metadata(module: Any) -> dict[str, str]:
    path = Path(inspect.getsourcefile(module) or module.__file__).resolve()
    return {
        "path": f"trex/{path.name}",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def build_prompt_catalog() -> dict[str, Any]:
    """Return exact system prompts and source-backed dynamic builders."""

    planner_system = planner.planner_system_prompt()
    supervisor_system = supervisor.supervisor_system_prompt()
    critic_system = critic.CRITIC_SYSTEM
    return {
        "schema": PROMPT_CATALOG_SCHEMA,
        "cross_campaign_memory": cross_campaign_memory_prompt_audit(),
        "roles": {
            "planner": {
                "usage_scope": PROMPT_USAGE_SCOPE["planner"],
                "runtime_source": _source_metadata(planner),
                "flow": prompt_flow("planner"),
                "system_prompt": planner_system,
                "system_prompt_sha256": _sha256_text(planner_system),
                "dynamic_user_prompt_builder": inspect.getsource(
                    planner.build_user_prompt
                ),
                "call_defaults": asdict(planner.PlannerCallConfig()),
            },
            "supervisor": {
                "usage_scope": PROMPT_USAGE_SCOPE["supervisor"],
                "runtime_source": _source_metadata(supervisor),
                "flow": prompt_flow("supervisor"),
                "system_prompt": supervisor_system,
                "system_prompt_sha256": _sha256_text(supervisor_system),
                "dynamic_user_prompt_builder": inspect.getsource(
                    supervisor.build_user_prompt
                ),
                "call_defaults": asdict(supervisor.SupervisorCallConfig()),
            },
            "critic": {
                "usage_scope": PROMPT_USAGE_SCOPE["critic"],
                "runtime_source": _source_metadata(critic),
                "flow": prompt_flow("critic"),
                "system_prompt": critic_system,
                "system_prompt_sha256": _sha256_text(critic_system),
                "dynamic_user_prompt_builder": inspect.getsource(
                    critic.build_critic_user_prompt
                ),
                "payload_builder": inspect.getsource(critic.build_critic_payload),
                "call_defaults": asdict(critic.CriticCallConfig()),
            },
        },
    }


def runtime_prompt_metadata(
    *,
    model: str | None = None,
    base_url: str | None = None,
    critic_enabled: bool | None = None,
    timeout_s: float | None = None,
    max_tokens: int | None = None,
    max_retries: int | None = None,
    enable_thinking: bool | None = None,
    effort: str | None = None,
    capture_thinking: bool | None = None,
) -> dict[str, Any]:
    """Return available prompt identities and campaign role metadata.

    Campaign goal profiles (target-frame, structural): ``critic_enabled`` is ignored; neither a
    Critic LLM nor a deterministic Critic runs. Model/endpoint overrides
    identify declared configuration, not actual model invocations.
    """

    from .campaign_profiles import goal_profile
    goal_profile()  # profile validation: raises on ``legacy`` or an unknown value
    catalog = build_prompt_catalog()
    roles: dict[str, dict[str, Any]] = {}
    for role, item in catalog["roles"].items():
        if role not in {"planner", "supervisor"}:
            continue
        call_configuration = dict(item["call_defaults"])
        if model is not None:
            call_configuration["model"] = model
        if base_url is not None:
            call_configuration["base_url"] = base_url
        for key, value in (("timeout_s", timeout_s), ("max_tokens", max_tokens), ("max_retries", max_retries),
                           ("enable_thinking", enable_thinking), ("effort", effort),
                           ("capture_thinking", capture_thinking)):
            if value is not None:
                call_configuration[key] = value
        from .llm.claude_cli_client import thinking_is_mandatory
        mandatory = thinking_is_mandatory(call_configuration["model"])
        call_configuration["thinking_mandatory"] = mandatory
        call_configuration["thinking_enabled"] = bool(call_configuration.get("enable_thinking")) or mandatory
        call_configuration["temperature_supported"] = False
        call_configuration["temperature"] = None
        roles[role] = {
            "usage_scope": item["usage_scope"],
            "runtime_source": item["runtime_source"],
            "system_prompt_sha256": item["system_prompt_sha256"],
            "call_configuration": call_configuration,
        }
    return {
        "schema": catalog["schema"],
        "cross_campaign_memory": catalog["cross_campaign_memory"],
        "deterministic_guard": {
            "enabled": False,
            "status": "removed_from_campaign",
        },
        "roles": roles,
    }


def render_prompt_catalog(roles: Iterable[str]) -> str:
    """Render a stable, human-readable publication supplement."""

    catalog = build_prompt_catalog()
    chunks = [
        "T-REX available LLM prompt catalog",
        f"Format: {catalog['schema']}",
        "Catalog membership is not a record of model invocations.",
        "Cross-campaign memory: "
        + json.dumps(catalog["cross_campaign_memory"], sort_keys=True),
        "",
    ]
    for role in roles:
        item = catalog["roles"][role]
        chunks.extend([
            "=" * 88,
            role.upper(),
            "=" * 88,
            "Usage scope: " + item["usage_scope"],
            "Runtime source: " + item["runtime_source"]["path"],
            "Runtime source SHA256: " + item["runtime_source"]["sha256"],
            "System prompt SHA256: " + item["system_prompt_sha256"],
            "Module defaults: " + json.dumps(item["call_defaults"], sort_keys=True),
            "Prompt flow: " + " -> ".join(item["flow"]),
            "",
            "[SYSTEM PROMPT]",
            item["system_prompt"].rstrip(),
            "",
            "[DYNAMIC USER-PROMPT BUILDER]",
            item["dynamic_user_prompt_builder"].rstrip(),
        ])
        if role == "critic":
            chunks.extend([
                "",
                "[CRITIC PAYLOAD BUILDER]",
                item["payload_builder"].rstrip(),
            ])
        chunks.append("")
    return "\n".join(chunks).rstrip() + "\n"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Render available Planner/Supervisor prompts and the optional "
            "standalone LLM Critic prompt; catalog membership does not imply use."
        )
    )
    parser.add_argument(
        "--role", choices=("all", "campaign", "planner", "supervisor", "critic"), default="all",
        help="campaign renders the two campaign roles (Planner and Supervisor) only",
    )
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--list", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    catalog = build_prompt_catalog()
    roles = (list(catalog["roles"]) if args.role == "all" else
             ["planner", "supervisor"] if args.role == "campaign" else [args.role])
    if args.list:
        for role in roles:
            print(f"{role}: {catalog['roles'][role]['runtime_source']['path']}")
        return 0
    if args.format == "json":
        print(json.dumps({
            "schema": catalog["schema"],
            "cross_campaign_memory": catalog["cross_campaign_memory"],
            "roles": {role: catalog["roles"][role] for role in roles},
        }, indent=2, sort_keys=True))
    else:
        print(render_prompt_catalog(roles), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
