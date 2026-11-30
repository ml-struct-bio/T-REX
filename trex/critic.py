"""Standalone advisory LLM Critic prompt (catalogued only).

Campaigns never run it: the controller rejects --enable-critic 1.
Flags never override selection decisions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


from .design_examples import lifetime_designs
from .schemas import (
    EvidenceSummary,
    to_jsonable,
    hypothesis_proposals,
)


CRITIC_SYSTEM = (
    "You are a critic reviewing a Planner's recommendation. Flag ONLY if "
    "you can identify SPECIFIC, EVIDENCE-CITED issues. Do not invent target "
    "characteristics you don't have evidence for.\n\n"
    "Categories (flag ONLY with specific evidence):\n"
    "  (b) Deadline violation: cite remaining_wall_h vs expected method "
    "runtime.\n"
    "  (d) Default-bias: ONLY flag if the SAME family was proposed in "
    "the last 3 ticks across 3+ different target_classes with no "
    "rationale shift.\n\n"
    "If you cannot identify a SPECIFIC issue cited from the evidence "
    "above, respond 'no_flags'. Novel targets, exploratory probes, and "
    "reasoned first-attempts are NOT issues. When in doubt, do not flag."
)


@dataclass(frozen=True)
class CriticCallConfig:
    model: str = "claude-cli/claude-opus-5"
    base_url: str = ""  # Compatibility field; no endpoint is used.
    max_tokens: int = 256
    temperature: float | None = None
    enable_thinking: bool = False
    effort: str | None = None
    capture_thinking: bool = False
    timeout_s: float = 30.0
    max_retries: int = 1
    enabled: bool = False


def build_critic_payload(
    evidence: EvidenceSummary,
    planner_output: Any,  # PlannerOutput; avoid circular import
) -> dict:
    """Build the compact evidence view used by the advisory Critic."""
    return {
        "target_id": evidence.target_id,
        "target_class": getattr(evidence, "target_class", None),
        "remaining_wall_h": evidence.remaining_wall_h,
        "state_label": evidence.state_label,
        "axis_stats": {k: {"pass": v.pass_count, "near_pass": v.near_pass_count,
                             "fail": v.fail_count, "median": v.median_raw}
                         for k, v in evidence.axis_stats.items()},
        "diagnostic_metric_stats": to_jsonable(evidence.diagnostic_metric_stats),
        "design_diagnostic_blockers": [
            {"result_id": e.result_id, "selected_as": e.selected_as, "family": e.family,
             "diagnostic_blocking_axis": e.diagnostic_blocking_axis}
            for e in lifetime_designs(evidence.design_examples)
            if e.diagnostic_blocking_axis
        ][:6],
        "planner_proposal": {
            "valid": planner_output.valid,
            "abstain": planner_output.abstain,
            "rationale": (planner_output.rationale or "")[:500],
            "cards": [{"description": c.description, "proposals": hypothesis_proposals(c)}
                      for c in (planner_output.cards or [])[:4]],
        },
    }


def build_critic_user_prompt(
    evidence: EvidenceSummary,
    planner_output: Any,
) -> str:
    """Build the exact user message sent to the publication critic."""

    payload = build_critic_payload(evidence, planner_output)
    return (
        "Review the Planner's recommendation against the evidence. "
        "Flag specific, evidence-cited issues per the categories above, or "
        "'no_flags'.\n\n"
        + json.dumps(payload, default=str, indent=2)
    )
