"""T-REX controller selection entry and the Selector configuration.

Campaigns delegate launch selection to the campaign action contract:
``select_launches`` calls ``campaign_contract.select_launches``, which selects the
Supervisor's candidates with a continue action in global_rank order, at most dispatch_slots
of them (all continued candidates for ranked budget admission under ``a5x_decision_rules``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .schemas import (
    ActionCandidate,
    EvidenceSummary,
    LaunchDecision,
    SupervisorOutput,
)


@dataclass(frozen=True)
class SelectorConfig:
    #: dispatch_slots: how many launches the controller accepts from one decision.
    available_slots: int = 3
    #: Length of ``execution_realization.recent_started`` in the recorded evidence
    #: (``--selector-mode-window-k``).
    mode_window_k: int = 10


def select_launches(
    evidence: EvidenceSummary,
    candidates: list[ActionCandidate],
    sup_out: SupervisorOutput,
    *,
    cfg: SelectorConfig | None = None,
    tick_id: str = "tick_xxx",
    fallback_reason: str | None = None,
    for_reservation: bool = False,
) -> tuple[list[LaunchDecision], dict[str, Any]]:
    """Return a bounded preview, or all continued candidates for ranked budget admission."""
    from . import campaign_contract
    from .campaign_profiles import goal_profile
    goal_profile()  # profile validation: raises on ``legacy`` or an unknown value
    from .decision_rule_profiles import a5x_decision_rules
    cfg = cfg or SelectorConfig()
    return campaign_contract.select_launches(
        evidence, candidates, sup_out, slots=None if for_reservation and a5x_decision_rules() else cfg.available_slots,
        tick_id=tick_id, fallback_reason=fallback_reason,
    )
