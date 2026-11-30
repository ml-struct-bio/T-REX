"""Final live-tick selection inputs and deterministic launch decisions."""

from __future__ import annotations
from ..candidate_hypotheses import candidate_hypothesis_ids

from dataclasses import dataclass
from typing import Any, Sequence

from ..schemas import ActionCandidate, EvidenceSummary, LaunchDecision, SupervisorOutput
from ..selector import SelectorConfig, select_launches


@dataclass(frozen=True)
class SelectionPhaseRequest:
    """Complete, reviewable input to the deterministic Selector."""

    evidence: EvidenceSummary
    candidates: Sequence[ActionCandidate]
    supervisor_output: SupervisorOutput
    selector_config: SelectorConfig
    tick_id: str
    fallback_reason: str | None


@dataclass(frozen=True)
class SelectionPhaseResult:
    """Launch decisions plus the exact derived inputs used by the Selector."""

    launches: tuple[LaunchDecision, ...]
    selector_debug: dict[str, Any]


def select_live_tick_launches(
    request: SelectionPhaseRequest,
) -> SelectionPhaseResult:
    """Return this tick's launch decisions and the Selector debug record."""

    launches, selector_debug = select_launches(
        request.evidence,
        list(request.candidates),
        request.supervisor_output,
        cfg=request.selector_config,
        tick_id=request.tick_id,
        fallback_reason=request.fallback_reason,
        for_reservation=True,
    )
    return SelectionPhaseResult(
        launches=tuple(launches),
        selector_debug=selector_debug,
    )


__all__ = [
    "SelectionPhaseRequest",
    "SelectionPhaseResult",
    "select_live_tick_launches",
]
