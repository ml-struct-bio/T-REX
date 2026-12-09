"""Worker timeout policy, separate from process management and parsing."""

from __future__ import annotations

import os


# Runtime reference values; enforced ceilings and watchdog settings are below.
FAMILY_TIMEOUT_S: dict[str, int] = {
    "complexa_beam": 1800,
    "complexa_best_of_n": 1800,
    "complexa_fk_steering": 1800,
    "complexa_mcts": 3600,
    "structure_refilter": 900,
    "proteinmpnn_redesign": 300,
    "solublempnn_redesign": 300,
}

# Generous hang backstops.
HARD_CEILING_S: dict[str, int] = {
    "complexa_mcts": 9000,
    "complexa_beam": 5400,
    "complexa_best_of_n": 5400,
    "complexa_fk_steering": 5400,
    "structure_refilter": 2160,
    "proteinmpnn_redesign": 900,
    "solublempnn_redesign": 900,
}
DEFAULT_HARD_CEILING_S = 7200

# Sequence-hallucination refinement is serial and can still be making useful
# progress when a Complexa launch reaches its ordinary hang backstop.  Permit a
# bounded extension only while completed-refinement markers keep advancing.
# This extension is an explicit opt-in (enabled together with
# execution.adaptive_timeout, or TREX_COMPLEXA_REFINEMENT_EXTENSION=1);
# by default the hard ceilings above apply. Sequence-tranche campaign runs
# are lease-based.
COMPLEXA_REFINEMENT_PROGRESS_WINDOW_S = 1800
COMPLEXA_REFINEMENT_MAX_EXTENSION_FACTOR = 2.0
COMPLEXA_FAMILIES = frozenset({
    "complexa_beam",
    "complexa_best_of_n",
    "complexa_fk_steering",
    "complexa_mcts",
})

def complexa_refinement_extension_enabled(adaptive_timeout_enabled: bool = False) -> bool:
    """Explicit opt-in for the bounded Complexa refinement extension."""
    return bool(adaptive_timeout_enabled) or os.environ.get(
        "TREX_COMPLEXA_REFINEMENT_EXTENSION", "0").strip() == "1"


def worker_timeout_reason(
    family: str,
    *,
    elapsed_slot_s: float,
    ceiling_s: float,
    now_t: float,
    progress_count: int | None = None,
    prev_yield_n: int = -1,
    last_yield_at: float = 0.0,
    refinement_progress_window_s: float | None = None,
    complexa_refinement_extension: bool = False,
) -> tuple[str | None, int, float]:
    """Return a timeout reason and updated refinement-progress state.

    Complexa families use the hard ceiling unless the explicit
    refinement extension is enabled.
    """

    if family in COMPLEXA_FAMILIES and progress_count is not None and complexa_refinement_extension:
        progress_n = max(0, int(progress_count))
        if prev_yield_n < 0:
            prev_yield_n = progress_n
            if progress_n > 0:
                last_yield_at = now_t
        elif progress_n > prev_yield_n:
            prev_yield_n = progress_n
            last_yield_at = now_t

        if elapsed_slot_s <= ceiling_s:
            return None, prev_yield_n, last_yield_at
        if elapsed_slot_s > ceiling_s * COMPLEXA_REFINEMENT_MAX_EXTENSION_FACTOR:
            return "complexa-refinement-max-extension", prev_yield_n, last_yield_at
        if (
            progress_n > 0
            and last_yield_at > 0
            and (now_t - last_yield_at) <= (refinement_progress_window_s
                if refinement_progress_window_s is not None else COMPLEXA_REFINEMENT_PROGRESS_WINDOW_S)
        ):
            return None, prev_yield_n, last_yield_at
        return "complexa-no-refinement-progress", prev_yield_n, last_yield_at

    if elapsed_slot_s > ceiling_s:
        return "hard-ceiling", prev_yield_n, last_yield_at
    return None, prev_yield_n, last_yield_at
