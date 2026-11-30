"""Campaign-mode planning does not wait for an idle worker: one lookahead launch.

``_campaign_refill_slots`` keeps the declared count separate from the planning trigger:
the declared count is the true free-slot count whenever any worker is free, and exactly one
lookahead launch may be planned when no worker is free and nothing is queued.

The rationale comes from the scheduler intervals and controller logs of two recorded
campaigns: ``awaiting_llm`` was 92% of all idle GPU-h; every round with ``refill>0`` also had
``queued=0``, so the queue was empty exactly when a worker needed it; and a free-slot-only
rule left all-busy, empty-queue rounds (498 of 624 and 321 of 476) planning nothing.
"""
from __future__ import annotations

import inspect

from trex.controller import PLANNING_LOOKAHEAD_SLOTS, _campaign_refill_slots


def _n(free, pending, pool=4):
    return _campaign_refill_slots(pool_size=pool, free_slots=free, pending_count=pending)


def _pre_j(free, pending):
    """The free-slot-only expression `free_slots - len(pending)`, for comparison."""
    return max(0, free - pending)


#: Every `(busy, pool, queued)` round state two recorded campaigns produced,
#: counted from the `===== round ... =====` lines of their controller logs:
#: `(first campaign's rounds, second campaign's rounds)`.
LIVE_ROUND_STATES = {
    (4, 4, 0): (498, 321),
    (4, 4, 2): (46, 50),
    (4, 4, 1): (38, 48),
    (4, 4, 3): (29, 41),
    (3, 4, 0): (10, 13),
    (2, 4, 0): (2, 2),
    (0, 4, 0): (1, 1),
}


# --------------------------------------------------------------- the declared count

def test_the_declared_count_is_unchanged_whenever_a_worker_is_free():
    """With any worker free the declared count is the true free-slot count, never queue room.

    This covers every recorded `refill>0` round -- `busy=3/4 refill=1`, `busy=2/4 refill=2`
    and `busy=0/4 refill=4`.
    """
    assert _n(free=1, pending=0) == 1
    assert _n(free=2, pending=0) == 2
    assert _n(free=4, pending=0) == 4
    assert _n(free=3, pending=1) == 2
    assert _n(free=1, pending=1) == 0
    assert _n(free=2, pending=3) == 0


def test_one_lookahead_launch_when_everything_is_busy_and_nothing_is_queued():
    """With every worker busy and nothing queued, one launch is planned, so the next freed
    worker does not find an empty queue."""
    assert _n(free=0, pending=0) == PLANNING_LOOKAHEAD_SLOTS == 1


def test_lookahead_depth_is_exactly_one():
    """A queued candidate in campaign mode is never dropped for staleness, so each
    lookahead slot is a decision that will certainly run on older evidence. One is
    enough to keep the queue non-empty; a second only widens that exposure."""
    assert _n(free=0, pending=1) == 0
    assert _n(free=0, pending=2) == 0
    assert _n(free=0, pending=4) == 0


def test_an_empty_pool_never_plans():
    assert _n(free=0, pending=0, pool=0) == 0


def test_the_change_is_exactly_the_all_busy_empty_queue_state():
    """Replayed over every recorded round state, the rule differs from the free-slot-only
    expression in exactly one state: all workers busy with an empty queue, where it goes
    0 -> 1. `busy=3/4 refill=1`, `busy=2/4 refill=2` and `busy=0/4 refill=4` are unchanged.
    """
    changed = []
    for (busy, pool, queued) in sorted(LIVE_ROUND_STATES):
        free = pool - busy
        before, after = _pre_j(free, queued), _n(free, queued, pool)
        if before != after:
            changed.append((busy, pool, queued, before, after))
    assert changed == [(4, 4, 0, 0, 1)]


def test_every_round_with_refill_also_had_an_empty_queue():
    """The free-slot-only expression produces work only when a worker is already idle, never
    while every worker is busy; the current rule plans one launch in that state."""
    produced_while_busy = [
        s for s in LIVE_ROUND_STATES
        if s[0] == s[1] and _pre_j(s[1] - s[0], s[2]) > 0
    ]
    assert produced_while_busy == []
    assert _n(free=0, pending=0) > 0


# --------------------------------------------------------------- wiring and bounds

def test_the_controller_loop_uses_the_helper_for_the_campaign_branch():
    from trex import controller
    source = inspect.getsource(controller._TrancheLoop)
    assert "_campaign_refill_slots(" in source
    # No inline free-slot expression, so the trigger cannot drift from the helper.
    assert "sum(not slot.busy for slot in pool) - len(pending)" not in source


def test_the_cold_start_prefetch_pause_still_applies_before_the_first_result():
    """The worst staleness case -- planning with no result at all -- stays blocked."""
    from trex.controller import _should_pause_initial_no_evidence_prefetch
    assert _should_pause_initial_no_evidence_prefetch(
        completed_children=0, busy_count=4, pool_size=4) is True
    assert _should_pause_initial_no_evidence_prefetch(
        completed_children=1, busy_count=4, pool_size=4) is False


def test_the_model_is_told_a_launch_may_start_when_the_next_worker_frees():
    """`dispatch_slots` is still what the controller will dispatch; the lookahead is
    stated rather than hidden, because it bears on a time-critical decision."""
    from trex.execution.campaign_runtime import DECISION_INSTRUCTION
    # Nothing the prompt already said becomes untrue.
    assert "Launch at most dispatch_slots new candidates" in DECISION_INSTRUCTION
    assert ("dispatch_slots is how many launches the controller will accept now; when "
            "every worker is busy it is one lookahead launch that starts as soon as the "
            "next worker frees.") in DECISION_INSTRUCTION




def test_decision_instruction_stays_a_classified_keep_key():
    """A new key would be an unclassified-path build failure; this reuses the declared
    `task_context.decision_instruction` row instead of adding one."""
    from trex.llm import retention_policy as rp
    rule = rp.classify("task_context.decision_instruction")
    assert rule is not None and rule.disposition == rp.KEEP
