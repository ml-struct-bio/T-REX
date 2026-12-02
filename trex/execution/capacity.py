"""``task_context.capacity_until_next_decision``: worker GPU capacity a planning decision can fill.

Every value comes from the controller's own records: the start times of its recent planning
decisions, its worker pool and queue, and the tranche ledger's leases and attempt caps. A value
that cannot be derived from them is null.
"""
from __future__ import annotations

import statistics

#: Recent intervals between planning-decision starts whose median estimates the next one.
DECISION_CYCLE_WINDOW = 10
#: Fewer measured intervals leave the expected time (and the GPU-minute values) null.
MIN_DECISION_CYCLES = 3

MEANING = ("expected_s: median interval between the last planning-decision starts. covered_gpu_min: "
           "remaining leases or attempt caps of running and queued GPU work, each capped at expected_s. "
           "free_gpu_min: worker_gpus x expected_s minus covered_gpu_min. Leases are upper bounds, so "
           "free_gpu_min is a lower bound. Null when unknown.")


def decision_interval_s(starts) -> float | None:
    """Median of the last ``DECISION_CYCLE_WINDOW`` intervals between planning-decision starts."""
    ordered = list(starts)[-(DECISION_CYCLE_WINDOW + 1):]
    intervals = [later - earlier for earlier, later in zip(ordered, ordered[1:])]
    if len(intervals) < MIN_DECISION_CYCLES or any(value < 0 for value in intervals):
        return None
    return float(statistics.median(intervals))


def _attempt_cap_s(candidate, state) -> float | None:
    """Per-attempt GPU cap of an evaluation, canary or observation candidate; None otherwise."""
    config = candidate.config_delta or {}
    if config.get("tranche_obligation_id") or config.get("evaluator_canary_id"):
        return state["L_cap_gpu_h"] * 3600
    if config.get("observation_id"):
        from ..observations.ledger import records
        record = records(state).get(config["observation_id"])
        cap = (record or {}).get("attempt_cap_gpu_h")
        return cap * 3600 if type(cap) in (int, float) and cap > 0 else None
    return None


def remaining_s(candidate, state, *, started_at, now) -> float | None:
    """Seconds of GPU work the ledger still allows this item: its generation lease (and cap) or its
    attempt cap. ``started_at`` is None for queued work. None when the ledger names no bound."""
    if candidate is None:
        return None
    cap_s = _attempt_cap_s(candidate, state)
    if cap_s is not None:
        return max(0., cap_s - (now - started_at if started_at is not None else 0.))
    batch = state["batches"].get(candidate.candidate_id)
    cap, expiry = (batch or {}).get("cap_gpu_h"), (batch or {}).get("lease_expires_at")
    if type(cap) not in (int, float) or type(expiry) not in (int, float):
        return None
    elapsed = now - started_at if started_at is not None else 0.
    return max(0., min(expiry - now, cap * 3600 - elapsed))


def capacity_until_next_decision(*, expected_s, gpu_pool, pending, candidates, state, now) -> dict:
    """The task_context object. ``gpu_pool``: GPU worker slots; ``pending``: queued GPU candidate IDs;
    ``candidates``: candidate ID -> ActionCandidate."""
    workers = len(gpu_pool)
    idle = sum(not slot.busy for slot in gpu_pool)
    covered = free = None
    if expected_s is not None:
        items = [(slot.cand, slot.launched_at or None) for slot in gpu_pool if slot.busy]
        items += [(candidates.get(cid), None) for cid in pending]
        remaining = [remaining_s(candidate, state, started_at=started, now=now) for candidate, started in items]
        if all(value is not None for value in remaining):
            covered = sum(min(value, expected_s) for value in remaining) / 60
            free = max(0., workers * expected_s / 60 - covered)
    return {"expected_s": None if expected_s is None else round(expected_s, 1),
            "worker_gpus": workers, "idle_worker_gpus": idle,
            "covered_gpu_min": None if covered is None else round(covered, 1),
            "free_gpu_min": None if free is None else round(free, 1),
            "meaning": MEANING}
