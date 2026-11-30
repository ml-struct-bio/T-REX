"""One allocation deadline, including startup, decision calls and cleanup."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import math
import os
import time


class CallBudgetExhausted(TimeoutError):
    """The current provider call (including its retries) used its time budget."""

    reason_code = "call_budget_exhausted"


class PlanningDeadlineReached(TimeoutError):
    """The allocation-derived deadline prohibits further planning calls."""

    reason_code = "planning_deadline_reached"


def allocation_deadline(hours: float, *, now: float | None = None) -> float:
    now = time.time() if now is None else now
    deadline = now + hours * 3600
    for key in ("TREX_ALLOCATION_DEADLINE_EPOCH", "SLURM_JOB_END_TIME"):
        raw = os.environ.get(key)
        if raw:
            value = float(raw)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid {key}")
            deadline = min(deadline, value)
    return deadline


def single_worker_gpu_cap(requested: float, *, deadline: float | None, start: float) -> float:
    """Bound a native worker's total GPU hours on its one device in this allocation."""
    if deadline is None:
        return requested
    return min(requested, max(0.0, deadline - start) / 3600.0)


def remaining_call_seconds(requested: float) -> float:
    deadline = os.environ.get("TREX_PLANNING_DEADLINE_EPOCH")
    campaign_remaining = float(deadline) - time.time() if deadline else float("inf")
    if campaign_remaining <= 0:
        raise PlanningDeadlineReached("campaign planning deadline reached; cleanup reserved")
    if requested <= 0:
        raise CallBudgetExhausted("provider call time budget exhausted; retry budget not reset")
    return min(requested, campaign_remaining)


def dispatch_open() -> bool:
    deadline = os.environ.get("TREX_PLANNING_DEADLINE_EPOCH")
    return not deadline or time.time() < float(deadline)


# Scoped to the existing decision owner, never worker settlement or CPU readout.
_PLANNING_WORK = ContextVar("trex_planning_work", default=False)


def planning_work_seconds() -> float | None:
    """Remaining planning time in this decision; None outside decision work.

    Read the existing deadline each time so an operator stop can shorten it.
    No separate timeout, reserve, or execution authority is introduced.
    """
    if not _PLANNING_WORK.get():
        return None
    return remaining_call_seconds(float("inf"))


def check_planning_work() -> None:
    planning_work_seconds()


@contextmanager
def planning_work():
    token = _PLANNING_WORK.set(True)
    try:
        check_planning_work()
        yield
        check_planning_work()
    finally:
        _PLANNING_WORK.reset(token)
