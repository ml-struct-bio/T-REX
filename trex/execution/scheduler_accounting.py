"""Nonoverlapping scheduler observations; worker receipts remain cost authority.

These are observed allocation/idle intervals, not a replacement for SLURM
accounting. A new controller process starts a new observation segment; downtime
is left unobserved rather than invented as worker execution or barrier idle.
Each interval carries exactly one idle cause, so overlapping causes are counted once.
A worker is idle from its process's exit time (recorded by the resource watcher),
not from the next observation, so idle during a long LLM call is not hidden.
"""
from __future__ import annotations

import json
import math
import os
import time
import uuid
from pathlib import Path

from ..identity import atomic_json, exclusive_lock

# Priority order: the first matching cause owns the whole interval. Approved
# advisory observations (``tranche_obs_*`` attempts) are observation work, not
# generation: they follow ready L and precede reserved generation members.
IDLE_CAUSES = ("startup", "evaluator_outage", "resource_unavailable", "io", "awaiting_llm",
               "ready_L_dispatch_delay", "ready_observation_dispatch_delay", "reserved_wave_capacity",
               "committed_tranche_barrier", "no_eligible_work")
ACTIVITIES = {None, "io", "awaiting_llm"}


def pending_counts(pending) -> dict:
    """Classify the controller's pending candidate IDs for idle-cause accounting.

    ``tranche_L_*`` (and evaluator canaries) are ready canonical-evaluator
    work, ``tranche_obs_*`` approved advisory observation attempts
    (observation work), everything else reserved generation members.
    """
    from .tranche_controller import CANARY_PREFIX, OBSERVATION_PREFIX
    ready_L = sum(cid.startswith(("tranche_L_", CANARY_PREFIX)) for cid in pending)
    ready_observation = sum(cid.startswith(OBSERVATION_PREFIX) for cid in pending)
    return {"ready_L": ready_L, "ready_observation": ready_observation,
            "pending_generation": len(pending) - ready_L - ready_observation}


def slot_free(slot) -> bool:
    """A worker whose process exited but is not reaped yet is idle allocation.

    Blocking LLM calls delay reaping; counting such slots busy would hide the
    idle GPU (and ready-L starvation) behind ``awaiting_llm``."""
    if not slot.busy:
        return True
    proc = getattr(slot, "proc", None)
    poll = getattr(proc, "poll", None)
    try:
        return callable(poll) and poll() is not None
    except Exception:  # noqa: BLE001 - accounting only
        return False


def _slot_snapshot(slot, *, now: float) -> dict:
    """Worker state at an observation; the process object identifies its launch."""
    busy = bool(getattr(slot, "busy", False))
    proc = getattr(slot, "proc", None) if busy else None
    launched = getattr(slot, "launched_at", None) if busy else None
    return {"busy": busy, "proc": proc, "ended_at": _exit_time(proc, now=now),
            "launched_at": float(launched) if isinstance(launched, (int, float)) and launched > 0 else None}


def _exit_time(proc, *, now: float) -> float | None:
    """When a launch's process ended: the watcher's timestamp, ``now`` if it ended at
    an unknown time, None while it runs (or when no process is attached)."""
    if proc is None:
        return None
    try:
        if proc.poll() is None:
            return None
    except Exception:  # noqa: BLE001 - accounting only
        return None
    ended = getattr(proc, "_trex_completed_at", None)
    return float(ended) if isinstance(ended, (int, float)) and math.isfinite(ended) else now


def _idle_seconds(previous: dict, current: dict, start: float, end: float) -> float:
    """Idle seconds of one worker in [start, end].

    A worker becomes idle when its process exits (the resource watcher's exit time),
    not when the controller next reaps it, and stops being idle when its next launch
    starts. Without process timing a worker counts as busy until it is observed free
    (interval-start accounting)."""
    if not previous["busy"] or previous["ended_at"] is not None:
        free_from = start  # free, or exited but not reaped, at the previous observation
    else:
        ended = _exit_time(previous["proc"], now=end)
        free_from = None if ended is None else min(max(ended, start), end)
    proc = current["proc"]
    if not (current["busy"] and proc is not None and proc is not previous["proc"]):
        return 0. if free_from is None else end - free_from
    launched = current["launched_at"]
    launched = end if launched is None else min(max(launched, start), end)
    idle = 0. if free_from is None else max(0., launched - free_from)
    ended = _exit_time(proc, now=end)
    return idle + (0. if ended is None else end - min(max(ended, launched), end))


def idle_cause(*, free, barrier, ready_L, pending_generation, activity, ready_observation=0):
    if not free:
        return None
    if barrier.get("evaluator_health") != "healthy":
        return "evaluator_outage"
    if barrier.get("resource_violation"):
        return "resource_unavailable"
    if activity in {"io", "awaiting_llm"}:
        return activity
    if ready_L:
        return "ready_L_dispatch_delay"
    if ready_observation:
        return "ready_observation_dispatch_delay"
    if pending_generation:
        return "reserved_wave_capacity"
    # `blocks_planning` is safety-only, so this cause means a real hold
    # (unquarantined incomplete L, a blocking observation contract, an
    # unacknowledged lease overrun). A launch still running on another worker, its
    # open round or its active L is not attributed here: a free worker is a
    # planning trigger, so that idle time is `awaiting_llm` or `no_eligible_work`.
    if barrier.get("blocks_planning"):
        return "committed_tranche_barrier"
    return "no_eligible_work"


RECENT_INTERVALS = 64
INTERVAL_LOG = "scheduler_intervals.jsonl"


def _validate_saved_observations(state) -> None:
    if (not isinstance(state, dict) or state.get("schema") != "trex.scheduler-observations.v2"
            or state.get("interval_log") != INTERVAL_LOG or "legacy_intervals" in state):
        raise ValueError("Unsupported saved scheduler observation format")


def read_observations(root: Path) -> dict:
    """Current summary plus complete intervals from the append-only log."""
    path = Path(root) / "scheduler_observations.json"
    state = json.loads(path.read_text()) if path.exists() else {}
    if path.exists():
        _validate_saved_observations(state)
    log = Path(root) / INTERVAL_LOG
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []
    return {**state, "all_intervals": rows}


class SchedulerMeter:
    """Bounded, crash-tolerant scheduler observations.

    Each closed interval is appended to ``scheduler_intervals.jsonl`` (never
    rewritten); the summary JSON keeps totals and only the most recent
    ``RECENT_INTERVALS`` intervals. A wall-clock step back or an allocation
    size change starts a new observation segment (recorded, nothing charged)
    instead of raising out of the controller loop.
    """

    def __init__(self, root: Path, *, started_at: float | None = None):
        self.root = Path(root)
        self.path = self.root / "scheduler_observations.json"
        self.log_path = self.root / INTERVAL_LOG
        self.segment = str(uuid.uuid4())
        # Controller startup (qualification, recovery, salvage) before the first
        # observation is idle allocation with an explicit cause, not unobserved.
        self.previous = None if started_at is None else {
            "time": float(started_at), "gpu_count": None, "free_count": None, "idle_cause": "startup",
            "ready_L": 0, "ready_observation": 0, "pending_generation": 0, "queue": {}, "activity": "startup",
            "finished_unreaped": 0}

    def _load(self):
        if not self.path.exists():
            return {"schema": "trex.scheduler-observations.v2", "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                    "allocated_observed_gpu_h": 0., "idle_by_cause_gpu_h": {}, "intervals": [],
                    "interval_log": INTERVAL_LOG, "intervals_logged": 0, "segment_breaks": [],
                    "max_oldest_L_ready_age_s": None,
                    "scope": "sampled_controller_segments; reconcile with scheduler allocation receipt"}
        state = json.loads(self.path.read_text())
        _validate_saved_observations(state)
        return state

    def _append(self, rows):
        if not rows:
            return
        with self.log_path.open("a") as handle:
            handle.write("".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows))
            handle.flush()
            os.fsync(handle.fileno())

    def observe(self, slots, *, barrier: dict, ready_L: int, pending_generation: int, now=None,
                queue: dict | None = None, activity: str | None = None, ready_observation: int = 0,
                decision_phase: str | None = None):
        now = time.time() if now is None else float(now)
        from .cpu_workers import gpu_slots
        slots = gpu_slots(slots)
        if not math.isfinite(now):
            raise ValueError("Invalid scheduler timestamp")
        if activity not in ACTIVITIES:
            raise ValueError("Unknown scheduler activity")
        from ..decision_phase import PHASES
        if decision_phase is not None and (activity != "awaiting_llm" or decision_phase not in PHASES):
            raise ValueError("Unknown decision phase")
        idle_slots = [slot for slot in slots if slot_free(slot)]
        free = len(idle_slots)
        unreaped = sum(1 for slot in idle_slots if slot.busy)
        queue = dict(queue or {})
        # The cause any idle arising before the next observation is charged to: a
        # worker may finish while the controller waits, so it is evaluated as
        # if a worker were free even when none is free right now.
        cause = idle_cause(free=1 if slots else 0, barrier=barrier, ready_L=ready_L,
                           pending_generation=pending_generation, activity=activity,
                           ready_observation=ready_observation)
        current = {"time": now, "gpu_count": len(slots), "free_count": free, "idle_cause": cause,
                   "ready_L": ready_L, "ready_observation": ready_observation, "finished_unreaped": unreaped,
                   "pending_generation": pending_generation, "queue": queue, "activity": activity,
                   "slots": [_slot_snapshot(slot, now=now) for slot in slots],
                   **({"decision_phase": decision_phase} if decision_phase is not None else {})}
        previous, self.previous = self.previous, current
        if previous is None:
            return
        if previous["gpu_count"] is None:  # startup: no worker was dispatched yet
            previous = {**previous, "gpu_count": len(slots), "free_count": len(slots)}
        with exclusive_lock(self.path.with_suffix(".lock")):
            state = self._load()
            if now < previous["time"] or current["gpu_count"] != previous["gpu_count"]:
                reason = "clock_step_back" if now < previous["time"] else "allocation_size_changed"
                state["segment_breaks"] = (state.get("segment_breaks", []) + [
                    {"segment": self.segment, "reason": reason, "previous_time": previous["time"], "time": now,
                     "previous_gpu_count": previous["gpu_count"], "gpu_count": current["gpu_count"]}])[-32:]
                self.segment = str(uuid.uuid4())
                atomic_json(self.path, state)
                return
            interval_h = (now - previous["time"]) / 3600
            allocated = interval_h * previous["gpu_count"]
            if previous.get("slots") is not None:
                idle = sum(_idle_seconds(p, c, previous["time"], now)
                           for p, c in zip(previous["slots"], current["slots"])) / 3600
            else:  # controller startup: every worker is idle until its first launch
                idle = interval_h * previous["free_count"]
            state["allocated_observed_gpu_h"] += allocated
            reasons = state["idle_by_cause_gpu_h"]
            if previous["idle_cause"] is not None and idle:
                reasons[previous["idle_cause"]] = reasons.get(previous["idle_cause"], 0.) + idle
                phase = previous.get("decision_phase")
                if previous["idle_cause"] == "awaiting_llm" and phase is not None:
                    # Split of awaiting_llm idle by decision phase (accounting only).
                    by_phase = state.setdefault("awaiting_llm_idle_by_phase_gpu_h", {})
                    by_phase[phase] = by_phase.get(phase, 0.) + idle
            pq = previous.get("queue") or {}
            interval = {"segment": self.segment, "start": previous["time"], "end": now,
                        "allocated_gpu_h": allocated, "idle_gpu_h": idle,
                        "idle_cause": previous["idle_cause"] if idle else None,
                        "activity": previous.get("activity"), "ready_L": previous["ready_L"],
                        "ready_observation": previous.get("ready_observation", 0),
                        "finished_unreaped": previous.get("finished_unreaped", 0),
                        "pending_generation": previous["pending_generation"],
                        "L_ready": pq.get("ready"), "L_running": pq.get("running"), "L_held": pq.get("held"),
                        "oldest_L_ready_age_s": pq.get("oldest_ready_age_s"),
                        **({"decision_phase": previous["decision_phase"]}
                           if previous.get("decision_phase") is not None and idle else {})}
            self._append([interval])
            state["intervals"] = (state.get("intervals", []) + [interval])[-RECENT_INTERVALS:]
            state["intervals_logged"] = state.get("intervals_logged", 0) + 1
            age = interval["oldest_L_ready_age_s"]
            if age is not None:
                prior = state.get("max_oldest_L_ready_age_s")
                state["max_oldest_L_ready_age_s"] = age if prior is None else max(prior, age)
            state["latest_queue"] = queue
            barrier_idle = reasons.get("committed_tranche_barrier", 0.)
            state["barrier_idle_gpu_h"] = barrier_idle
            state["barrier_idle_fraction_of_observed_allocation"] = (
                barrier_idle/state["allocated_observed_gpu_h"] if state["allocated_observed_gpu_h"] else None)
            state["idle_cause_order"] = list(IDLE_CAUSES)
            atomic_json(self.path, state)
