"""Keep finite leases and completion timing active during a blocking LLM call.

One daemon per native process observes completion at <=0.2-second intervals.
It never parses protein output or writes archive rows. The main controller owns
salvage/settlement, using the durable exact-launch completion marker below.
A watcher never takes the tranche ledger's lock (a generation lease is read
from the ledger file itself, TrancheLedger.lease); evaluation caps are fixed
at start, and the kill point leaves the worst-case termination time inside
the lease.
"""
from __future__ import annotations

import copy
import json
import math
import os
import threading
import time
from pathlib import Path

from ..identity import StorageWriteError, atomic_json, digest, storage_write
from .worker_accounting import SettlementPending, launch_key, read_unless_absent


def marker_path(adapter, slot):
    return adapter.archive.root / "runtime_processes" / f"{digest(launch_key(slot))}.json"


def watcher_ended_at(slot):
    """End observed by the resource watcher attached to this worker process."""
    end = getattr(slot.proc, "_trex_completed_at", None)
    return end if type(end) in (float, int) and math.isfinite(end) and end >= slot.launched_at else None


def completed_observation(adapter, slot):
    path = marker_path(adapter, slot)
    restore = False
    try:
        # One protected read, no separate stat; a transient error is a
        # retryable StorageWriteError.
        row = json.loads(read_unless_absent(path, text=True))
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
        proc = getattr(slot, "proc", None)
        if getattr(proc, "_trex_resource_watch", None) is None:
            return None
        row = getattr(proc, "_trex_completion_marker", None)
        if row is None:
            raise SettlementPending("watched worker has no measured completion yet")
        restore = True
    if (row["launch_key"] != launch_key(slot) or row["started_at"] != slot.launched_at
            or row["candidate_id"] != slot.cand.candidate_id or type(row["ended_at"]) not in (int, float)
            or not math.isfinite(row["ended_at"]) or row["ended_at"] < row["started_at"]):
        raise ValueError("Process completion marker belongs to another launch")
    if restore:
        try:
            with storage_write(f"restore worker completion {path}"):
                atomic_json(path, row)
        except StorageWriteError:
            raise
        except OSError as exc:
            raise ValueError(f"Cannot restore worker completion {path}: {exc}") from exc
    return row


def kill_slack_s(cap_s: float) -> float:
    """Seconds before lease expiry at which the watcher starts terminating.

    The slack covers the worst-case termination time (SIGTERM + SIGKILL waits),
    one poll interval and the lease read latency, so a killed worker's measured
    interval stays inside its cap. Leases shorter than twice the slack are
    killed at half their cap (the slack can then not be guaranteed)."""
    from ..backends.process_management import TERMINATION_GRACE_S
    return min(TERMINATION_GRACE_S + POLL_S + READ_SLACK_S, 0.5 * cap_s)


POLL_S = 0.2
READ_SLACK_S = 2.0
#: The reasons both kill paths (this watcher and worker supervision) record.
RESOURCE_LEASE_EXPIRED = "resource_lease_expired"
SCIENTIFIC_STOP = "scientific_stop"


def lease_bounds(adapter, slot) -> tuple[float, float, bool]:
    """``(cap_s, deadline_epoch, stop_requested)`` of a running launch: the one lease deadline rule.

    Evaluation attempts use their fixed cap, an advisory observation its attempt cap, and a
    generation launch its committed lease (TrancheLedger.lease): min(lease expiry, launch + cap)."""
    delta = slot.cand.config_delta
    if delta.get("tranche_obligation_id") or delta.get("evaluator_canary_id"):
        cap_s = adapter.config["canonical_evaluation_attempt_cap_s"]
        return cap_s, slot.launched_at + cap_s, False
    if delta.get("observation_id"):  # advisory observation attempt cap
        cap_s = adapter.observation_cap_s(slot.cand)
        return cap_s, slot.launched_at + cap_s, False
    lease = adapter.ledger.lease(slot.cand.candidate_id)
    cap_s = (lease.get('cap_wall_h') or lease["cap_gpu_h"]) * 3600
    return cap_s, min(lease["lease_expires_at"], slot.launched_at + cap_s), bool(lease.get("stop_requested"))


def _end_after_watch_failure(process) -> str | None:
    """End the worker after a watcher failure so that its completion marker is still written.

    ``terminate_process_group`` reads the same allocation deadline and can fail the same way. Then
    the leader is killed and waited for, so the marker's ``ended_at`` is taken after the process
    has ended; a time taken before it ends would under-charge GPU-h. Returns the failure text, or
    None when the terminate succeeded."""
    from ..backends.process_management import terminate_process_group
    try:
        terminate_process_group(process)
        return None
    except Exception as exc:
        failure = f"terminate_process_group: {type(exc).__name__}: {exc}"
    try:
        process.kill()
    except Exception as exc:
        failure += f"; kill: {type(exc).__name__}: {exc}"
    process.wait()
    return failure


def start(adapter, slot):
    frozen = copy.copy(slot)
    path = marker_path(adapter, frozen)
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        raise ValueError("Cannot start watcher for an already completed launch")
    # Thread completion remains valid after the mutable worker slot is freed.
    process = frozen.proc
    delta = frozen.cand.config_delta
    # Evaluation caps are static (one read at start); only a generation lease can change
    # while it runs (extend/stop). It is read from the ledger file without the
    # lock (TrancheLedger.lease), so the watcher never waits for a ledger transaction.
    generation = not (delta.get("tranche_obligation_id") or delta.get("evaluator_canary_id")
                      or delta.get("observation_id"))
    static = None if generation else lease_bounds(adapter, frozen)
    def watch():
        reason = None
        failure = None
        try:
            while process.poll() is None:
                cap_s, expiry, stop_requested = static or lease_bounds(adapter, frozen)
                if stop_requested:
                    reason = SCIENTIFIC_STOP
                allocation = float(os.environ.get("TREX_ALLOCATION_DEADLINE_EPOCH", "inf"))
                if time.time() >= min(expiry, allocation) - kill_slack_s(cap_s):
                    # The allocation (or a shutdown) ending first is an administrative stop.
                    reason = reason or ("allocation_deadline" if allocation < expiry else RESOURCE_LEASE_EXPIRED)
                if reason:
                    from ..backends.process_management import terminate_process_group
                    process._trex_termination_reason = reason
                    terminate_process_group(process)
                    break
                time.sleep(POLL_S)
        except Exception as exc:
            # Loss of resource authority must not leave unbounded compute alive.
            reason = "resource_watch_unavailable"
            failure = f"{type(exc).__name__}: {exc}"
            process._trex_termination_reason = reason
            stop_failure = _end_after_watch_failure(process)
            if stop_failure:
                failure = f"{failure}; {stop_failure}"
        ended_at = time.time()
        process._trex_completed_at = ended_at
        # When worker supervision stopped the process first, its reason.
        reason = reason or getattr(process, "_trex_termination_reason", None)
        marker = {"schema": "trex.process-completion.v1", "launch_key": launch_key(frozen),
                  "candidate_id": frozen.cand.candidate_id, "started_at": frozen.launched_at, "ended_at": ended_at,
                  "return_code": process.returncode, "termination_reason": reason, "watcher_failure": failure,
                  "timing_semantics": "controller_process_poll_observation_0.2s_resolution"}
        process._trex_completion_marker = marker
        try:
            atomic_json(path, marker)
        except OSError as exc:
            # Settlement can publish the same observation if this write did not land.
            print(f"[worker_completion_write_error] {path}: {exc}", flush=True)
        finally:
            # Notification grants no execution authority. The controller still
            # parses, settles and admits work, and polls as a fallback.
            event = getattr(adapter, "wake_event", None)
            if event is not None:
                event.set()
    thread = threading.Thread(target=watch, name=f"lease:{frozen.cand.candidate_id}", daemon=True)
    process._trex_resource_watch = thread
    thread.start()
