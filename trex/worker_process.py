"""One capture/read boundary for current dispatch process identity."""
from __future__ import annotations

from collections.abc import Mapping
import os
import socket

from .schemas import WorkerProcessIdentity


def capture(process, *, process_start_ticks):
    """Capture one actual start; retain host/allocation if PID capture fails."""
    error = ""
    pid, ticks = None, None
    try:
        value = getattr(process, "pid", None)
        pid = int(value) if value is not None else None
        ticks = process_start_ticks(pid)
    except (OSError, TypeError, ValueError) as exc:
        error = f"; process identity unavailable: {type(exc).__name__}: {exc}"
    return WorkerProcessIdentity(pid=pid, start_ticks=ticks,
        host=socket.gethostname(), slurm_job_id=os.environ.get("SLURM_JOB_ID") or None), error


def _value(record, key):
    if isinstance(record, Mapping):
        return record.get(key)
    return getattr(record, key, None) if record is not None else None


def view(record):
    """Read current nested process identity; isolated process-group ID equals PID."""
    if isinstance(record, Mapping) and "worker_process" not in record:
        raise ValueError("Dispatch record has no worker_process field")
    identity = _value(record, "worker_process")
    if isinstance(identity, Mapping):
        WorkerProcessIdentity(**identity)
    elif identity is not None and not isinstance(identity, WorkerProcessIdentity):
        raise TypeError("worker_process must be an identity object or null")
    pid = _value(identity, "pid")
    return {"pid": pid, "pgid": pid, "start_ticks": _value(identity, "start_ticks"),
            "host": _value(identity, "host"), "slurm_job_id": _value(identity, "slurm_job_id")}
