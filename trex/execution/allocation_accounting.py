"""Allocated GPU time across resumable scheduler allocations.

The tranche ledger retains native/evaluator busy cost independently. This owner
records allocation facts once and derives current cost without per-poll writes.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

from ..identity import digest

TERMINAL = frozenset({"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT",
                      "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE"})


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _count(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _gpu_count(tres):
    values = {}
    for entry in tres.split(","):
        key, sep, value = entry.partition("=")
        if sep and (key == "gres/gpu" or key.startswith("gres/gpu:")):
            if not value.isdecimal():
                raise ValueError("Scheduler GPU count is invalid")
            values[key] = int(value)
    # Generic and typed TRES describe the same allocation, not additive GPUs.
    count = values.get("gres/gpu")
    typed = sum(v for k, v in values.items() if k.startswith("gres/gpu:"))
    if count is None:
        count = typed
    elif typed and typed != count:
        raise ValueError("Scheduler generic and typed GPU counts disagree")
    return _count(count, "Scheduler allocated GPU count")


def _epoch(text):
    if text in {"", "Unknown", "None", "N/A", "0"}:
        return None
    return _number(float(text), "Scheduler timestamp")


def _current_environment(job_id, start):
    if str(os.environ.get("SLURM_JOB_ID", "")) != job_id:
        return None
    try:
        recorded_start = _epoch(os.environ.get("SLURM_JOB_START_TIME", ""))
        if recorded_start is None or recorded_start <= 0 or start is not None and recorded_start != start:
            return None
        raw = os.environ.get("SLURM_GPUS", "")
        if raw.isdecimal():
            count = int(raw)
        else:
            devices = os.environ.get("SLURM_JOB_GPUS", "")
            if not devices:
                return None
            seen = set()
            for item in devices.split(","):
                if re.fullmatch(r"\d+", item):
                    seen.add(int(item))
                elif re.fullmatch(r"\d+-\d+", item):
                    low, high = map(int, item.split("-"))
                    if high < low:
                        return None
                    seen.update(range(low, high + 1))
                else:
                    return None
            count = len(seen)
        return {"job_id": job_id, "start": recorded_start, "end": None,
                "allocated_gpu_count": _count(count, "Environment allocated GPU count"),
                "state": "RUNNING", "source": "current_scheduler_environment"}
    except (ValueError, TypeError):
        return None


def read_slurm(job_id, *, start=None):
    """Read one exact allocation; current-job metadata may fill scheduler lag."""
    job_id = str(job_id)
    if not re.fullmatch(r"\d+(?:_\d+)?", job_id):
        raise ValueError("A single exact Slurm allocation ID is required")
    env = dict(os.environ, SLURM_TIME_FORMAT="%s", TZ="UTC")
    try:
        result = subprocess.run(
            ["sacct", "-X", "-n", "-P", "--duplicates", "-j", job_id,
             "--format=JobIDRaw,JobID,State,Start,End,ElapsedRaw,AllocTRES"],
            capture_output=True, text=True, timeout=10, env=env)
    except (OSError, subprocess.TimeoutExpired):
        result = None
    if result is not None and result.returncode == 0:
        current = _current_environment(job_id, start)
        allocation_start = start
        if allocation_start is None and current is not None:
            allocation_start = current["start"]
        found = []
        for line in result.stdout.splitlines():
            parts = line.strip().split("|")
            if len(parts) != 7 or job_id not in parts[:2] or "." in parts[0]:
                continue
            raw_id, display, state, began, ended, elapsed, tres = parts
            began = _epoch(began)
            # Reused job IDs may include unrelated historical CPU allocations.
            if began is None or allocation_start is not None and began != allocation_start:
                continue
            if not state.strip():
                raise ValueError("Scheduler allocation state is missing")
            row = {"job_id": job_id, "start": began, "end": _epoch(ended),
                   "allocated_gpu_count": _gpu_count(tres),
                   "state": state.split()[0].rstrip("+"),
                   "source": "scheduler_receipt", "scheduler_job_id": raw_id}
            if elapsed.isdecimal():
                row["elapsed_seconds"] = int(elapsed)
            found.append(row)
        if start is None and current is not None:
            exact = [row for row in found if row["start"] == current["start"]]
            if len(exact) == 1:
                return exact[0]
            if len(exact) > 1:
                raise ValueError("Ambiguous scheduler allocation receipt")
            # Accounting may not yet contain this current allocation.
            return current
        if len(found) == 1:
            return found[0]
        if len(found) > 1:
            raise ValueError("Ambiguous scheduler allocation receipt")
    fallback = _current_environment(job_id, start)
    if fallback is not None:
        return fallback
    raise ValueError(f"No unique authoritative scheduler allocation receipt for {job_id}")


def _receipt(value, job_id, *, now=None):
    if not isinstance(value, dict) or str(value.get("job_id", "")) != job_id:
        raise ValueError("Scheduler receipt belongs to another allocation")
    row = copy.deepcopy(value)
    row["job_id"] = job_id
    row["start"] = _number(row.get("start"), "Allocation start")
    if row["start"] <= 0:
        raise ValueError("Allocation start must be positive")
    row["allocated_gpu_count"] = _count(row.get("allocated_gpu_count"), "Allocated GPU count")
    end = row.get("end")
    row["end"] = None if end is None else _number(end, "Allocation end")
    if row["end"] is not None and row["end"] < row["start"]:
        raise ValueError("Allocation end precedes start")
    state = row.get("state")
    if not isinstance(state, str) or not state.strip():
        raise ValueError("Scheduler allocation state is missing")
    row["state"] = state.split()[0].rstrip("+")
    if row["end"] is not None:
        if row["state"] not in TERMINAL:
            raise ValueError("Scheduler allocation end contradicts its active state")
        if now is not None and row["end"] > now:
            raise ValueError("Scheduler allocation end exceeds current time")
    return row



def load_entry_receipts(root):
    """Validate immutable allocation-start audit inputs before accounting them."""
    directory = Path(root) / "allocation_receipts"
    values = []
    fields = {"schema", "job_id", "start", "allocated_gpu_count", "source"}
    for path in sorted(directory.glob("*.json")):
        try:
            value = json.loads(path.read_text())
            if not isinstance(value, dict):
                raise ValueError("Receipt must be an object")
            body = {key: val for key, val in value.items() if key != "sha256"}
            if (set(value) != fields | {"sha256"} or body.get("schema") != "trex.allocation-entry"
                    or value["sha256"] != digest(body)):
                raise ValueError("Allocation receipt schema or content hash is invalid")
            job_id = body["job_id"]
            if not isinstance(job_id, str) or not re.fullmatch(r"\d+(?:_\d+)?", job_id):
                raise ValueError("Allocation receipt requires an exact scheduler ID")
            start = _number(body["start"], "Allocation receipt start")
            if start <= 0:
                raise ValueError("Allocation receipt start must be positive")
            _count(body["allocated_gpu_count"], "Allocation receipt GPU count")
            if not isinstance(body["source"], str) or not body["source"].strip():
                raise ValueError("Allocation receipt source is missing")
            expected = digest({"job_id": job_id, "start": start}) + ".json"
            if path.name != expected:
                raise ValueError("Allocation receipt filename does not match its identity")
            values.append({**body, "start": start})
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Invalid immutable allocation receipt {path.name}: {exc}") from exc
    return values


def _key(row):
    return f"{row['job_id']}@{row['start']}"


def summary(state, now=None):
    facts = state.get("allocation_accounting")
    if facts is None:
        return None
    now = time.time() if now is None else _number(now, "Current time")
    total = 0.
    provisional = False
    current = facts["current"]
    closed_at = state.get("allocation_closed_at")
    for key, row in facts["allocations"].items():
        end = row.get("end")
        if end is None:
            if key != current:
                raise ValueError("A prior allocation end is unresolved")
            if facts["status"] == "active":
                end = now if closed_at is None else closed_at
                provisional = closed_at is not None
            else:
                end = facts.get("observed_end", row["start"])
                provisional = True
        total += max(0., end - row["start"]) / 3600 * row["allocated_gpu_count"]
    count = facts["allocated_gpu_count"]
    return {"deadline": facts["deadline"], "budget_deadline": facts["budget_deadline"],
            "elapsed_wall_h": total / count,
            "budget_gpu_h": facts["budget_gpu_h"], "allocated_gpu_h": total,
            "remaining_gpu_h": max(0., facts["budget_gpu_h"] - total),
            "allocated_gpu_count": count, "worker_gpu_count": facts["worker_gpu_count"],
            "authority_revision": facts["authority_revision"],
            "status": "closed" if closed_at is not None else facts["status"],
            "paused_at": facts.get("paused_at"), "reason": facts.get("reason"),
            "current": current, "job_id": facts["allocations"][current]["job_id"],
            "provisional": provisional}


def recent_gpu_h(state, window):
    """Existing authoritative allocation intervals intersected with one evidence window."""
    from ..evidence.window import validate
    validate(window)
    facts=state.get('allocation_accounting')
    if not facts:
        return {'worker':None,'allocated':None}
    workers=_count(facts['worker_gpu_count'],'Worker GPU count')
    allocated=0.;worker=0.
    for key,row in facts['allocations'].items():
        start=_number(row['start'],'Allocation start');end=row.get('end')
        if end is None:
            if key!=facts['current'] or facts['status']!='active':
                return {'worker':None,'allocated':None}
            end=state.get('allocation_closed_at')
            end=window['end'] if end is None else end
        end=_number(end,'Allocation end')
        duration=max(0.,min(end,window['end'])-max(start,window['start']))/3600.
        allocated+=duration*_count(row['allocated_gpu_count'],'Allocated GPU count')
        worker+=duration*workers
    return {'worker':worker,'allocated':allocated}


def begin(adapter, *, max_wall_h, worker_gpu_count, allocated_gpu_count, deadline,
          now=None, reader=None, job_id=None):
    """Bind this allocation to the same approved cumulative campaign budget."""
    now = time.time() if now is None else _number(now, "Current time")
    hours = _number(max_wall_h, "Campaign hours")
    count = _count(allocated_gpu_count, "Allocated GPU count")
    workers = _count(worker_gpu_count, "Worker GPU count")
    if hours <= 0 or workers > count:
        raise ValueError("Invalid campaign allocation dimensions")
    deadline = _number(deadline, "Allocation deadline")
    job_id = str(job_id or os.environ.get("SLURM_JOB_ID", ""))
    if not job_id:
        raise ValueError("Allocation identity is required")
    def get(identity, start=None):
        value = reader(identity) if reader is not None else read_slurm(identity, start=start)
        return _receipt(value, identity, now=now)
    current = get(job_id)
    if current["allocated_gpu_count"] != count:
        raise ValueError("Scheduler allocation differs from approved GPU count")
    if current["start"] > now or current["end"] is not None or current["state"] in TERMINAL:
        raise ValueError("Current scheduler allocation is not active")
    key = _key(current)
    ledger = adapter.ledger
    before = ledger.read()
    previous = before.get("allocation_accounting")
    if before.get("allocation_closed_at") is not None:
        raise ValueError("Terminal campaign allocation cannot be reopened")
    if previous is None:
        if before.get("allocation_deadline_epoch") is not None or before.get("spent_gpu_h", 0) > 0:
            raise ValueError("Prior allocation accounting is missing; cannot assume zero allocated cost")
        facts = {"budget_gpu_h": count * hours, "allocated_gpu_count": count,
                 "worker_gpu_count": workers, "allocations": {}}
    else:
        facts = copy.deepcopy(previous)
        if (facts["budget_gpu_h"] != count * hours or facts["allocated_gpu_count"] != count
                or facts["worker_gpu_count"] != workers):
            raise ValueError("Cannot change frozen campaign allocation budget/counts")
    archive_root = getattr(getattr(adapter, "archive", None), "root", None)
    for entry in load_entry_receipts(archive_root) if archive_root is not None else ():
        if entry["allocated_gpu_count"] != count or entry["start"] > now:
            raise ValueError("Allocation entry differs from the frozen campaign allocation")
        entry_key = _key(entry)
        existing_entry = facts["allocations"].get(entry_key)
        if existing_entry is not None:
            if existing_entry["allocated_gpu_count"] != entry["allocated_gpu_count"]:
                raise ValueError("Allocation receipt contradicts recorded allocation count")
        else:
            facts["allocations"][entry_key] = {
                "job_id": entry["job_id"], "start": entry["start"], "end": None,
                "allocated_gpu_count": entry["allocated_gpu_count"], "state": "ENTRY",
                "source": "allocation_entry_receipt",
            }
    for old_key, old in list(facts["allocations"].items()):
        if old_key == key:
            continue
        if old.get("end") is None:
            reconciled = get(old["job_id"], old["start"])
            if (reconciled["start"] != old["start"]
                    or reconciled["allocated_gpu_count"] != old["allocated_gpu_count"]):
                raise ValueError("Prior scheduler allocation identity changed")
            if reconciled["end"] is None or reconciled["state"] not in TERMINAL:
                raise ValueError("Prior allocation has not ended; accounting is unresolved")
            facts["allocations"][old_key] = reconciled
    existing = facts["allocations"].get(key)
    if existing is not None and existing.get("end") is not None:
        raise ValueError("An ended allocation cannot become active again")
    if previous is not None and previous["current"] == key:
        deadline = min(deadline, previous["deadline"])
    facts["allocations"][key] = current
    facts.update(current=key, status="active", paused_at=None, reason=None, observed_end=now,
                 deadline=deadline, budget_deadline=deadline)
    interim = summary({"allocation_accounting": {**facts, "authority_revision": 0}}, now)
    facts["budget_deadline"] = now + interim["remaining_gpu_h"] / count * 3600
    facts["deadline"] = min(deadline, facts["budget_deadline"])
    def commit(state):
        if state.get("allocation_closed_at") is not None:
            raise ValueError("Terminal campaign allocation cannot be reopened")
        if state.get("allocation_accounting") != previous:
            raise ValueError("Allocation authority changed while binding")
        facts["authority_revision"] = state["revision"] + 1
        state["allocation_accounting"] = facts
        state["allocation_deadline_epoch"] = facts["deadline"]
        return summary(state, now)
    value = ledger._mutate("allocation_begin", {"job_id": job_id, "start": current["start"]}, commit)
    ledger._allocation_revision = value["authority_revision"]
    return value


def validate_authority(adapter, state=None):
    state = adapter.ledger.read() if state is None else state
    return validate_ledger_authority(adapter.ledger, state)


def validate_ledger_authority(ledger, state):
    facts = state.get("allocation_accounting")
    if facts is None:
        return True
    if state.get("allocation_closed_at") is not None:
        raise ValueError("Terminal campaign allocation cannot authorize new work")
    bound = getattr(ledger, "_allocation_revision", None)
    if facts["status"] != "active" or bound is not None and bound != facts["authority_revision"]:
        raise ValueError("Allocation authority is paused or belongs to another controller")
    return True


def context_authorized(state, ledger_revision):
    facts = state.get("allocation_accounting")
    if facts is None:
        return True
    return (state.get("allocation_closed_at") is None
            and facts["status"] == "active" and type(ledger_revision) is int
            and facts["authority_revision"] <= ledger_revision <= state["revision"])


def pause(adapter, *, reason, now=None):
    now = time.time() if now is None else _number(now, "Pause time")
    def commit(state):
        if state.get("allocation_closed_at") is not None:
            raise ValueError("Terminal campaign allocation cannot be paused")
        facts = state.get("allocation_accounting")
        if facts is None:
            raise ValueError("No allocation accounting to pause")
        bound = getattr(adapter.ledger, "_allocation_revision", None)
        if bound is not None and bound != facts["authority_revision"]:
            raise ValueError("Allocation authority belongs to another controller")
        if facts["status"] == "paused":
            return summary(state, now)
        validate_authority(adapter, state)
        facts.update(status="paused", paused_at=now, observed_end=now, reason=str(reason))
        return summary(state, now)
    return adapter.ledger._mutate("allocation_pause", {"reason": str(reason)}, commit)


def at_budget_cutoff(allocation, cleanup_reserve_s, *, interrupted=False, now=None):
    """Whether this exit consumes the approved total allocation budget."""
    now = time.time() if now is None else _number(now, "Current time")
    # True exhaustion stays terminal even when an external signal arrives.
    return (allocation["remaining_gpu_h"] <= 0
            or (not interrupted
                and allocation["deadline"] >= allocation["budget_deadline"] - 1e-6
                and now >= allocation["budget_deadline"] - cleanup_reserve_s))
