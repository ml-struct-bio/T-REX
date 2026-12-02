"""Read-only operational facts for existing native work; no admission decisions."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re

TAIL_BYTES = 65536
_RANK = re.compile(rb"^\[Rank \((\d+)/(\d+)\)\]", re.MULTILINE)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def native_progress(dispatch, *, now):
    """Only named supported telemetry, not log text or estimated completion time."""
    unknown = {"status": "unavailable", "eta_s": None}
    if dispatch.get("method_family") != "pxdesign":
        return {**unknown, "reason": "native_progress_not_supported"}
    try:
        root = Path(dispatch["output_dir"])
        launch_path = root / "launch.json"
        if launch_path.stat().st_size > TAIL_BYTES:
            return {**unknown, "reason": "launch_identity_oversize"}
        with launch_path.open("rb") as stream:
            launch = json.loads(stream.read(TAIL_BYTES + 1))
        if (not isinstance(launch, dict) or launch.get("candidate_id") != dispatch.get("candidate_id")
                or launch.get("family") != "pxdesign"):
            return {**unknown, "reason": "launch_identity_mismatch"}
        path = root / "native_pipeline.log"
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            stream.seek(max(0, before.st_size - TAIL_BYTES))
            raw = stream.read(TAIL_BYTES)
            after = os.fstat(stream.fileno())
        current = path.stat()
        if (current.st_dev, current.st_ino) != (after.st_dev, after.st_ino):
            return {**unknown, "reason": "log_replaced_during_read"}
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            return {**unknown, "reason": "log_changed_during_read"}
        started = dispatch.get("worker_started_at")
        if not _number(started) or not started <= after.st_mtime <= now:
            return {**unknown, "reason": "log_outside_launch_time"}
        # A truncated first/last line cannot assert a complete progress event.
        if before.st_size > TAIL_BYTES:
            raw = raw.partition(b"\n")[2]
        raw = raw.rpartition(b"\n")[0]
        ranks = list(_RANK.finditer(raw))
        if not ranks:
            return {**unknown, "reason": "no_supported_event_in_tail"}
        rank, total = map(int, ranks[-1].groups())
        if not 1 <= rank <= total <= 10000000:
            return {**unknown, "reason": "invalid_progress_count"}
        return {"status": "observed", "phase": "protenix_ranking",
                "last_started_item": rank, "total_items": total,
                "eta_s": None, "log_updated_at": after.st_mtime,
                "log_age_s": max(0., now - after.st_mtime),
                "source": "dispatch.output_dir/native_pipeline.log",
                "tail_sha256": hashlib.sha256(raw).hexdigest()}
    except (OSError, ValueError, TypeError, KeyError):
        return {**unknown, "reason": "native_artifact_unreadable"}


def project(batches, dispatches, *, review_batch_ids=(), now, allocation_deadline=float("inf")):
    """Size follows live work, not archive length. Pending start/ETA stay unknown."""
    from .resource_watch import kill_slack_s
    due = sorted(set(review_batch_ids))
    wanted = {bid for bid, batch in batches.items() if batch.get("dispatch_state") == "claimed"} | set(due)
    latest = {}
    for row in dispatches if wanted else ():
        bid = row.get("candidate_id")
        started = row.get("worker_started_at")
        if (bid in wanted and row.get("status") == "started" and _number(started)
                and started <= now and started > latest.get(bid, {}).get("worker_started_at", -1)):
            latest[bid] = row
    items = {}
    for bid in sorted(wanted):
        batch = batches.get(bid, {})
        dispatch = latest.get(bid, {})
        started = dispatch.get("worker_started_at")
        cap = batch.get("cap_gpu_h")
        cpu = batch.get('native_resource') == 'cpu'
        wall_cap = batch.get('cap_wall_h') if cpu else cap
        expiry = batch.get("lease_expires_at")
        row = {"method": dispatch.get("method_family"), "state": batch.get("dispatch_state", "unknown"),
               "stop_requested": bool(batch.get("stop_requested", False)),
               "started_at": started, "elapsed_s": None, "elapsed_worker_gpu_h": None,
               "cap_gpu_h": cap if _number(cap) else None,
               "termination_starts_at": None, "termination_starts_in_s": None,
               "native_progress": {"status": "unavailable", "reason": "no_matching_started_dispatch", "eta_s": None}}
        if origin := batch.get("su_repeat_origin"):
            # A controller idle fill records kind=idle_fill; SU repeats have no kind.
            name = "idle_fill_of" if origin.get("kind") == "idle_fill" else "su_repeat_of"
            row[name] = {"candidate_id": origin["source_candidate_id"],
                         "su_result_id": origin["receipt_ref"]["local_id"]}
        if cpu:
            row.update(native_resource='cpu', cpu_threads=batch.get('native_cpu_threads'),
                       cap_wall_h=wall_cap, cap_cpu_core_h=batch.get('cpu_cap_core_h'),
                       elapsed_cpu_core_h=None)
        if batch.get("dispatch_state") == "claimed" and dispatch:
            row["elapsed_s"] = now - started
            row["elapsed_worker_gpu_h"] = 0. if cpu else (now - started) / 3600
            if cpu:
                row['elapsed_cpu_core_h'] = (now - started) / 3600 * batch['native_cpu_threads']
            if _number(wall_cap) and wall_cap > 0 and _number(expiry):
                deadline = min(expiry, started + wall_cap * 3600, allocation_deadline)
                row["termination_starts_at"] = deadline - kill_slack_s(wall_cap * 3600)
                row["termination_starts_in_s"] = max(0., row["termination_starts_at"] - now)
            if row["stop_requested"]:
                row["termination_starts_at"] = now
                row["termination_starts_in_s"] = 0.
            row["native_progress"] = native_progress(dispatch, now=now)
            row["finals_so_far"] = len(batch.get("final_rows") or [])
            alert = lease_alert(row, dispatch.get("method_family"))
            if alert is not None:
                row["lease_alert"] = alert
        items[bid] = row
    return {"schema": "trex.active-work-view.v1", "observed_at": now,
            "review_due_batch_ids": due, "items": items,
            "meaning": "Operational snapshot, not a required action. Elapsed worker GPU-h is wall time for one GPU worker; CPU-native work uses zero GPU-h and reports allocated threads times wall time as CPU core-hours. These are not utilization or settled charges. Started item is not completed output; ETA is unknown. Remaining time includes watcher termination slack. finals_so_far counts finals already offered by the launch; lease_alert marks an end-only launch with no finals after half its lease."}


#: Share of the lease after which an end-only launch without finals is marked.
LEASE_ALERT_FRACTION = 0.5


def lease_alert(row, family):
    """Information for the Supervisor's review, never an action: a method that returns finals only when
    its native run ends has none after at least half of its lease, so an expiry would yield no design."""
    if row.get("finals_so_far") or row.get("stop_requested") or row.get("native_resource") == "cpu":
        return None
    cap, used = row.get("cap_gpu_h"), row.get("elapsed_worker_gpu_h")
    if not (_number(cap) and cap > 0 and _number(used)) or used < LEASE_ALERT_FRACTION * cap:
        return None
    from .campaign_runtime import output_timing, runtime_reference
    if output_timing(family) != "end_only":
        return None
    lead = ((runtime_reference(family) or {}).get("summary") or "").split(". ")[0]
    return {"kind": "end_only_without_finals", "lease_used_fraction": round(used / cap, 2),
            "reference_runtime": lead or None,
            "meaning": ("This method returns finals only when its native run ends and has none yet. If the lease "
                        "expires first, the launch is killed and its GPU-h yields no design. Options: extend this "
                        "batch (resource_increment), stop it, or let it expire.")}


def waiting_for_first_results(context, *, now):
    """True if there is no result to evaluate and live work can await its scheduled review.

    Read the full planning snapshot, before prompt packing. Incomplete telemetry
    or a lease ending before the first scheduled review keeps the Supervisor call.
    """
    subjects = context.get("subjects", {})
    if (context.get("review_scope") != "drained_tranche_planning"
            or set(subjects) != {"batches"} or context.get("input_rows") != []):
        return False
    work = context.get("active_work", {})
    items = work.get("items", {})
    batches = subjects["batches"]
    if (not isinstance(batches, list) or work.get("review_due_batch_ids")
            or {batch["local_id"] for batch in batches} != set(items)):
        return False
    for bid, row in items.items():
        lease = context.get("leases", {}).get(bid, {})
        started = row.get("started_at")
        interval = lease.get("next_review_after_s")
        end = row.get("termination_starts_at")
        if (row.get("state") != "claimed" or row.get("finals_so_far") != 0 or row.get("stop_requested")
                or row.get("lease_alert") or row.get("native_progress", {}).get("status") == "observed"
                or not all(_number(value) for value in (started, interval, end))
                or not started <= now < started + interval < end):
            return False
    return True
