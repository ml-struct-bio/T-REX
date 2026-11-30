"""Durable worker observations used to salvage output after controller restart."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

from ..identity import transient_failure
from ..schemas import to_jsonable
from ..record_reconstruction import _reconstruct
from .worker_identity import launch_key
from .artifact_paths import WORKER_RECEIPT_NAME, artifact_directory, worker_receipt_path


def receipt_path(slot):
    progress = getattr(slot.proc, "_trex_progress_path", None)
    return worker_receipt_path(output_dir=slot.out_dir, progress_path=progress)


def observe_worker(slot, *, now: float, return_code: int | None = None):
    path = receipt_path(slot)
    if path is None or not path.parent.is_dir():
        return
    if return_code is not None and getattr(slot.proc, "_trex_resource_watch", None) is not None:
        from .resource_watch import watcher_ended_at
        ended_at = watcher_ended_at(slot)
        if ended_at is None:
            return  # Keep the last observation until the watcher finishes the process group.
        now = ended_at
    if now == slot.launched_at and return_code is None:
        from .failure_evidence import bind_launch_configuration
        try:
            bind_launch_configuration(slot)
        except OSError as exc:
            # Optional configuration evidence cannot prevent the durable worker receipt.
            print(f"[launch_configuration_binding_error] {type(exc).__name__}: {exc}", flush=True)
    data = {"schema_version": 1, "worker_launch_key": launch_key(slot),
            "candidate_id": slot.cand.candidate_id, "observed_at": now,
            "started_at": slot.launched_at, "output_dir": str(slot.out_dir),
            "elapsed_gpu_h": max(0, (now - slot.launched_at) / 3600),
            "return_code": return_code,
            "cost_scope": "observed_complete" if return_code is not None else "last_observed_lower_bound"}
    from .cpu_workers import is_cpu
    if is_cpu(slot):
        # Restart readers take the interval from elapsed_gpu_h, also for CPU slots.
        data.update(resource='cpu', elapsed_wall_h=data['elapsed_gpu_h'], charged_gpu_h=0.)
    dispatch = getattr(slot, "dispatch_record", None)
    if dispatch is not None:
        data["dispatch_record"] = to_jsonable(dispatch)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as handle:
        json.dump(data, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def observe_safely(slot, *, now, return_code=None) -> bool:
    """A failed audit write must not prevent terminating the other workers.

    False when the receipt was not written, so a caller charges nothing past
    the last durable receipt (a restart salvages from it)."""
    try:
        observe_worker(slot, now=now, return_code=return_code)
    except OSError as exc:
        print(f"[worker_receipt_error] {type(exc).__name__}: {exc}", flush=True)
        return False
    return True


def retry_dispatch_record(slot, archive):
    pending = getattr(slot, "pending_dispatch_record", None)
    if pending is None:
        return
    from ..schemas import DispatchRecord
    try:
        if not any(r.dispatch_id == pending.dispatch_id for r in archive.iter_records(DispatchRecord)):
            archive.append(pending)
        slot.pending_dispatch_record = None
    except Exception as exc:
        # The receipt retains the complete record for the next restart.
        print(f"[dispatch_archive_retry_error] {pending.dispatch_id}: {type(exc).__name__}: {exc}", flush=True)


def valid_receipt(receipt, slot):
    if not isinstance(receipt, dict) or receipt.get("worker_launch_key") != launch_key(slot):
        return False
    try:
        elapsed = float(receipt["elapsed_gpu_h"])
        started, observed = float(receipt["started_at"]), float(receipt["observed_at"])
        return (all(math.isfinite(v) for v in (elapsed, started, observed))
                and elapsed >= 0 and observed >= started and started == slot.launched_at
                and abs(elapsed - (observed - started) / 3600) < 1e-8
                and receipt.get("candidate_id") == slot.cand.candidate_id
                and receipt.get("output_dir") == str(slot.out_dir)
                and (receipt.get("return_code") is None or type(receipt["return_code"]) is int))
    except (KeyError, TypeError, ValueError):
        return False


def restore_dispatch_records(archive):
    """Recover a started audit from controller-owned launch receipts only."""
    from types import SimpleNamespace
    from ..schemas import ActionCandidate, DispatchRecord
    known = {d.dispatch_id for d in archive.iter_records(DispatchRecord)}
    candidates = {c.candidate_id for c in archive.iter_records(ActionCandidate)}
    root = archive.root.resolve()
    # Extension outputs may be nested. Dispatch identity below binds each receipt.
    for path in (root / "worker_outputs").rglob(WORKER_RECEIPT_NAME):
        try:
            if not path.resolve().is_relative_to(root) or path.stat().st_size > 65536:
                continue
            receipt = json.loads(path.read_text())
            dispatch = _reconstruct(DispatchRecord, receipt["dispatch_record"])
            if dispatch.dispatch_id in known or dispatch.candidate_id not in candidates or dispatch.status != "started":
                continue
            slot = SimpleNamespace(tick_id=dispatch.tick_id, cand=SimpleNamespace(candidate_id=dispatch.candidate_id),
                out_dir=Path(dispatch.output_dir), slot_id=int(dispatch.worker_slot), launched_at=dispatch.worker_started_at)
            expected = artifact_directory(output_dir=slot.out_dir, progress_path=dispatch.progress_path)
            if expected.resolve() != path.parent.resolve() or not valid_receipt(receipt, slot):
                continue
        except (OSError, TypeError, ValueError, KeyError) as exc:
            if transient_failure(exc):
                # Our own receipt is unreadable for now, not absent; a
                # started worker known only from it must not drop out of recovery. Fail closed.
                raise RuntimeError(f"Cannot resume: worker receipt {path} not read ({type(exc).__name__}: {exc}); "
                                   "no new workers started") from exc
            continue
        archive.append(dispatch)
        known.add(dispatch.dispatch_id)
