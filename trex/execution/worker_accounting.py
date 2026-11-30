"""Durable per-launch cost attribution, shared by normal and failed parses."""
from __future__ import annotations

import hashlib
import os
import math
from types import SimpleNamespace
from dataclasses import replace

from ..identity import StorageWriteError, storage_write
from ..schemas import ResultRecord
from .cpu_workers import is_cpu
from .worker_identity import launch_key


class SettlementPending(StorageWriteError):
    """A finished worker's output or settlement was not durably recorded.

    Nothing terminal was recorded from the partial state: the slot is kept and the next
    pass (or restart recovery) parses again and settles once at the original interval."""


class CompletionMarkerPending(SettlementPending):
    """The worker leader exited while its resource watcher is finishing the process group."""


class SettlementIntegrityError(RuntimeError):
    """A finished worker's settlement was refused deterministically.

    The tranche ledger (or the worker's completion marker) rejected it. Not storage (retrying
    cannot change it) and not a parse failure: the worker stays unsettled with this typed reason,
    the error is recorded once and the controller stops, as a restart refuses it ("Cannot resume
    ... not settled in the tranche ledger"). ``error`` is the original exception."""

    def __init__(self, message: str, error: BaseException | None = None):
        super().__init__(message)
        self.error = error


def read_unless_absent(path, *, text: bool = False):
    """Read a file whose absence is a genuine outcome.

    A missing file or directory error passes through for the caller's existing meaning (an
    invalid final, no AF2 receipt, no completion marker), and so does a PermissionError (a
    failure); a transient OSError is a retryable StorageWriteError, never a terminal
    outcome. ``storage_write`` (``transient_failure``) applies this one rule."""
    with storage_write(f"read {path}"):
        return path.read_text() if text else path.read_bytes()


def dispatch_launch_key(dispatch) -> str | None:
    """Reproduce an existing worker key from complete recorded dispatch identity."""
    if (not all(isinstance(getattr(dispatch, key, None), str) and getattr(dispatch, key)
                for key in ("tick_id", "candidate_id", "output_dir"))
            or type(dispatch.worker_started_at) not in (float, int)
            or not math.isfinite(dispatch.worker_started_at)
            or type(dispatch.worker_slot) not in (int, str)):
        return None
    try:
        slot_id = int(dispatch.worker_slot)
    except (ValueError, TypeError):
        return None
    return launch_key(SimpleNamespace(tick_id=dispatch.tick_id,
        cand=SimpleNamespace(candidate_id=dispatch.candidate_id), out_dir=dispatch.output_dir,
        slot_id=slot_id, launched_at=dispatch.worker_started_at))


def slot_inflight_gpu_h(slot, now: float) -> float:
    """One launch's GPU-h spent but not yet charged to the archive.

    A worker that ended with its settlement pending stops at its recorded end
    (``final_elapsed_gpu_h``); a running one counts to ``now``."""
    if is_cpu(slot) or not slot.busy or slot.launched_at <= 0:
        return 0.0
    end = getattr(slot, "final_elapsed_gpu_h", None)
    spent = (now - slot.launched_at) / 3600.0 if end is None else end
    return max(0.0, spent - getattr(slot, "archived_elapsed_gpu_h", 0.0))


def inflight_gpu_h(slots, now: float) -> float:
    """Workers' GPU-h not yet archived; it counts toward the time since the last new SU.

    One definition for planning, control reviews, the evidence probe and the progress
    checkpoint. Callers pass the pool plus any detached finished copies still awaiting
    settlement."""
    return sum(slot_inflight_gpu_h(slot, now) for slot in slots)


def recover_cost(archive, slot) -> float:
    """Reconcile after a partial append or reconstructed slot; fail on read errors.

    An archive I/O error is a retryable StorageWriteError."""
    key = launch_key(slot)
    with storage_write("archive read result_records.jsonl"):
        records = [r for r in archive.iter_records(ResultRecord, copy_records=False)
                   if (r.bins or {}).get("worker_launch_key") == key]
    if hasattr(archive, "read_skip_counts") and any(
            name.startswith("result_records.jsonl") and count for name, count in archive.read_skip_counts().items()):
        raise ValueError("Cannot reconcile worker cost: unreadable ResultRecord rows; repair archive before resuming")
    slot.archived_result_ids.update(r.result_id for r in records)
    slot.archived_elapsed_gpu_h = max(
        slot.archived_elapsed_gpu_h, sum(float(r.bins.get('worker_cpu_wall_h', 0.))
                                       if is_cpu(slot) else r.gpu_h for r in records))
    return slot.archived_elapsed_gpu_h


def append_charged_result(archive, slot, result: ResultRecord, *, observed_at: float) -> bool:
    """Store the collection time; advance cost only after a successful append."""
    if result.result_id in slot.archived_result_ids:
        return False
    from .failure_evidence import launch_configuration
    config_bins, config_artifacts = launch_configuration(slot)
    from .refinement_recovery import checkpoint_evidence
    checkpoint_bins, checkpoint_artifacts = checkpoint_evidence(slot)
    from ..af2_protocol import selected_protocol
    result = replace(result, bins={"campaign_scoring_protocol": selected_protocol(),**(result.bins or {}), **config_bins,
                                  "worker_launch_key": launch_key(slot),
                                  "worker_observed_at": str(observed_at), **checkpoint_bins},
                     artifacts={**(result.artifacts or {}), **config_artifacts, **checkpoint_artifacts})
    # Diagnostics cannot prevent durable result/cost accounting.
    if os.environ.get("TREX_TARGET_CONTEXT") and result.exit_status == "ok" and result.artifacts.get("pdb_path"):
        try:
            from ..target_diagnostics import annotate_record
            result = annotate_record(result, archive.root / "target_diagnostics")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            result = replace(result, bins={**result.bins, "target_diagnostics_status": "failed",
                                          "target_diagnostics_error": f"{type(exc).__name__}: {exc}"[:500]})
    from .tranche_controller import active as active_tranches
    tranches = active_tranches(archive)
    if tranches is not None:
        result = tranches.annotate_result(result, slot.cand, slot.out_dir)
    elapsed_charge = result.gpu_h
    if is_cpu(slot):
        threads = slot.cand.intent_contract['proton_execution']['request']['cpu_threads']
        result = replace(result, gpu_h=0., bins={**result.bins, 'native_resource':'cpu',
            'worker_cpu_wall_h':str(elapsed_charge), 'cpu_core_h':str(elapsed_charge * threads)})
    archive.append(result)
    slot.archived_result_ids.add(result.result_id)
    # Despite its GPU-h name, this watermark measures the worker's interval (wall-hours on CPU slots).
    slot.archived_elapsed_gpu_h += elapsed_charge
    return True


def terminal_result_id(slot, elapsed_gpu_h: float, category: str) -> str:
    # Full digest survives long candidate IDs; replaying an interval is idempotent.
    interval = hashlib.sha256(repr(float(elapsed_gpu_h)).encode()).hexdigest()[:12]
    return f"worker_{category}_{launch_key(slot)}_{interval}"
