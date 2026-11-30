"""Worker completion, timeout salvage, and campaign-shutdown draining."""

from __future__ import annotations

import subprocess
import json
import os
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..campaign.runtime.timeouts import (
    complexa_refinement_extension_enabled,
    COMPLEXA_FAMILIES,
    COMPLEXA_REFINEMENT_MAX_EXTENSION_FACTOR,
    COMPLEXA_REFINEMENT_PROGRESS_WINDOW_S,
    worker_timeout_reason,
)
from ..campaign.runtime.worker import WorkerSlot
from ..identity import StorageWriteError
from .resource_watch import POLL_S
from .worker_accounting import CompletionMarkerPending, SettlementIntegrityError, SettlementPending
from .artifact_paths import artifact_directory, progress_artifact
from .worker_receipts import observe_safely as observe_worker, retry_dispatch_record
from .adaptive_progress import (
    AdaptiveTimeoutConfig, adaptive_timeout_decision, audit_timeout_decision,
    read_progress,
)


def _stop_writer_first(archive: Any) -> bool:
    """Default timeout ordering gate: always False, so a timed-out worker's
    writer is stopped before its final parse. Without an active tranche lease the
    configured goal profile is still validated (raises on an unsupported value).
    """
    from .tranche_controller import active as active_tranches
    if active_tranches(archive) is None:
        from ..campaign_profiles import goal_profile
        goal_profile()
    return False


@dataclass(frozen=True)
class WorkerSupervisionDependencies:
    """Controller-owned operations required by worker lifecycle supervision."""

    parse_worker_output: Callable[..., int]
    record_parse_failure: Callable[..., None]
    parse_incremental_output: Callable[..., int]
    resolve_hard_ceiling_seconds: Callable[[str], float]
    terminate_worker_process: Callable[[Any], None]
    # Timeout ordering gate (archive -> bool); see _stop_writer_first.
    salvage_before_stop: Callable[[Any], bool] = _stop_writer_first


@dataclass(frozen=True)
class WorkerSupervisionReport:
    """Inspectable outcome of one non-blocking worker-pool observation."""

    completed_workers: int = 0
    timed_out_workers: int = 0
    workers_with_new_results: int = 0
    archived_results: int = 0
    incremental_results: int = 0
    parse_failures: int = 0


@dataclass(frozen=True)
class WorkerDrainReport:
    """Counts for one shutdown drain. Drained workers include those checked but
    still awaiting settlement. Archived results count parser outputs, excluding
    accounting-only records written for a worker with no outputs.
    """

    drained_workers: int = 0
    timed_out_workers: int = 0
    archived_results: int = 0
    parse_failures: int = 0


def _method_family(worker_slot: WorkerSlot) -> str:
    return (
        worker_slot.cand.method_family
        if worker_slot.cand is not None
        else "?"
    )


def _target_id(target: Any) -> str | None:
    value = getattr(target, "target_id", None)
    return str(value) if value is not None else None


# Rich may put its source column between the counter and ``in`` and wrap
# the duration. Only consume complete log lines; a partial counter is not work.
_COMPLEXA_REFINED_SAMPLE = re.compile(rb"\bRefined sample +(\d+)/(\d+)(?=\s)[^\n]*\n")
_ANSI_ESCAPE = re.compile(rb"\x1b\[[0-?]*[ -/]*[@-~]")


def _complexa_refinement_progress(output_dir: Path | None) -> int | None:
    """Return the latest completed sequence-refinement sample from worker.log.

    ``None`` means no refinement marker has appeared, so ordinary Complexa
    hard-ceiling behavior remains in force.  Read only the log tail because
    this check runs repeatedly while workers are active.
    """
    if output_dir is None:
        return None
    log_path = output_dir / "worker.log"
    try:
        with log_path.open("rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(0, size - 256 * 1024))
            tail = handle.read()
    except OSError:
        return None
    counts = [int(m.group(1)) for m in _COMPLEXA_REFINED_SAMPLE.finditer(_ANSI_ESCAPE.sub(b"", tail))
              if 0 < int(m.group(1)) <= int(m.group(2))]
    return max(counts) if counts else None


def _print_settlement_pending(worker_slot, method_family, exc) -> None:
    """A storage write failed; the slot is kept, not freed or failed."""
    print(f"  [settlement_pending][gpu={worker_slot.gpu_id}] {method_family}: {exc} "
          "-- slot kept; retried next pass (or by restart recovery)", flush=True)


def _hold_settlement_error(archive, worker_slot, method_family, exc) -> None:
    """This worker's settlement was refused deterministically (SettlementIntegrityError).

    Not a parse failure and not retried: the slot keeps its identity with the typed reason
    (``settlement_error``) and the error is recorded once, in the controller-error record. The
    tranche loop then releases the GPU and stops; a restart refuses the unsettled worker."""
    cause = exc.error if exc.error is not None else exc
    worker_slot.settlement_error = f"{type(cause).__name__}: {cause}"
    print(f"  [settlement_integrity_error][gpu={worker_slot.gpu_id}] {method_family}: {exc} "
          "-- held unsettled; not a parse failure, not retried", flush=True)
    try:
        archive.record_controller_error(tick_id=worker_slot.tick_id or "worker_settlement",
                                        phase="settlement_integrity", error=exc)
    except Exception as recording_error:  # noqa: BLE001 - the slot still carries the error
        print(f"[controller_error_archive_failed] {type(recording_error).__name__}", flush=True)


def _record_failure_safely(dependencies, *args, **kwargs) -> bool:
    """Record a parse failure; False when its durable record could not be stored.

    The failure record is part of parse -> archive -> settle, so a
    storage failure keeps the slot like SettlementPending. The next pass parses again and
    records it; its dispatch and result IDs are deterministic, so a retry adds no duplicate."""
    try:
        dependencies.record_parse_failure(*args, **kwargs)
    except StorageWriteError as exc:
        print(f"[failure_archive_pending] {exc} -- slot kept; retried next pass", flush=True)
        return False
    except Exception as exc:
        print(f"[failure_archive_error] {type(exc).__name__}: {exc}", flush=True)
    return True


def _lease_timeout_reason(worker_slot: WorkerSlot, tranches, *, observed_at: float,
                          campaign_deadline: float | None) -> tuple[str | None, float]:
    """Stop reason under the tranche ledger, and the cap (seconds) it enforces.

    Scientific no-yield decisions belong to the LLM; fixed actions enforce only
    their finite lease and the scheduler allocation. Evaluation attempts use their
    fixed cap; a generation launch its committed lease (resource_watch.lease_bounds)."""
    candidate = worker_slot.cand
    # The watcher's deadline rule and reasons (one definition).
    from .resource_watch import RESOURCE_LEASE_EXPIRED, SCIENTIFIC_STOP, kill_slack_s, lease_bounds
    cap_s, lease_deadline, stop_requested = lease_bounds(tranches, worker_slot)
    administrative = campaign_deadline is not None and campaign_deadline < lease_deadline
    if administrative:
        lease_deadline = campaign_deadline
    # Terminate early enough that the worst-case termination stays inside the lease.
    reason = RESOURCE_LEASE_EXPIRED if observed_at >= lease_deadline - kill_slack_s(cap_s) else None
    if reason and administrative:
        # The campaign deadline, not the lease, ends this work.
        worker_slot.interruption_reason = f"allocation_deadline:supervision:{candidate.candidate_id}"
    elif reason and not worker_slot.interruption_reason:
        # When supervision stops it first the watcher only sees the exit; the final
        # parse still records the lease expiry (a recorded reason stays).
        worker_slot.interruption_reason = f"{RESOURCE_LEASE_EXPIRED}:supervision:{candidate.candidate_id}"
    if stop_requested:
        reason = SCIENTIFIC_STOP
        worker_slot.interruption_reason = f"{SCIENTIFIC_STOP}:{candidate.candidate_id}"
    if reason and getattr(worker_slot.proc, "_trex_termination_reason", None) is None:
        # The caller stops the worker next; the resource watcher writes this
        # reason (the slot's, in the watcher's vocabulary) into the durable completion marker,
        # so a restart still sees why the worker ended.
        worker_slot.proc._trex_termination_reason = worker_slot.interruption_reason.split(":", 1)[0]
    return reason, cap_s


def supervise_worker_slots(
    worker_slots: Sequence[WorkerSlot],
    *,
    archive: Any,
    target: Any,
    auto_chain_sequence: list[int],
    dependencies: WorkerSupervisionDependencies,
    clock: Callable[[], float] = time.time,
    campaign_deadline: float | None = None,
    adaptive_config: AdaptiveTimeoutConfig | None = None,
) -> WorkerSupervisionReport:
    """Observe busy slots once and handle completion or timeout.

    This function never plans or dispatches new candidates. Completed workers
    are parsed and freed. Running workers of an opted-in adapter may be parsed incrementally;
    timed-out workers are salvage-parsed before their process group is stopped
    only when the ``salvage_before_stop`` gate allows it (never with the
    adaptive-timeout opt-in); otherwise they are stopped before their final
    outputs are parsed.
    A failure in parsing one worker is recorded and isolated from the rest of
    the pool.
    """

    completed_workers = 0
    timed_out_workers = 0
    workers_with_new_results = 0
    archived_results = 0
    incremental_results = 0
    parse_failures = 0
    adaptive_config = adaptive_config or AdaptiveTimeoutConfig.from_environment()

    for worker_slot in worker_slots:
        if not worker_slot.busy or getattr(worker_slot, "settlement_error", ""):
            continue  # A worker the ledger refused is held, never parsed again

        retry_dispatch_record(worker_slot, archive)
        method_family = _method_family(worker_slot)
        elapsed_worker_seconds = clock() - worker_slot.launched_at
        done = worker_slot.is_done()
        # One timestamp for this pass's receipt and its incremental
        # charge below, so a crash in between never leaves the ledger ahead of the receipt.
        receipt_at = clock()
        receipt_stored = True
        try:
            if worker_slot.final_elapsed_gpu_h is None:  # A settlement retry keeps the original end
                # False when the receipt write failed; this pass then charges nothing beyond it.
                receipt_stored = observe_worker(worker_slot, now=receipt_at,
                                                return_code=worker_slot.proc.returncode if done else None) is not False
        except OSError as exc:
            receipt_stored = False
            print(f"[worker_receipt_error] {type(exc).__name__}: {exc}", flush=True)
        if done:
            completed_workers += 1
            return_code = worker_slot.proc.returncode  # type: ignore[union-attr]
            try:
                archived_result_count = dependencies.parse_worker_output(
                    worker_slot,
                    return_code=return_code,
                    archive=archive,
                    target=target,
                    auto_chain_sequence=auto_chain_sequence,
                    elapsed_gpu_hours=elapsed_worker_seconds / 3600.0,
                )
                archived_results += archived_result_count
                if archived_result_count > 0:
                    workers_with_new_results += 1
            except SettlementPending as exc:
                _print_settlement_pending(worker_slot, method_family, exc)
                continue
            except SettlementIntegrityError as exc:
                _hold_settlement_error(archive, worker_slot, method_family, exc)
                continue
            except Exception as exc:  # noqa: BLE001
                parse_failures += 1
                if not _record_failure_safely(dependencies,
                    archive,
                    worker_slot,
                    (
                        "clean-completion parse/archive error: "
                        f"{type(exc).__name__}: {exc}"
                    ),
                    target_id=_target_id(target),
                ):
                    continue
                print(
                    f"  [reap_parse_err][gpu={worker_slot.gpu_id}] "
                    f"{method_family} rc={return_code}: "
                    f"{type(exc).__name__}: {exc} — slot freed, continuing",
                    flush=True,
                )
            worker_slot.free()
            continue

        observed_at = clock()
        progress_count: int | None = None
        from ..backend_extensions import get_backend_adapter
        adapter = get_backend_adapter(method_family)
        # No incremental charge past the last durable receipt (a restart salvages
        # from it); a pass whose receipt write failed archives and charges at the next pass.
        if receipt_stored and (
            adapter is not None and adapter.incremental_parse_interval_seconds is not None
        ):
            try:
                incremental_result_count = (
                    dependencies.parse_incremental_output(
                        worker_slot,
                        archive=archive,
                        target=target,
                        auto_chain_sequence=auto_chain_sequence,
                        observed_at=receipt_at,
                    )
                )
                incremental_results += incremental_result_count
            except Exception as exc:  # noqa: BLE001
                parse_failures += 1
                print(
                    f"  [incremental_parse_err]"
                    f"[gpu={worker_slot.gpu_id}] "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )

        from .tranche_controller import active as active_tranches
        tranches = active_tranches(archive)
        if tranches is not None:
            # Under the tranche ledger the lease is the only bound on running work;
            # the family ceilings and progress extensions below are not evaluated.
            timeout_reason, timeout_ceiling_seconds = _lease_timeout_reason(
                worker_slot, tranches, observed_at=observed_at, campaign_deadline=campaign_deadline)
        else:
            if method_family in COMPLEXA_FAMILIES and complexa_refinement_extension_enabled(adaptive_config.enabled):
                # Explicit opt-in only: otherwise the Complexa hard ceiling
                # applies without refinement-progress extension.
                # Native inference outputs and the launch log live in different dirs.
                progress_path = getattr(worker_slot.proc, "_trex_progress_path", None)
                log_dir = artifact_directory(output_dir=worker_slot.out_dir, progress_path=progress_path)
                progress_count = _complexa_refinement_progress(log_dir)

            timeout_ceiling_seconds = (
                dependencies.resolve_hard_ceiling_seconds(method_family)
            )
            refinement_window = None
            if method_family in COMPLEXA_FAMILIES and adaptive_config.enabled:
                from .refinement_recovery import checkpoint_progress
                completed = checkpoint_progress(worker_slot, now=observed_at, ceiling_s=timeout_ceiling_seconds)
                if completed is not None:
                    progress_count, completed_at, refinement_window = completed
                    # Reconstruct from completion time, not the first poll after a
                    # controller restart. Duplicates cannot refresh this timestamp.
                    worker_slot.prev_yield_n = progress_count
                    worker_slot.last_yield_at = completed_at
            (
                timeout_reason,
                worker_slot.prev_yield_n,
                worker_slot.last_yield_at,
            ) = worker_timeout_reason(
                method_family,
                elapsed_slot_s=elapsed_worker_seconds,
                ceiling_s=timeout_ceiling_seconds,
                now_t=observed_at,
                progress_count=progress_count,
                prev_yield_n=worker_slot.prev_yield_n,
                last_yield_at=worker_slot.last_yield_at,
                refinement_progress_window_s=refinement_window,
                complexa_refinement_extension=complexa_refinement_extension_enabled(adaptive_config.enabled),
            )
            # Explicit operator and campaign bounds cannot be overridden by progress.
            # Resolve their final precedence before auditing an adaptive proposal.
            configured_ceiling = json.loads(os.environ.get("TREX_WORKER_TIMEOUT_S", "{}"))
            from ..tasks.control import enabled
            if enabled():
                configured_ceiling[method_family] = timeout_ceiling_seconds
            hard_stop, hard_deadline = None, None
            if method_family in configured_ceiling and elapsed_worker_seconds >= timeout_ceiling_seconds:
                hard_stop = "configured-worker-ceiling"
                hard_deadline = worker_slot.launched_at + timeout_ceiling_seconds
            if campaign_deadline is not None and observed_at >= campaign_deadline:
                hard_stop, hard_deadline = "campaign-deadline", campaign_deadline
            if adaptive_config.enabled:
                progress_path = getattr(worker_slot.proc, "_trex_progress_path", None)
                if not isinstance(progress_path, Path):
                    progress_path = (worker_slot.out_dir / "trex_progress.jsonl"
                                     if worker_slot.out_dir is not None else None)
                candidate_id = worker_slot.cand.candidate_id if worker_slot.cand else ""
                evidence = read_progress(
                    progress_path, family=method_family, candidate_id=candidate_id,
                    launched_at=worker_slot.launched_at, now=observed_at,
                    config=adaptive_config,
                    expected_protocol_id=getattr(worker_slot.proc, "_trex_progress_protocol_id", "unverified"),
                )
                from .adaptive_progress import combine_progress, result_progress
                evidence = combine_progress(evidence, result_progress(
                    archive, worker_slot, now=observed_at, config=adaptive_config))
                decision = adaptive_timeout_decision(
                    family=method_family, stock_reason=timeout_reason,
                    ceiling_s=timeout_ceiling_seconds, launched_at=worker_slot.launched_at,
                    now=observed_at, campaign_deadline=campaign_deadline,
                    config=adaptive_config, evidence=evidence,
                )
                proposed_decision = decision
                if hard_stop is not None:
                    decision = replace(decision, timeout_reason=hard_stop,
                                       reason=hard_stop, deadline=hard_deadline,
                                       extension_s=0.0)
                audit_key = repr(decision)
                decision_changed = audit_key != worker_slot.adaptive_timeout_audit_key
                if progress_path is not None and decision_changed:
                    try:
                        audit_timeout_decision(
                            progress_artifact(progress_path, "trex_timeout_decisions.jsonl"),
                            candidate_id=candidate_id, family=method_family,
                            now=observed_at, config=adaptive_config, decision=decision,
                            proposed_decision=proposed_decision,
                        )
                        worker_slot.adaptive_timeout_audit_key = audit_key
                    except (OSError, ValueError) as error:
                        if decision.reason == "finite_progress_extension":
                            decision = None
                        print(f"  [adaptive_timeout_audit_error] {type(error).__name__}: {error}", flush=True)
                if decision is not None:
                    if decision_changed and decision.reason == "finite_progress_extension" and timeout_reason:
                        print(f"  [adaptive_timeout] {method_family} finite progress; "
                              f"deadline={decision.deadline:.3f} "
                              f"extension_credit_s={decision.extension_s:.0f}", flush=True)
                    timeout_reason = decision.timeout_reason
            if hard_stop is not None:
                timeout_reason = hard_stop
        if timeout_reason is None:
            continue

        timed_out_workers += 1
        if tranches is not None:
            timeout_detail = f"lease_cap={timeout_ceiling_seconds:.0f}s"
        elif timeout_reason == "campaign-deadline":
            timeout_detail = f"campaign_deadline={campaign_deadline}"
        elif timeout_reason in {"hard-ceiling", "configured-worker-ceiling"}:
            timeout_detail = f"ceiling={timeout_ceiling_seconds}s"
        elif timeout_reason.startswith("complexa-"):
            timeout_detail = (
                f"ceiling={timeout_ceiling_seconds}s "
                f"max_extension_factor={COMPLEXA_REFINEMENT_MAX_EXTENSION_FACTOR:g} "
                f"progress_window={COMPLEXA_REFINEMENT_PROGRESS_WINDOW_S}s "
                f"refined_samples={worker_slot.prev_yield_n}"
            )
        else:
            timeout_detail = f"ceiling={timeout_ceiling_seconds}s progress={worker_slot.prev_yield_n}"
        # Salvage-parse the live worker before stopping it only when the
        # ``salvage_before_stop`` gate allows it; the adaptive-timeout opt-in, like
        # its campaign deadline, keeps stop-writer-first.
        salvage_first = (not adaptive_config.enabled
                         and getattr(dependencies, "salvage_before_stop", _stop_writer_first)(archive))
        print(
            f"  [worker_timeout][gpu={worker_slot.gpu_id}] "
            f"{method_family} killed "
            f"({timeout_reason}, elapsed={elapsed_worker_seconds:.0f}s "
            f"{timeout_detail}) -- "
            + ("salvage parse before terminate" if salvage_first
               else "stop writer then salvage final output"),
            flush=True,
        )
        if salvage_first:
            observe_worker(worker_slot, now=worker_slot.launched_at + elapsed_worker_seconds, return_code=-1)
        else:
            dependencies.terminate_worker_process(worker_slot.proc)
            elapsed_worker_seconds = clock() - worker_slot.launched_at
            observe_worker(worker_slot, now=clock(), return_code=-1)
        pending = False
        try:
            archived_result_count = dependencies.parse_worker_output(
                worker_slot,
                return_code=-1,
                archive=archive,
                target=target,
                auto_chain_sequence=auto_chain_sequence,
                elapsed_gpu_hours=elapsed_worker_seconds / 3600.0,
            )
            archived_results += archived_result_count
            if archived_result_count > 0:
                workers_with_new_results += 1
                print(
                    f"  [worker_timeout_salvaged][gpu={worker_slot.gpu_id}] "
                    f"recovered {archived_result_count} records "
                    + ("before kill" if salvage_first else "after writer exit"),
                    flush=True,
                )
        except SettlementPending as exc:
            pending = True
            _print_settlement_pending(worker_slot, method_family, exc)
        except SettlementIntegrityError as exc:
            pending = True  # held with its typed error, never freed as a parse failure
            _hold_settlement_error(archive, worker_slot, method_family, exc)
        except Exception as exc:  # noqa: BLE001
            parse_failures += 1
            pending = not _record_failure_safely(dependencies,
                archive,
                worker_slot,
                (
                    "timeout-salvage parse/archive error: "
                    f"{type(exc).__name__}: {exc}"
                ),
                target_id=_target_id(target),
            )
            print(
                f"  [worker_timeout_parse_err][gpu={worker_slot.gpu_id}] "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
        if salvage_first:
            dependencies.terminate_worker_process(worker_slot.proc)
        if not pending:
            worker_slot.free()

    return WorkerSupervisionReport(
        completed_workers=completed_workers,
        timed_out_workers=timed_out_workers,
        workers_with_new_results=workers_with_new_results,
        archived_results=archived_results,
        incremental_results=incremental_results,
        parse_failures=parse_failures,
    )


def drain_worker_slots(
    worker_slots: Sequence[WorkerSlot],
    *,
    grace_seconds_per_slot: float,
    archive: Any,
    target: Any,
    auto_chain_sequence: list[int],
    dependencies: WorkerSupervisionDependencies,
    clock: Callable[[], float] = time.time,
    campaign_deadline: float | None = None,
    settlement_deadline: float | None = None,
    operator_shutdown_reason: str = "",
) -> WorkerDrainReport:
    """Drain each worker, then settle late completion markers within the existing cleanup allowance.

    The per-slot grace and campaign deadline bound how long workers may run. Only
    accounting can use the remaining settlement time. Persistent failures stay recoverable.
    """

    drained_workers = 0
    timed_out_workers = 0
    archived_results = 0
    parse_failures = 0

    waiting_for_marker: list[tuple[WorkerSlot, int, float, str]] = []

    def settle(slot, return_code, elapsed_gpu_hours, error_prefix):
        nonlocal archived_results, parse_failures
        try:
            archived_results += dependencies.parse_worker_output(
                slot, return_code=return_code, archive=archive, target=target,
                auto_chain_sequence=auto_chain_sequence, elapsed_gpu_hours=elapsed_gpu_hours)
        except CompletionMarkerPending as exc:
            waiting_for_marker.append((slot, return_code, elapsed_gpu_hours, error_prefix))
            _print_settlement_pending(slot, _method_family(slot), exc)
            return False
        except SettlementPending as exc:
            _print_settlement_pending(slot, _method_family(slot), exc)
            return False
        except SettlementIntegrityError as exc:
            _hold_settlement_error(archive, slot, _method_family(slot), exc)
        except Exception as exc:  # noqa: BLE001
            parse_failures += 1
            detail = f"{type(exc).__name__}: {exc}"
            print(f"  [{error_prefix.replace('-', '_')}_parse_err][gpu={slot.gpu_id}] {detail}", flush=True)
            return _record_failure_safely(dependencies, archive, slot,
                f"{error_prefix} parse/archive error: {detail}", target_id=_target_id(target))
        return True

    for worker_slot in worker_slots:
        if not worker_slot.busy or getattr(worker_slot, "settlement_error", ""):
            continue  # Held (the ledger refused it), never parsed again
        drained_workers += 1
        retry_dispatch_record(worker_slot, archive)
        method_family = _method_family(worker_slot)
        wait_seconds = grace_seconds_per_slot
        if campaign_deadline is not None:
            wait_seconds = max(0.0, min(wait_seconds, campaign_deadline - clock()))
        print(
            f"  [drain][gpu={worker_slot.gpu_id}] waiting up to "
            f"{wait_seconds:.0f}s for {method_family} to finish",
            flush=True,
        )
        try:
            return_code = worker_slot.proc.wait(  # type: ignore[union-attr]
                timeout=wait_seconds
            )
        except subprocess.TimeoutExpired:
            timed_out_workers += 1
            if operator_shutdown_reason:
                worker_slot.interruption_reason = operator_shutdown_reason
            elif getattr(archive, "_sequence_tranche_controller", None) is not None:
                # Under the tranche ledger the end-of-campaign drain deadline is an
                # administrative stop (tranche_controller.active, without an import here).
                worker_slot.interruption_reason = "campaign_drain_deadline"
            reason = getattr(worker_slot, "interruption_reason", "")
            if reason and getattr(worker_slot.proc, "_trex_termination_reason", None) is None:
                # As _lease_timeout_reason, the resource watcher writes this reason (the
                # slot's, in the watcher's vocabulary) into the durable completion marker, so a restart
                # after a pending settlement still sees why the worker ended.
                worker_slot.proc._trex_termination_reason = reason.split(":", 1)[0]
            elapsed_worker_seconds = clock() - worker_slot.launched_at
            # Salvage-parse before terminating unless the ``salvage_before_stop`` gate
            # refuses it. An operator or scheduler stop stops the writer first.
            # A dependency object without the hook (the standalone shutdown-parity
            # fixture) salvage-parses first.
            salvage_hook = getattr(dependencies, "salvage_before_stop", None)
            salvage_first = not operator_shutdown_reason and (
                salvage_hook is None or bool(salvage_hook(archive)))
            print(
                f"  [drain_timeout][gpu={worker_slot.gpu_id}] " +
                ("attempt salvage parse before terminate" if salvage_first
                 else "operator stop: stop writer before final salvage" if operator_shutdown_reason
                 else "stop writer before final salvage"),
                flush=True,
            )
            if salvage_first:
                observe_worker(worker_slot, now=worker_slot.launched_at + elapsed_worker_seconds, return_code=-1)
            else:
                dependencies.terminate_worker_process(worker_slot.proc)
                elapsed_worker_seconds = clock() - worker_slot.launched_at
                observe_worker(worker_slot, now=clock(), return_code=-1)
            release = settle(worker_slot, -1, elapsed_worker_seconds / 3600.0, "drain-timeout")
            if salvage_first:
                dependencies.terminate_worker_process(worker_slot.proc)
        else:
            elapsed_worker_seconds = clock() - worker_slot.launched_at
            if worker_slot.final_elapsed_gpu_h is None:
                observe_worker(worker_slot, now=clock(), return_code=return_code)
            release = settle(worker_slot, return_code, elapsed_worker_seconds / 3600.0, "drain")
        if release:
            worker_slot.free()

    while waiting_for_marker and settlement_deadline is not None and clock() < settlement_deadline:
        pending, waiting_for_marker = waiting_for_marker, []
        for slot, code, elapsed, prefix in pending:
            watcher = slot.proc._trex_resource_watch
            if watcher.is_alive() or clock() >= settlement_deadline:
                waiting_for_marker.append((slot, code, elapsed, prefix))
            elif settle(slot, code, elapsed, prefix):
                slot.free()
        if waiting_for_marker:
            remaining = settlement_deadline - clock()
            if remaining > 0:
                watcher = waiting_for_marker[0][0].proc._trex_resource_watch
                watcher.join(timeout=min(POLL_S, remaining))

    return WorkerDrainReport(
        drained_workers=drained_workers,
        timed_out_workers=timed_out_workers,
        archived_results=archived_results,
        parse_failures=parse_failures,
    )


__all__ = [
    "WorkerDrainReport",
    "WorkerSupervisionDependencies",
    "WorkerSupervisionReport",
    "drain_worker_slots",
    "supervise_worker_slots",
]
