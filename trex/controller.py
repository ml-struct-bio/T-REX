"""Run an asynchronous design campaign for one target.

Planner and Supervisor use the LLM endpoint; worker GPUs execute generation,
redesign, and AF2 evaluation jobs. Deterministic code summarizes results,
constructs and validates candidates, maintains the queue, and records actual
worker starts and failures in DispatchRecord entries. The campaign advisory
guard is deterministic.

This is the live runner.
"""

from __future__ import annotations
from .output_identity import structure_file
from .candidate_execution import runtime_bucket_for


import collections
import fcntl
import hashlib
import json
import math
import os
import shlex
import signal
import shutil
import socket
import subprocess
import time
from dataclasses import replace as dc_replace
from functools import partial
from pathlib import Path
from typing import Any

from .archive import Archive
from .dispatch_outcomes import is_dispatch_deferred
from .backend_extensions import (
    BackendLaunchContext,
    get_backend_adapter,
    validate_backend_command,
)
from .backends.af2 import prepare_af2_refilter_launch
from .execution.tranche_controller import active as active_tranches
from .backends.complexa import (
    build_complexa_overrides,
    build_complexa_shell_command,
)
from .backends.proteinmpnn import prepare_proteinmpnn_launch
from .backends.process_management import (
    isolated_subprocess_environment as _isolated_env_for_subprocess,
    popen_kwargs as _popen_kwargs,
    terminate_process_group as _terminate_process_group,
)
from .campaign.runtime import (
    ControllerLoopConfig,
    DEFAULT_HARD_CEILING_S as _DEFAULT_HARD_CEILING_S,
    HARD_CEILING_S,
    RuntimePaths,
    WorkerSlot as _WorkerSlot,
    resolve_environment_path as _env_path,
)
from .campaign.controller_args import parse_controller_args
from .execution.deadline import allocation_deadline, dispatch_open
from .native.gpu import physical_gpu as _physical_gpu
from .execution.adaptive_progress import AdaptiveTimeoutConfig
from .execution.worker_accounting import (CompletionMarkerPending, SettlementIntegrityError, SettlementPending, inflight_gpu_h as _inflight_gpu_h,
                                          launch_key, read_unless_absent, recover_cost,
                                          append_charged_result, terminal_result_id)
from .identity import StorageWriteError, storage_write, transient_failure, archive_uuid
from .candidate_comparisons import result_ref
from .execution.failure_evidence import classify_worker_failure
from .execution.dispatch import (
    DispatchQueueDependencies,
    MAX_DISPATCH_RETRIES as _MAX_DISPATCH_RETRIES,
    PermanentDispatchSkip,
    dispatch_pending_to_free_slots,
)
from .execution.progress_checkpoint import (
    ProgressCheckpointDependencies,
    ProgressCheckpointRequest,
    build_cheap_checkpoint_evidence as _cheap_checkpoint_evidence,
    read_controller_checkpoint as _read_controller_checkpoint,
    refresh_progress_checkpoint,
    resolve_charged_gpu_count as _checkpoint_charged_gpu_count,
    write_controller_checkpoint as _write_controller_checkpoint,
    write_stop_checkpoint as _write_stop_checkpoint,
)
from .execution.result_processing import (
    OutputParserRegistry,
    WorkerOutputRequest,
    create_synthetic_result_record,
    process_worker_output,
    synthetic_result_exit_status as _synthetic_exit_status,
)
from .execution.worker_supervision import (
    WorkerSupervisionDependencies,
    drain_worker_slots,
    supervise_worker_slots,
)
from .live_tick import (
    LiveTickConfig,
    _index_actions_by_spawned_result,
    run_live_tick,
)
from .output_parsers.af2_refilter import parse_af2_refilter_output
from .output_parsers.complexa import parse_complexa_output
from .output_parsers.proteinmpnn import parse_proteinmpnn_output
from .refilter_roles import (
    CANONICAL_SCORE_CONVERSION,
    infer_refilter_role,
    is_canonical_score_conversion,
)
from .worker_process import view as worker_process_view
from .schemas import launch_status_is_selected
from .schemas import (
    ActionCandidate,
    DispatchRecord,
    EvidenceSummary,
    LaunchDecision,
    ResultRecord,
    TargetConstraint,
)


_REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_PATHS = RuntimePaths.from_environment(default_repo_root=_REPO_ROOT)


# Set once in main() from --target-pdb. The target chain is COPIED VERBATIM
# into output structures. Production dispatch verifies all target subunit
# sequences against this reference, independently of output chain labels.
# The residue count serves helper callers that resolve chains by count.
TARGET_PDB_PATH: Path | None = None
TARGET_RES_COUNT: int | None = None
TARGET_CHAIN_IDS: tuple[str, ...] = ()


# Mix the campaign seed into supported backend seeds to distinguish repeated campaigns
# with identical candidate settings.
RUN_SEED: int = 0


def _resolve_parent_artifact(
    archive: Archive,
    cand: ActionCandidate,
    *,
    metric: str = "pLDDT",
    prefer_high: bool = True,
) -> tuple[Path, str] | None:
    """Resolve the candidate parent, or the highest-pLDDT usable result when no parent is
    specified.

    Return (PDB path, result ID), converting CIF when necessary, or None if no usable
    parent exists.
    """

    if (cand.intent_contract.get("card_profile") == "hypothesis_cards"
            or "execution_parent_ref" in cand.intent_contract):
        from .execution.campaign_runtime import validate_parent
        adapter = active_tranches(archive)
        if adapter is None:
            raise ValueError("Campaign execution requires the active tranche controller")
        return validate_parent(adapter, cand)

    def _pdb_of(r: ResultRecord) -> Path | None:
        path = structure_file(r.artifacts or {})
        if path is not None and path.suffix.lower() == ".cif":
            return _cif_to_pdb(path)
        return path

    if cand.parent_result_id:
        for r in archive.iter_records(ResultRecord):
            if r.result_id == cand.parent_result_id:
                pdb = _pdb_of(r)
                if pdb is not None:
                    return (pdb, r.result_id)
                print(
                    f"  [SKIP] parent_result_id={cand.parent_result_id} "
                    "found but has no usable structure artifact; refusing "
                    "best-PDB fallback for explicit parent",
                    flush=True,
                )
                return None
        print(
            f"  [SKIP] parent_result_id={cand.parent_result_id} not found; "
            "refusing best-PDB fallback for explicit parent",
            flush=True,
        )
        return None

    best: tuple[float, Path, str] | None = None
    for r in archive.iter_records(ResultRecord):
        v = (r.metrics or {}).get(metric)
        if v is None:
            continue
        pdb = _pdb_of(r)
        if pdb is None:
            continue
        v = float(v)
        if (
            best is None
            or (prefer_high and v > best[0])
            or (not prefer_high and v < best[0])
        ):
            best = (v, pdb, r.result_id)
    return (best[1], best[2]) if best is not None else None


# Native launch construction lives in trex.native.launch (bound by method
# qualification receipts). These wrappers keep the controller's names and inject
# the campaign state that the native functions take explicitly.
from .native import launch as _native_launch  # noqa: E402
from .native.launch import (  # noqa: E402,F401
    SEQUENCE_ONLY_FAMILIES,
    _cif_to_pdb,
    _csv_chains,
    _exec_extension_async,
    _first_free_chain_id,
    _pdb_chain_ids,
    _pdb_residues_per_chain,
    sequence_only_launch_target,
)


def _exec_af2_refilter_async(cand, out_dir, parent_pdb, target_chain, binder_chain, gpu_id,
                             runtime_paths=None, metric_reference_pdb=None):
    return _native_launch._exec_af2_refilter_async(
        cand, out_dir, parent_pdb, target_chain, binder_chain, gpu_id,
        runtime_paths=runtime_paths or RUNTIME_PATHS, campaign_seed=RUN_SEED,
        metric_reference_pdb=metric_reference_pdb)


def _exec_proteinmpnn_async(cand, out_dir, parent_pdb, gpu_id, binder_chain="B", runtime_paths=None):
    return _native_launch._exec_proteinmpnn_async(
        cand, out_dir, parent_pdb, gpu_id, binder_chain,
        runtime_paths=runtime_paths or RUNTIME_PATHS, campaign_seed=RUN_SEED)


def _exec_complexa_async(cand, out_dir, target_id, run_name, gpu_id, runtime_paths=None, output_namespace=None):
    return _native_launch._exec_complexa_async(
        cand, out_dir, target_id, run_name, gpu_id,
        runtime_paths=runtime_paths or RUNTIME_PATHS, campaign_seed=RUN_SEED, output_namespace=output_namespace)


def _resolve_pdb_chains(pdb_path, *, target_default="A", binder_default="B", target_res_count=None,
                        target_chain_ids=None, target_pdb=None):
    return _native_launch._resolve_pdb_chains(
        pdb_path, target_default=target_default, binder_default=binder_default,
        target_res_count=target_res_count if target_res_count is not None else TARGET_RES_COUNT,
        target_chain_ids=target_chain_ids or TARGET_CHAIN_IDS, target_pdb=target_pdb)


# Controller main loop
# -----------------------------------------------------------------------------


from .length_policy import LENGTHS_PER_TARGET  # noqa: E402  (per-target binder length ranges)


def _current_work_snapshot(pool, pending, candidates):
    from .work_records import capture
    return capture(pool, pending, candidates)


def _high_cost_dispatch_defer_reason(
    pool, cand: ActionCandidate, archive
) -> str | None:
    tranches = active_tranches(archive)
    if tranches is not None:
        return tranches.defer_reason(pool, cand)
    return None


def _dispatch_candidate_to_gpu(
    cand, *, gpu_id, archive, target, target_pdb, round_id, archive_root, runtime_paths=None,
):
    from .tasks.control import enabled
    launch = lambda: _dispatch_candidate_unchecked(cand, gpu_id=gpu_id, archive=archive,
        target=target, target_pdb=target_pdb, round_id=round_id, archive_root=archive_root, runtime_paths=runtime_paths)
    if active_tranches(archive) is not None:
        return active_tranches(archive).guarded_dispatch(cand, launch)
    if enabled():
        from .tasks.runtime import guarded_dispatch
        return guarded_dispatch(cand, archive, target, target_pdb, launch)
    return launch()


def _dispatch_candidate_unchecked(
    cand: "ActionCandidate",
    *,
    gpu_id: str,
    archive: "Archive",
    target: "TargetConstraint",
    target_pdb: str,
    round_id: int,
    archive_root: Path,
    runtime_paths: RuntimePaths | None = None,
) -> tuple[object, Path, str, str, str, str] | None:
    """Family-aware worker dispatch for one candidate.

    Returns (proc, out_dir, parent_pdb_str, parent_result_id, target_chains_csv, binder_chain) on
    successful Popen, or None when the family is unknown / parent PDB
    missing / executor unavailable. The event-driven main loop calls it
    once per free slot.
    """
    paths = runtime_paths or RUNTIME_PATHS
    worker_out = archive_root / (
        f"worker_outputs/r{round_id:03d}_{cand.method_family}_{cand.candidate_id}"
    )
    lengths = LENGTHS_PER_TARGET.get(target.target_id, (80, 150))
    from .campaign_profiles import goal_profile
    goal_profile()  # profile validation: raises on an unsupported value
    # Length policy: each generator launch makes an explicit, recorded request
    # (native ∩ qualified ∩ campaign domains). A campaign target without its
    # own entry uses the search domain [80, 150], recorded in
    # trex_length_request.json (`d28_search_domain`), never a hidden default.
    # Non-generators keep parent lengths.
    from .length_policy import LengthPolicyError, dispatch_request
    try:
        length_request = dispatch_request(
            cand, target_id=target.target_id, table=LENGTHS_PER_TARGET,
            tranche_config=getattr(active_tranches(archive), "config", None),
            complexa_repo=getattr(paths, "complexa_repo", None))
    except LengthPolicyError as exc:
        raise PermanentDispatchSkip(f"length_policy: {exc}") from exc
    if length_request is not None:
        lengths = length_request.requested
        length_request.write(worker_out)
    parent_pdb_str = ""
    parent_result_id = ""
    target_chains_csv = _csv_chains(tuple(target.chain_ids))
    binder_chain = ""

    if cand.method_family.startswith("complexa_"):
        cid_safe = cand.candidate_id.replace("/", "_")
        run_name = f"tick{round_id:03d}_{cid_safe}"
        namespace_material = (
            f"{Path(archive_root).resolve()}|{os.getpid()}|{time.time_ns()}"
        )
        output_namespace = hashlib.sha256(namespace_material.encode()).hexdigest()[:12]
        proc, out_dir = _exec_complexa_async(
            cand,
            worker_out,
            target.target_id,
            run_name,
            gpu_id=gpu_id,
            runtime_paths=paths,
            output_namespace=output_namespace,
        )
        if proc is None:
            print(f"  [SKIP] {cand.method_family}", flush=True)
            return None
    elif cand.method_family == "structure_refilter":
        frozen = (active_tranches(archive).frozen_parent(cand)
                  if active_tranches(archive) is not None else None)
        parent = ((Path(frozen["path"]), cand.parent_result_id) if frozen is not None
                  else _resolve_parent_artifact(archive, cand))
        if parent is None:
            print(f"  [SKIP] structure_refilter: no parent PDB found", flush=True)
            return None
        parent_pdb, parent_result_id = parent
        parent_pdb_str = str(parent_pdb)
        canary_partition = (frozen.get("chain_map") if frozen is not None
                            and cand.config_delta.get("evaluator_canary_id") else None)
        if canary_partition is not None:
            tgt_ch, bnd_ch = ",".join(canary_partition["target_chains"]), canary_partition["binder_chain"]
        else:
            tgt_ch, bnd_ch = _resolve_pdb_chains(
                parent_pdb,
                target_chain_ids=tuple(target.chain_ids),
                target_pdb=Path(target_pdb),
            )
        target_chains_csv, binder_chain = tgt_ch, bnd_ch
        if (tgt_ch, bnd_ch) != ("A", "B"):
            print(
                f"  [af2_refilter] non-default chains for "
                f"{parent_pdb.name}: target={tgt_ch} binder={bnd_ch}",
                flush=True,
            )
        proc, out_dir = _exec_af2_refilter_async(
            cand,
            worker_out,
            parent_pdb,
            target_chain=tgt_ch,
            binder_chain=bnd_ch,
            gpu_id=gpu_id,
            runtime_paths=paths,
            **({"metric_reference_pdb": Path(frozen["reference_path"])} if frozen else {}),
        )
        if proc is None:
            return None
    elif cand.method_family == "proteinmpnn_redesign":
        parent = _resolve_parent_artifact(archive, cand)
        if parent is None:
            print(f"  [SKIP] proteinmpnn: no parent PDB found", flush=True)
            return None
        parent_pdb, parent_result_id = parent
        parent_pdb_str = str(parent_pdb)
        tgt_ch, bnd_ch = _resolve_pdb_chains(
            parent_pdb,
            target_chain_ids=tuple(target.chain_ids),
            target_pdb=Path(target_pdb),
        )
        target_chains_csv, binder_chain = tgt_ch, bnd_ch
        proc, out_dir = _exec_proteinmpnn_async(
            cand,
            worker_out,
            parent_pdb,
            gpu_id=gpu_id,
            binder_chain=bnd_ch,
            runtime_paths=paths,
        )
        if proc is None:
            return None
    else:
        adapter = get_backend_adapter(cand.method_family)
        if adapter is None:
            print(f"  [SKIP] family {cand.method_family} has no executor", flush=True)
            return None
        parent_pdb: Path | None = None
        if adapter.capability.requires_parent_pdb:
            parent = _resolve_parent_artifact(archive, cand)
            if parent is None:
                print(
                    f"  [SKIP] {cand.method_family}: no parent PDB found",
                    flush=True,
                )
                return None
            parent_pdb, parent_result_id = parent
            parent_pdb_str = str(parent_pdb)
            target_chains_csv, binder_chain = _resolve_pdb_chains(
                parent_pdb,
                target_chain_ids=tuple(target.chain_ids),
                target_pdb=Path(target_pdb),
            )
        else:
            binder_chain = _first_free_chain_id(tuple(target.chain_ids), default="B")
        from .length_policy import launch_config_delta
        launch_delta = launch_config_delta(cand.config_delta, length_request)
        context = BackendLaunchContext(
            # An exact-length choice is consumed by the length policy and
            # reaches the method only as length_range=(L, L).
            candidate=(cand if launch_delta == dict(cand.config_delta or {})
                       else dc_replace(cand, config_delta=launch_delta)),
            output_root=worker_out,
            target=sequence_only_launch_target(target, cand.method_family),
            target_pdb=Path(target_pdb),
            gpu_id=gpu_id,
            length_range=lengths,
            parent_pdb=parent_pdb,
            parent_result_id=parent_result_id,
            target_chains_csv=target_chains_csv,
            binder_chain=binder_chain,
            campaign_seed=RUN_SEED,
        )
        proc, out_dir = _exec_extension_async(adapter, context, worker_out, gpu_id=gpu_id)
    return (
        proc,
        out_dir,
        parent_pdb_str,
        parent_result_id,
        target_chains_csv,
        binder_chain,
    )


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _is_recoverable_dispatch_failure(d: DispatchRecord) -> bool:
    """Recognize deferred dispatches, including every recorded deferral marker."""
    return is_dispatch_deferred(d)


def _parse_and_archive_worker_output(
    slot, *, return_code, archive, target, auto_chain_sequence, elapsed_gpu_hours=0.0, incremental=False,
    runtime_bucket_id=None,
):
    tranches = active_tranches(archive)
    if tranches is not None and tranches.adaptive and not incremental:
        from .execution.resource_watch import completed_observation, watcher_ended_at
        watcher = getattr(slot.proc, "_trex_resource_watch", None)
        if watcher is not None and slot.proc.poll() is not None:
            watcher.join(timeout=1)
            if watcher.is_alive():
                # The leader exited while the watcher still ends its process group;
                # its marker (kill reason, measured end) is read next pass (the adaptive loop also keeps
                # the GPU slot until then: _detach_finished).
                raise CompletionMarkerPending("worker process group still ending; completion marker not written yet")
        try:
            completion = completed_observation(tranches, slot)
        except (StorageWriteError, ValueError, KeyError, TypeError) as exc:
            # Nothing parsed or settled yet; the next pass reads it again.
            # The pending copy stops at the watcher's measured end (its in-memory completion
            # time, the marker's ended_at), not at "now".
            completed_at = watcher_ended_at(slot)
            if slot.final_elapsed_gpu_h is None and completed_at is not None:
                slot.final_elapsed_gpu_h = (completed_at - slot.launched_at) / 3600
            if isinstance(exc, StorageWriteError):
                raise SettlementPending(f"worker completion marker not read: {exc}") from exc
            # A malformed or mismatched marker cannot authorize settlement.
            raise SettlementIntegrityError(
                f"worker {slot.cand.candidate_id} (launch {launch_key(slot)}) completion marker refused: "
                f"{type(exc).__name__}: {exc}", exc) from exc
        if completion is not None:
            if return_code is None and type(completion.get("return_code")) is int:
                return_code = completion["return_code"]
            elapsed_gpu_hours = (completion["ended_at"] - completion["started_at"]) / 3600
            if completion.get("termination_reason") and not slot.interruption_reason:
                # A reason the controller already recorded (operator stop, drain or
                # allocation deadline, scientific stop) stays; the watcher only fills a gap.
                slot.interruption_reason = completion["termination_reason"] + ":resource_watch"
    completed_code = 1 if return_code is None else return_code
    pending = False
    try:
        return _parse_and_archive_worker_output_unchecked(slot, return_code=return_code, archive=archive,
            target=target, auto_chain_sequence=auto_chain_sequence, elapsed_gpu_hours=elapsed_gpu_hours,
            incremental=incremental, runtime_bucket_id=runtime_bucket_id)
    except StorageWriteError as exc:
        completed_code = -1
        if incremental:
            raise
        # Nothing is settled from a partial write; the slot is kept and
        # the next pass archives the rest (archived_result_ids) and settles once.
        pending = True
        raise SettlementPending(f"worker output not archived: {exc}") from exc
    except SettlementIntegrityError:
        # A deterministic refusal inside the parse settles nothing; the
        # controller stops, as a restart refuses the same archive.
        completed_code = -1
        pending = True
        raise
    except Exception as exc:
        completed_code = -1
        if transient_failure(exc):
            # The one rule for a raw transient OSError here too, e.g. the
            # frozen metric reference read: retried, never a sealed batch or a freed worker.
            if incremental:
                raise StorageWriteError(f"worker output: {type(exc).__name__}: {exc}") from exc
            pending = True
            raise SettlementPending(f"worker output not archived: {exc}") from exc
        raise
    finally:
        if not pending and slot.cand is not None:
            if not incremental and slot.final_elapsed_gpu_h is not None:
                elapsed_gpu_hours = slot.final_elapsed_gpu_h  # a retry keeps the original worker interval
            try:
                if active_tranches(archive) is not None:
                    active_tranches(archive).settle(slot,
                        cumulative_gpu_h=max(elapsed_gpu_hours, slot.archived_elapsed_gpu_h), final=not incremental)
            except StorageWriteError as exc:
                if incremental:
                    raise
                raise SettlementPending(f"worker settlement not recorded: {exc}") from exc
            except Exception as exc:
                if incremental:
                    raise
                if transient_failure(exc):  # the one rule: a raw transient OSError is storage too
                    raise SettlementPending(f"worker settlement not recorded: {exc}") from exc
                # A deterministic ledger refusal; neither settled nor a parse failure.
                raise SettlementIntegrityError(
                    f"worker {slot.cand.candidate_id} (launch {launch_key(slot)}) is not settled in the tranche "
                    f"ledger: {type(exc).__name__}: {exc}", exc) from exc
            from .tasks.control import enabled
            if enabled() and not incremental:
                from .tasks.runtime import settle
                settle(archive, slot.cand.candidate_id, elapsed_gpu_hours, completed_code)


def _parse_and_archive_worker_output_unchecked(
    slot: _WorkerSlot,
    *,
    return_code: int | None,
    archive: "Archive",
    target: "TargetConstraint",
    auto_chain_sequence: list[int],
    elapsed_gpu_hours: float = 0.0,
    incremental: bool = False,
    runtime_bucket_id: str | None = None,
) -> int:
    """Parse a completed slot's output, append ResultRecords + auto-chain
    children. Returns the number of records appended.

    `auto_chain_sequence` is a single-element list used as a mutable int — the
    caller-shared counter that ensures auto-chain candidate_ids stay
    unique across slots within the same controller run.

    `elapsed_gpu_hours` is the actual wall time the worker ran on the GPU.
    In incremental mode (opt-in adapters), the parser may see the
    same rows/PDBs repeatedly while the worker is still running. We append only
    fresh result_ids and charge only the elapsed GPU-h delta since the previous
    archive pass for this slot, so incremental feedback cannot double-count SU
    or worker GPU-h.
    """
    candidate = slot.cand
    requested_output_directory = slot.out_dir
    if candidate is None or requested_output_directory is None:
        return 0
    gpu_id = slot.gpu_id
    # Attribute delayed/incremental output to its dispatch, not this collection pass.
    tick_id = slot.tick_id
    observed_code = return_code
    # Keep the existing settlement policy when no process code was observed.
    return_code = 1 if observed_code is None else observed_code

    if return_code != 0:
        # Attempt parsing on nonzero exits because usable outputs may already exist.
        print(
            f"  [worker exit_code={return_code}][gpu={gpu_id}] "
            f"{candidate.method_family} — "
            f"attempting parse anyway (resilient mode)",
            flush=True,
        )

    parent_ids: list[str] = [candidate.candidate_id]
    if slot.parent_result_id:
        parent_ids.append(slot.parent_result_id)
    parent_method_family = ""
    parent_generation_launch_id = ""
    comparison_archive_id = None
    parent_comparison_ref = None
    if not hasattr(candidate, "baseline_result_id"):
        identity_path = archive.root / "archive_identity.json"
        if identity_path.is_file():
            comparison_archive_id = archive_uuid(archive.root)
    if not incremental:
        # Pinned before the archive reads, so a retry after a storage
        # error there still settles the original worker interval.
        if slot.final_elapsed_gpu_h is None:
            slot.final_elapsed_gpu_h = elapsed_gpu_hours
        elapsed_gpu_hours = slot.final_elapsed_gpu_h
    if slot.parent_result_id:
        with storage_write("archive read result_records.jsonl"):  # Retried, not a failure
            for parent_result in archive.iter_records(ResultRecord, copy_records=False):
                if parent_result.result_id == slot.parent_result_id:
                    parent_method_family = parent_result.method_family
                    if comparison_archive_id is not None:
                        parent_comparison_ref = result_ref(parent_result, archive_id=comparison_archive_id)
                    parent_generation_launch_id = parent_result.bins.get("generation_launch_id", "")
                    break
    try:
        with storage_write("archive read result_records.jsonl"):  # Retried, not an empty set
            existing_result_ids = {
                result.result_id for result in archive.iter_records(ResultRecord, copy_records=False)
            }
    except StorageWriteError:
        raise
    except Exception:  # noqa: BLE001
        existing_result_ids = set()
    try:
        recover_cost(archive, slot)
    except ValueError as exc:
        # Unreadable ResultRecord rows; settling would drop this worker's output.
        raise SettlementIntegrityError(
            f"worker {candidate.candidate_id} (launch {launch_key(slot)}) cost not reconciled: {exc}", exc) from exc
    from .evaluation_policy import archive_policy
    runtime_binding = runtime_bucket_for(candidate, binding=runtime_bucket_id,
        archive_root=archive.root, output_directory=requested_output_directory)
    processing_request = WorkerOutputRequest(
        candidate=candidate,
        requested_output_directory=requested_output_directory,
        target=target,
        tick_id=tick_id,
        target_pdb_path=str(TARGET_PDB_PATH) if TARGET_PDB_PATH else "",
        parent_pdb_path=slot.parent_pdb_str,
        parent_result_id=slot.parent_result_id,
        target_chains_csv=getattr(slot, "target_chains_csv", ""),
        binder_chain=getattr(slot, "binder_chain", ""),
        parent_method_family=parent_method_family,
        artifact_archive_dir=(str(archive.root / "complexa_artifacts")
                              if candidate.method_family.startswith("complexa_") else ""),
        existing_result_ids=frozenset(existing_result_ids),
        previously_archived_result_ids=frozenset(slot.archived_result_ids),
        elapsed_gpu_hours=elapsed_gpu_hours,
        previously_archived_gpu_hours=slot.archived_elapsed_gpu_h,
        evaluation_policy=archive_policy(archive),
        runtime_bucket_id=runtime_binding,
    )
    processed_output = process_worker_output(
        processing_request,
        parser_registry=OutputParserRegistry(
            af2_refilter=parse_af2_refilter_output,
            proteinmpnn=parse_proteinmpnn_output,
            complexa=parse_complexa_output,
        ),
    )
    if processed_output.output_directory != requested_output_directory:
        print(
            f"  [complexa_globbed] {requested_output_directory.name} → "
            f"{processed_output.output_directory.name}",
            flush=True,
        )
    if processed_output.parser_error:
        print(
            f"  [parse_error][gpu={gpu_id}] {processed_output.parser_error}",
            flush=True,
        )
    records = list(processed_output.result_records)
    if candidate.method_family.startswith("complexa_"):
        from .af2_protocol import annotate_native_result
        records = [annotate_native_result(slot, record, campaign_seed=RUN_SEED) for record in records]
    from .capability_registry import default_registry
    generation_cap = default_registry().get(candidate.method_family)
    generation_launch_id = (candidate.candidate_id if generation_cap is not None
                            and generation_cap.role == "generator"
                            else parent_generation_launch_id)
    if generation_launch_id:
        records = [dc_replace(r, bins={**r.bins, "generation_launch_id": generation_launch_id})
                   for r in records]
    parsed_record_count = processed_output.parsed_record_count
    had_previously_archived_records = bool(slot.archived_result_ids)
    elapsed_gpu_hours_delta = processed_output.elapsed_gpu_hours_delta
    parser_context = processed_output.parser_context
    if processed_output.duplicate_record_count:
        print(
            f"  [dedupe_parse][gpu={gpu_id}] {candidate.method_family} "
            f"parsed={parsed_record_count} fresh={len(records)} "
            f"already_archived={processed_output.duplicate_record_count}",
            flush=True,
        )

    # One observation time for this parsed batch, independent of per-row cost/work.
    collection_observed_at = time.time()
    for result in records:
        append_charged_result(archive, slot, result, observed_at=collection_observed_at)
    parse_label = "incremental_gpu" if incremental else "gpu"
    logged_gpu_hours_per_record = (
        elapsed_gpu_hours_delta / len(records) if records else 0.0
    )
    print(
        f"  [{parse_label}={gpu_id}] {candidate.method_family} → "
        f"{len(records)} records "
        f"(parsed={parsed_record_count}; elapsed_gpu_h={elapsed_gpu_hours:.2f}; "
        f"delta_gpu_h={elapsed_gpu_hours_delta:.2f}; "
        f"per-record={logged_gpu_hours_per_record:.3f})",
        flush=True,
    )

    # When no design records were parsed, retain failure status and elapsed compute.
    # Record all failures and successful empty jobs lasting at least 18 seconds; shorter
    # successful runs are treated as dispatch noise.
    final_parse_replayed_known_records = (
        (not incremental)
        and len(records) == 0
        and (had_previously_archived_records or parsed_record_count > 0)
    )
    if final_parse_replayed_known_records:
        # The kill reason (e.g. a lease expiry from the resource watcher) is named here;
        # only an exit code of 0 is reported as a clean completion.
        completion_label = ("clean completion" if return_code == 0 else
                            f"interrupted ({slot.interruption_reason or f'exit_code={return_code}'})")
        print(
            f"  [completion_no_new_records][gpu={gpu_id}] "
            f"{candidate.method_family} parsed={parsed_record_count}; "
            f"prior_archived={len(slot.archived_result_ids)} "
            f"{completion_label} after incremental/deduped parse",
            flush=True,
        )
        # A settlement retry of a launch whose terminal failure row is
        # already archived replays nothing (a second terminal row would count as another failure).
        if (had_previously_archived_records or return_code != 0) and (
            return_code != 0 or elapsed_gpu_hours_delta > 0.0
        ) and terminal_result_id(slot, elapsed_gpu_hours, "failure") not in slot.archived_result_ids:
            synthetic_result = create_synthetic_result_record(
                candidate=candidate,
                target_id=target.target_id,
                parent_ids=parent_ids,
                tick_id=tick_id,
                return_code=observed_code,
                elapsed_gpu_hours=elapsed_gpu_hours_delta,
                refilter_role=parser_context.refilter_role,
                refilter_source_family=parser_context.refilter_source_family,
            )
            failure_bins, failure_artifacts = classify_worker_failure(
                slot, return_code=observed_code, parser_error=processed_output.parser_error or "")
            if return_code == 0 and not processed_output.parser_error:
                failure_bins, failure_artifacts = {"accounting_only": "1"}, {}
            synthetic_result = dc_replace(synthetic_result,
                result_id=terminal_result_id(slot, elapsed_gpu_hours, "completion"),
                exit_status=("interrupted" if slot.interruption_reason and return_code != 0
                             else synthetic_result.exit_status),
                bins={**synthetic_result.bins, **failure_bins}, artifacts=failure_artifacts)
            append_charged_result(archive, slot, synthetic_result, observed_at=collection_observed_at)
    elif (
        (not incremental)
        and len(records) == 0
        and (return_code != 0 or elapsed_gpu_hours_delta > 0.0)
    ):
        synthetic_result = create_synthetic_result_record(
            candidate=candidate,
            target_id=target.target_id,
            parent_ids=parent_ids,
            tick_id=tick_id,
            return_code=observed_code,
            elapsed_gpu_hours=elapsed_gpu_hours_delta,
            refilter_role=parser_context.refilter_role,
            refilter_source_family=parser_context.refilter_source_family,
        )
        failure_bins, failure_artifacts = classify_worker_failure(
            slot, return_code=observed_code, parser_error=processed_output.parser_error or "")
        synthetic_result = dc_replace(synthetic_result,
            result_id=terminal_result_id(slot, elapsed_gpu_hours, "completion"),
            exit_status=("interrupted" if slot.interruption_reason and return_code != 0
                         else synthetic_result.exit_status),
            bins={**synthetic_result.bins, **failure_bins}, artifacts=failure_artifacts)
        append_charged_result(archive, slot, synthetic_result, observed_at=collection_observed_at)
        print(
            f"  [synth_summary][gpu={gpu_id}] {candidate.method_family} "
            f"exit_status={synthetic_result.exit_status} "
            f"gpu_h={elapsed_gpu_hours_delta:.2f} "
            f"(rc={return_code}; no records; "
            f"{elapsed_gpu_hours_delta*60:.1f} min newly spent — "
            "tracked for truthful method health)",
            flush=True,
        )
    elif (not incremental) and len(records) == 0:
        # Very short workers (<18s) are too small to count as meaningful GPU-h
        # in operational evidence, but the dispatch must still record a terminal
        # parse/no-artifact outcome to clear pending accounting without
        # fabricating a ResultRecord.
        _append_parse_failed_dispatch_record(
            archive,
            slot,
            (
                "parser returned zero records below synthetic ResultRecord "
                f"threshold (elapsed_gpu_h={elapsed_gpu_hours:.5f}, "
                f"rc={return_code})"
            ),
        )

    if not incremental and records and return_code != 0:
        failure_bins, failure_artifacts = classify_worker_failure(slot, return_code=observed_code)
        failure = create_synthetic_result_record(
            candidate=candidate, target_id=target.target_id, parent_ids=parent_ids,
            tick_id=tick_id, return_code=observed_code, elapsed_gpu_hours=0.0,
            refilter_role=parser_context.refilter_role,
            refilter_source_family=parser_context.refilter_source_family,
        )
        append_charged_result(archive, slot, dc_replace(failure,
            result_id=terminal_result_id(slot, elapsed_gpu_hours, "failure"),
            exit_status=("interrupted" if slot.interruption_reason and return_code != 0
                         else failure.exit_status),
            bins={**failure.bins, **failure_bins}, artifacts=failure_artifacts), observed_at=collection_observed_at)

    if records and os.environ.get("TREX_REQUIRE_ESMFOLD2", "0") == "1":
        from .methods.scheduling import required_esm_candidates
        esm_rejections = []
        for followup in required_esm_candidates(records, candidate, archive.iter_records(ActionCandidate),
                                                rejections=esm_rejections):
            archive.append(followup)
        for rejected in esm_rejections:
            archive.append(LaunchDecision(launch_id=f"required_esm_rejected_{tick_id}_{rejected['candidate_id']}",
                tick_id=tick_id, candidate_id=rejected["candidate_id"], status="rejected",
                mode="required_assessment", system_reason=rejected["reason"]))

    return len(records)


def _parse_and_archive_slot(
    slot: _WorkerSlot,
    *,
    rc: int,
    archive: "Archive",
    target: "TargetConstraint",
    chain_seq_ref: list[int],
    elapsed_gpu_h: float = 0.0,
    incremental: bool = False,
    runtime_bucket_id: str | None = None,
) -> int:
    """Wrapper with the abbreviated controller signature (``rc``, ``chain_seq_ref``, ``elapsed_gpu_h``)."""

    return _parse_and_archive_worker_output(
        slot,
        return_code=rc,
        archive=archive,
        target=target,
        auto_chain_sequence=chain_seq_ref,
        elapsed_gpu_hours=elapsed_gpu_h,
        incremental=incremental,
        runtime_bucket_id=runtime_bucket_id,
    )


def _archive_incremental_output(
    slot: _WorkerSlot,
    *,
    archive: "Archive",
    target: "TargetConstraint",
    auto_chain_sequence: list[int],
    observed_at: float,
) -> int:
    """Archive fresh artifacts from an opted-in adapter before exit.

    A generator such as BindCraft2 can keep a worker alive for hours after it
    has already written final PDBs. Without this pass, the controller sees no
    official AF2 feedback and the high-cost cap stays full. Incremental parse is
    duplicate-safe in _parse_and_archive_slot and charges only elapsed GPU-h
    since the previous archive pass.
    """
    if not slot.busy or slot.cand is None or slot.out_dir is None:
        return 0
    adapter = get_backend_adapter(slot.cand.method_family)
    interval = adapter.incremental_parse_interval_seconds if adapter else None
    if interval is None:
        return 0
    if slot.launched_at <= 0.0:
        return 0
    if (
        observed_at - slot.last_incremental_parse_at
        < interval
    ):
        return 0
    slot.last_incremental_parse_at = observed_at
    elapsed_gpu_hours = max(0.0, (observed_at - slot.launched_at) / 3600.0)
    if elapsed_gpu_hours <= slot.archived_elapsed_gpu_h + 1e-6:
        return 0
    return _parse_and_archive_worker_output(
        slot,
        return_code=0,
        archive=archive,
        target=target,
        auto_chain_sequence=auto_chain_sequence,
        elapsed_gpu_hours=elapsed_gpu_hours,
        incremental=True,
    )


def _completed_candidate_ids(archive) -> set[str]:
    completed: set[str] = set()
    for r in archive.iter_records(ResultRecord):
        for pid in r.parent_ids or []:
            completed.add(pid)
    return completed


def _pid_start_ticks(pid: int | None) -> int | None:
    """Read Linux /proc start ticks, which disambiguate PID reuse."""
    if pid is None or pid <= 1:
        return None
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        # comm is parenthesized and may itself contain spaces or ')'. Fields
        # after the final ')' begin with state (field 3); starttime is field 22.
        fields = stat[stat.rfind(")") + 2 :].split()
        if not fields or fields[0] in {"Z", "X"}:
            return None
        return int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def _pid_alive(pid: int | None) -> bool:
    if pid is None or pid <= 1:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # kill(pid, 0) also succeeds for zombies; /proc starttime treats those as
    # terminal so restart recovery does not wait forever on an unreapable row.
    return _pid_start_ticks(pid) is not None


def _pgid_alive(pgid: int | None) -> bool:
    if pgid is None or pgid <= 1:
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _fence_started_dispatch_for_recovery(dispatch: DispatchRecord) -> bool:
    """Return whether a previously-started worker is safe to relaunch.

    A recorded process identity lets the controller fence a worker that survived a
    controller restart in the same SLURM allocation. Rows without one are not
    relaunched by default because that can create two writers for one output
    directory; operators can opt in (``TREX_RECOVER_LEGACY_STARTED=1``) only when
    they know the old allocation is gone.
    """
    identity = worker_process_view(dispatch)
    recorded_host = str(identity["host"] or "")
    current_host = socket.gethostname()
    recorded_job = str(identity["slurm_job_id"] or "")
    current_job = str(os.environ.get("SLURM_JOB_ID", "") or "")
    pid = identity["pid"]
    pgid = identity["pgid"]
    recorded_start_ticks = identity["start_ticks"]

    if recorded_job and current_job and recorded_job != current_job:
        try:
            status = subprocess.run(["sacct", "-X", "-n", "-P", "-j", recorded_job,
                                     "--format=State"], capture_output=True, text=True, timeout=10)
            states = [line.split("|")[0].split()[0].rstrip("+") for line in status.stdout.splitlines() if line.strip()]
            terminal = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
                        "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE"}
            return status.returncode == 0 and bool(states) and all(state in terminal for state in states)
        except (OSError, subprocess.TimeoutExpired):
            return False
    if recorded_host and recorded_host != current_host:
        return False
    pid_alive = _pid_alive(pid)
    group_alive = _pgid_alive(pgid)
    if not pid_alive and not group_alive:
        if pid is not None or pgid is not None:
            return True
        return os.environ.get("TREX_RECOVER_LEGACY_STARTED", "0") == "1"
    if recorded_start_ticks is None:
        # A live PID without an archived birth identity might have been reused;
        # never signal it or launch a duplicate based on PID alone.
        return False
    # If the leader is gone but descendants remain in its process group, there
    # is no /proc/<pgid> entry. That is still the archived worker tree and must
    # be fenced before replay. A different live leader birth time means the
    # numeric PID/PGID was reused after the old group exited; do not signal it.
    current_start_ticks = _pid_start_ticks(pid if pid_alive else pgid)
    if current_start_ticks is not None and current_start_ticks != int(
        recorded_start_ticks
    ):
        return True
    if (
        recorded_host != current_host
        or recorded_job != current_job
        or pgid is None
        or pgid <= 1
    ):
        return False

    try:
        os.killpg(int(pgid), signal.SIGTERM)
        deadline = time.monotonic() + 5.0
        while _pgid_alive(pgid) and time.monotonic() < deadline:
            time.sleep(0.05)
        if _pgid_alive(pgid):
            os.killpg(int(pgid), signal.SIGKILL)
            deadline = time.monotonic() + 2.0
            while _pgid_alive(pgid) and time.monotonic() < deadline:
                time.sleep(0.05)
    except ProcessLookupError:
        return True
    except (PermissionError, OSError):
        return False
    return not _pgid_alive(pgid)


def _recover_worker_outputs(archive, target, auto_chain_sequence):
    """Recover durable outputs before considering a replacement launch.

    An interrupted receipt gives a lower bound on consumed worker time. Never
    invent an exact end time from a file mtime or a new allocation's clock.
    """
    from types import SimpleNamespace
    from .execution.worker_receipts import receipt_path, valid_receipt, restore_dispatch_records
    from .execution.resource_watch import completed_observation, marker_path
    restore_dispatch_records(archive)
    from .execution.worker_accounting import launch_key, read_unless_absent
    actions = {c.candidate_id: c for c in archive.iter_records(ActionCandidate)}
    archived_results = list(archive.iter_records(ResultRecord))
    # Dispatches an earlier recovery handled: the sidecar index, plus any
    # accounting-only marker rows that carry ``recovered_dispatch_id``.
    try:
        recovered = {r.bins.get("recovered_dispatch_id") for r in archived_results} | _recovered_dispatch_ids(archive)
    except StorageWriteError as exc:  # Unknown which dispatches were handled
        raise RuntimeError(f"Cannot resume: the recovered-dispatch index was not read ({exc}); "
                           "no new workers started") from exc
    # A prior shutdown may already have parsed the terminated writer and
    # charged its final elapsed interval. Replaying that receipt must not add
    # a second, near-zero synthetic timeout row on every resume.
    terminal_launch_keys = {
        (r.bins or {}).get("worker_launch_key") for r in archived_results
        if r.result_id.startswith(("worker_completion_", "worker_failure_", "worker_parsefail_"))
    }
    dispatches = list(archive.iter_records(DispatchRecord))
    fenced_jobs, pending = set(), []
    for dispatch in dispatches:
        if dispatch.status != "started" or dispatch.dispatch_id in recovered:
            continue
        # Refusing only this candidate is insufficient: an unfenced old process
        # could still share a GPU with a different newly dispatched candidate.
        old_job = worker_process_view(dispatch)["slurm_job_id"]
        separate_job = bool(old_job and os.environ.get("SLURM_JOB_ID") and old_job != os.environ.get("SLURM_JOB_ID"))
        if separate_job and old_job in fenced_jobs:
            continue
        if not _fence_started_dispatch_for_recovery(dispatch):
            raise RuntimeError(f"Cannot resume: previous worker {dispatch.dispatch_id} is live or its termination is unverified; no new workers started")
        if separate_job:
            fenced_jobs.add(old_job)
    for dispatch in dispatches:
        if (dispatch.status != "started" or not dispatch.worker_started_at
                or dispatch.dispatch_id in recovered or dispatch.candidate_id not in actions):
            continue
        slot = _WorkerSlot(slot_id=int(dispatch.worker_slot or 0), gpu_id=dispatch.gpu_id or "0",
            cand=actions[dispatch.candidate_id], out_dir=Path(dispatch.output_dir),
            launched_at=dispatch.worker_started_at, tick_id=dispatch.tick_id,
            dispatch_record=dispatch,
            parent_pdb_str=dispatch.parent_pdb_path or "", parent_result_id=dispatch.parent_result_id or "",
            target_chains_csv=dispatch.target_chains_csv, binder_chain=dispatch.binder_chain,
            proc=SimpleNamespace(_trex_progress_path=Path(dispatch.progress_path) if dispatch.progress_path else None,
                                 _trex_worker_log_path=Path(dispatch.worker_log_path) if dispatch.worker_log_path else None,
                                 _trex_progress_protocol_id=dispatch.progress_protocol_id))
        path = receipt_path(slot)
        try:
            receipt = json.loads(read_unless_absent(path, text=True)) if path else None
        except StorageWriteError as exc:
            # Our own receipt is unreadable for now, not absent; fail closed.
            print(f"[recovery_settlement_pending] {dispatch.dispatch_id}: worker receipt not read: {exc}", flush=True)
            pending.append(dispatch.dispatch_id)
            continue
        except (OSError, ValueError):
            receipt = None  # absent or malformed: no matching receipt
        if not valid_receipt(receipt, slot):
            print(f"[recovery_unresolved] {dispatch.dispatch_id}: no matching durable worker receipt", flush=True)
            continue
        # An L/observation attempt the controller last recorded as running (no exit code in
        # its worker receipt, no resource-watch completion marker) whose process was fenced above
        # was lost through this restart: administrative, it consumes no attempt. A worker
        # whose end the controller recorded before the restart keeps its own failure class.
        delta = slot.cand.config_delta or {}
        tranches = active_tranches(archive)
        lost = receipt.get("return_code") is None and (delta.get("tranche_obligation_id") or delta.get("observation_id"))
        if lost and tranches is not None and tranches.adaptive:
            try:
                # The marker's one protected read (as completed_observation), no
                # separate stat: a transient error fails closed; an absent marker still means none.
                read_unless_absent(marker_path(tranches, slot))
                lost = False
            except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
                pass
            except StorageWriteError as exc:
                print(f"[recovery_settlement_pending] {dispatch.dispatch_id}: completion marker not read: {exc}",
                      flush=True)
                pending.append(dispatch.dispatch_id)
                continue
            except OSError:
                lost = False  # present but unreadable: its reader below reports it
        if lost:
            slot.interruption_reason = "controller_restart"
        elapsed = max(0.0, float(receipt["elapsed_gpu_h"]))
        code = receipt.get("return_code")
        finalized_cost = (active_tranches(archive).finalized_worker_cost(slot.cand)
                          if active_tranches(archive) is not None else None)
        if finalized_cost is not None:
            try:
                recover_cost(archive, slot)
                if launch_key(slot) not in terminal_launch_keys and slot.archived_elapsed_gpu_h < finalized_cost - 1e-8:
                    # The ledger settled a parse failure whose record was not
                    # stored before exit or a crash; store it now at the settled cost (its IDs
                    # are deterministic). Any other mismatch still refuses below.
                    slot.final_elapsed_gpu_h = finalized_cost
                    _append_parse_failed_dispatch_record(
                        archive, slot, "restart: parse failure settled by the tranche ledger before its "
                        "record was stored", target_id=target.target_id)
            except StorageWriteError as exc:
                print(f"[recovery_settlement_pending] {dispatch.dispatch_id}: {exc}", flush=True)
                pending.append(dispatch.dispatch_id)
                continue
            if abs(slot.archived_elapsed_gpu_h - finalized_cost) > 1e-8:
                raise RuntimeError("Finalized worker cost differs between archive and tranche ledger")
            print(f"[recovery_finalized] {dispatch.dispatch_id}: verified committed tranche cost", flush=True)
            outcome = "finalized_cost_verified"
        elif launch_key(slot) not in terminal_launch_keys:
            outcome = "salvaged"
            try:
                _parse_and_archive_worker_output(slot, return_code=code,
                    archive=archive, target=target, auto_chain_sequence=auto_chain_sequence,
                    elapsed_gpu_hours=elapsed)
            except SettlementPending as exc:
                # Not settled, so not recovered; the next restart retries it.
                print(f"[recovery_settlement_pending] {dispatch.dispatch_id}: {exc}", flush=True)
                pending.append(dispatch.dispatch_id)
                continue
            except Exception as exc:
                if isinstance(exc, SettlementIntegrityError) or (
                        tranches is not None and tranches.finalized_worker_cost(slot.cand) is None):
                    # The ledger did not settle this attempt (e.g. an integrity
                    # error), so it is neither a recorded parse failure nor recovered. The ledger's own
                    # error names it, so every restart refuses with the same message.
                    cause = exc.error if isinstance(exc, SettlementIntegrityError) and exc.error is not None else exc
                    raise RuntimeError(f"Cannot resume: previous worker {dispatch.dispatch_id} is not settled in "
                                       f"the tranche ledger ({type(cause).__name__}: {cause}); no new workers started"
                                       ) from exc
                outcome = "salvage_parse_failed"
                slot.final_elapsed_gpu_h = elapsed
                _append_parse_failed_dispatch_record(archive, slot,
                    f"restart salvage: {type(exc).__name__}: {exc}", target_id=target.target_id)
        else:
            print(f"[recovery_finalized] {dispatch.dispatch_id}: terminal result already archived", flush=True)
            outcome = "terminal_result_archived"
            if active_tranches(archive) is not None:
                try:
                    recover_cost(archive, slot)
                    # The interval the live wrapper settles (the watcher's measured
                    # end in adaptive mode, else the archived rows), not the receipt's later reap time.
                    completion = completed_observation(tranches, slot) if tranches.adaptive else None
                    measured = ((completion["ended_at"] - completion["started_at"]) / 3600
                                if completion is not None else slot.archived_elapsed_gpu_h)
                    active_tranches(archive).settle(slot,
                        cumulative_gpu_h=max(measured, slot.archived_elapsed_gpu_h), final=True)
                except StorageWriteError as exc:
                    print(f"[recovery_settlement_pending] {dispatch.dispatch_id}: {exc}", flush=True)
                    pending.append(dispatch.dispatch_id)
                    continue
                except Exception as exc:
                    # Every restart refuses an unsettled ledger error alike
                    # (the first one through the salvage branch above).
                    raise RuntimeError(f"Cannot resume: previous worker {dispatch.dispatch_id} is not settled in "
                                       f"the tranche ledger ({type(exc).__name__}: {exc}); no new workers started"
                                       ) from exc
        # The index records that this dispatch was handled, so a later restart
        # skips it; it is not a result row and never enters evidence or method health.
        _record_recovered_dispatch(archive, dispatch, outcome=outcome, receipt_path=path,
                                   cost_scope=receipt.get("cost_scope", "unknown"))
    if pending:
        # Fail closed before anything new starts or an auxiliary attempt is
        # closed at its cap; the next restart retries the settlement.
        raise RuntimeError(f"Cannot resume: settlement of previous workers {pending} is pending on storage; "
                           "no new workers started")


RECOVERED_DISPATCHES_FILE = "recovered_dispatches.jsonl"


def _recovered_dispatch_ids(archive) -> set[str]:
    path = archive.root / RECOVERED_DISPATCHES_FILE
    try:
        # One protected read, no separate stat: a transient error is a
        # StorageWriteError (the restart fails closed); an absent index still means none recovered.
        text = read_unless_absent(path, text=True)
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
        return set()
    ids = set()
    for line in text.splitlines():
        try:
            ids.add(json.loads(line)["dispatch_id"])
        except (ValueError, KeyError, TypeError):
            continue  # a torn final line is retried by the next recovery
    return ids


def _record_recovered_dispatch(archive, dispatch, *, outcome, receipt_path, cost_scope) -> None:
    row = {"schema": "trex.recovered-dispatch.v1", "dispatch_id": dispatch.dispatch_id,
           "candidate_id": dispatch.candidate_id, "outcome": outcome, "recovered_at": time.time(),
           "worker_receipt": str(receipt_path), "cost_scope": cost_scope}
    archive._append_line(archive.root / RECOVERED_DISPATCHES_FILE, json.dumps(row, sort_keys=True) + "\n")


def _recover_undispatched_launch_ids(
    archive,
    chain_backfill_seen: set[str] | None = None,
) -> list[str]:
    """Recover selected-but-not-dispatched candidates after controller restart.

    The event controller's `pending` queue and worker pool are in-memory. If the
    process exits after LaunchDecision is archived, or after DispatchRecord(started)
    but before ResultRecord parsing, those candidates otherwise look selected
    forever while no current worker can finish them. Recover any non-terminal,
    incomplete launch intent at startup.
    """
    actions = {c.candidate_id: c for c in archive.iter_records(ActionCandidate)}
    dispatches = list(archive.iter_records(DispatchRecord))
    terminal = {
        d.candidate_id
        for d in archive.iter_records(DispatchRecord)
        if d.status == "parse_failed"
        or (d.status == "dispatch_failed" and not _is_recoverable_dispatch_failure(d))
    }
    latest_dispatch: dict[str, DispatchRecord] = {}
    for dispatch in dispatches:
        latest_dispatch[dispatch.candidate_id] = dispatch
    completed = _completed_candidate_ids(archive)
    out: list[str] = []
    seen: set[str] = set()
    for launch in archive.iter_records(LaunchDecision):
        if not launch_status_is_selected(launch.status):
            continue
        cid = launch.candidate_id
        if cid in seen or cid in terminal or cid in completed:
            continue
        cand = actions.get(cid)
        if cand is None:
            continue
        dispatch = latest_dispatch.get(cid)
        if (
            dispatch is not None
            and dispatch.status == "started"
            and not _fence_started_dispatch_for_recovery(dispatch)
        ):
            continue
        if dispatch is not None and dispatch.status == "started" and dispatch.worker_started_at:
            print(f"[recovery_unresolved] {dispatch.dispatch_id}: preserving output; no replacement launch", flush=True)
            continue
        out.append(cid)
        seen.add(cid)
    if chain_backfill_seen is not None:
        chain_backfill_seen.update(cid for cid in out if cid.startswith("chain_"))
    return out


def _record_controller_error(archive, *, tick_id, phase, error):
    import traceback
    from .llm.auth import redact_credentials
    print(redact_credentials("".join(traceback.format_exception(error)), dict(os.environ)), flush=True)
    try:
        archive.record_controller_error(tick_id=tick_id, phase=phase, error=error)
    except Exception as recording_error:
        # A full/unwritable filesystem must not hide the original error or turn
        # logging into another controller failure. stderr/stdout remains evidence.
        print(f"[controller_error_archive_failed] {type(recording_error).__name__}", flush=True)


def _require_owned_local_server(archive, *, tick_id: str) -> None:
    """Stop when the local server this controller started has exited.

    Planning against a dead endpoint only yields connection errors and zero-approval
    holds until the campaign ends. The error is recorded and raised: the controller
    drains as after any crash and exits 1, and the launch restart loop restarts it with
    a new server. No-op without an owned server (Claude CLI, external endpoints)."""
    from .llm.local_server import LocalServerExited, owned_server_exit
    reason = owned_server_exit()
    if reason is None:
        return
    error = LocalServerExited(reason)
    _record_controller_error(archive, tick_id=tick_id, phase="local_server", error=error)
    raise error


def _short_id(value: str, n: int = 10) -> str:
    return hashlib.sha1(value.encode()).hexdigest()[:n]


def _latest_launch_decision(archive, candidate_id: str) -> LaunchDecision | None:
    if archive is None:
        return None
    latest: LaunchDecision | None = None
    for rec in archive.iter_records(LaunchDecision):
        if rec.candidate_id == candidate_id and launch_status_is_selected(rec.status):
            latest = rec
    return latest


def _tick_sort_value(tick_id: str | None) -> int:
    """Round number of a tick id for ordering; unknown ticks sort oldest.

    Uses the evidence builder's parser (a control review and a progress checkpoint
    carry their round), so resume never reuses an archived review's tick id."""
    from .tick.evidence import _tick_to_int
    value = _tick_to_int(str(tick_id or ""))
    return -1 if value is None else value


def _archive_resume_state(
    archive: Archive,
    *,
    target_id: str | None = None,
) -> tuple[int, float]:
    """Return the next-safe round base and cumulative elapsed wall hours."""
    max_round = 0
    for cls in (EvidenceSummary, LaunchDecision, DispatchRecord, ResultRecord):
        for record in archive.iter_records(cls):
            max_round = max(
                max_round, _tick_sort_value(getattr(record, "tick_id", None))
            )
    # Only this target's evidence carries this campaign's elapsed wall time; a
    # campaign started on an archive root holding another target's run must not inherit it.
    elapsed_wall_h = max(
        (float(e.elapsed_wall_h or 0.0) for e in archive.iter_records(EvidenceSummary)
         if target_id is None or str(e.target_id) == str(target_id)),
        default=0.0,
    )
    checkpoint = _read_controller_checkpoint(archive)
    if checkpoint is not None and (
        target_id is None or str(checkpoint.get("target_id")) == str(target_id)
    ):
        max_round = max(max_round, int(checkpoint.get("round_id", 0) or 0))
        elapsed_wall_h = max(
            elapsed_wall_h,
            float(checkpoint.get("elapsed_wall_h", 0.0) or 0.0),
        )
    return max_round, max(0.0, elapsed_wall_h)


class ControllerStartupError(SystemExit):
    """A deterministic controller start failure.

    Another controller holds the archive, the archive holds another target's records
    or another scoring protocol, or the worker GPU list repeats a GPU: restarting the
    same input cannot fix it. ``trex design`` reports it as a failed startup preflight
    (exit 4), which the launch restart loop does not restart; ``python -m
    trex.controller`` prints the message and exits 1."""


def _acquire_controller_lock(root: Path) -> int:
    """Hold a non-blocking exclusive lease for one controller per archive."""
    path = root / ".controller.lock"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(fd)
        raise ControllerStartupError(
            f"[trex_controller][FATAL] archive already has an active controller: {root}"
        ) from exc
    os.ftruncate(fd, 0)
    os.write(
        fd,
        (
            f"pid={os.getpid()} host={socket.gethostname()} "
            f"slurm_job_id={os.environ.get('SLURM_JOB_ID', '')}\n"
        ).encode("utf-8"),
    )
    return fd


def _prioritize_pending_queue(
    archive,
    pending: list[str],
    cand_by_id: dict[str, ActionCandidate],
) -> None:
    """Reorder selected candidates so actual starts track current evidence."""
    if active_tranches(archive) is not None:
        pending.sort(key=active_tranches(archive).dispatch_order(cand_by_id))
        return


def _action_candidate_by_id(
    archive, candidate_id: str | None
) -> ActionCandidate | None:
    if archive is None or not candidate_id:
        return None
    latest: ActionCandidate | None = None
    try:
        for rec in archive.iter_records(ActionCandidate):
            if rec.candidate_id == candidate_id:
                latest = rec
    except Exception:  # noqa: BLE001
        return None
    return latest


def _dispatch_record_metadata(
    archive=None,
    *,
    cand: ActionCandidate | None = None,
    candidate_id: str | None = None,
) -> dict[str, Any]:
    """Record the candidate method label at the common dispatch boundary."""
    if cand is None:
        cand = _action_candidate_by_id(archive, candidate_id)
    return {
        "method_family": getattr(cand, "method_family", None)
        if cand is not None
        else None,
    }


def _append_parse_failed_dispatch_record(
    archive, slot, reason: str, *, target_id: str | None = None
) -> None:
    if archive is None:
        return
    if slot.cand is None:
        return
    cid = slot.cand.candidate_id
    failure_dispatch_id = terminal_result_id(slot, 0.0, "parse_dispatch")
    started_dispatch = getattr(slot, "dispatch_record", None)
    started_attempt = (
        started_dispatch.attempt
        if (isinstance(started_dispatch, DispatchRecord)
            and started_dispatch.status == "started"
            and started_dispatch.candidate_id == cid
            and type(started_dispatch.attempt) is int
            and started_dispatch.attempt > 0)
        else None
    )
    with storage_write("parse failure record: archive read"):  # Retried, not lost
        recorded = any(r.dispatch_id == failure_dispatch_id for r in archive.iter_records(DispatchRecord))
    if not recorded:
        metadata = _dispatch_record_metadata(cand=slot.cand)
        progress_path = getattr(slot.proc, "_trex_progress_path", None)
        archive.append(
            DispatchRecord(
                dispatch_id=failure_dispatch_id,
                launch_id=getattr(started_dispatch, "launch_id", None),
                tick_id=slot.tick_id or "unknown",
                candidate_id=cid,
                status="parse_failed",
                worker_slot=str(slot.slot_id),
                gpu_id=str(slot.gpu_id),
                output_dir=str(slot.out_dir) if slot.out_dir is not None else None,
                worker_started_at=(slot.launched_at if type(slot.launched_at) in (int, float)
                                   and 0 < slot.launched_at < float("inf") else None),
                progress_path=str(progress_path) if progress_path else None,
                parent_result_id=slot.parent_result_id or None,
                parent_pdb_path=slot.parent_pdb_str or None,
                **metadata,
                attempt=started_attempt,
                system_reason=reason[:300],
            )
        )
    if target_id and slot.launched_at > 0:
        recover_cost(archive, slot)
        if slot.final_elapsed_gpu_h is None:
            slot.final_elapsed_gpu_h = max(0.0, (time.time() - slot.launched_at) / 3600.0)
        elapsed = slot.final_elapsed_gpu_h
        delta = max(0.0, elapsed - slot.archived_elapsed_gpu_h)
        pids = [cid] + ([slot.parent_result_id] if slot.parent_result_id else [])
        # A parser can raise after a worker was deliberately interrupted, before
        # its final output exists. Preserve that observed cause instead of
        # reporting a successful process followed by an unexplained parse error.
        observed_code = getattr(getattr(slot, "proc", None), "returncode", None)
        return_code = observed_code if type(observed_code) is int else 0
        bins, artifacts = classify_worker_failure(slot, return_code=return_code, parser_error=reason)
        if type(observed_code) is not int:
            bins.pop("return_code", None)
        role = infer_refilter_role(slot.cand)
        if role:
            bins["refilter_role"] = role
        result = ResultRecord(
            result_id=terminal_result_id(slot, elapsed, "parsefail"),
            parent_ids=pids, target_id=target_id, method_family=slot.cand.method_family,
            metrics={},
            gpu_h=delta,
            exit_status=("interrupted" if slot.interruption_reason and return_code != 0
                         else _synthetic_exit_status(return_code)), bins=bins, artifacts=artifacts,
             tick_id=slot.tick_id or None)
        append_charged_result(archive, slot, result, observed_at=time.time())


def _high_value_score_conversion_pending(archive) -> bool:
    """Whether high-value diagnostic artifacts need canonical AF2 scoring."""
    try:
        from .score_conversion import pending_score_conversion_parents
        results = list(archive.iter_records(ResultRecord))
        spawning = _index_actions_by_spawned_result(
            list(archive.iter_records(ActionCandidate)), results)
        pending = pending_score_conversion_parents(results, spawning)
    except Exception:  # noqa: BLE001
        return False
    return any(pending.values())


def _busy_score_conversion_count(pool) -> int:
    """Currently running canonical score-conversion workers."""
    n = 0
    for slot in pool or []:
        if not getattr(slot, "busy", False):
            continue
        cand = getattr(slot, "cand", None)
        if cand is not None and is_canonical_score_conversion(cand):
            n += 1
    return n


def _score_conversion_feedback_inflight(archive, pool) -> bool:
    """Whether checkpoint monitoring should refresh conversion feedback.

    Canonical scoring is asynchronous plumbing.  Its presence is useful for
    cheap monitoring refreshes, but must not fence LLM planning or generator
    dispatch.
    """
    return (
        _high_value_score_conversion_pending(archive)
        and _busy_score_conversion_count(pool) > 0
    )


def _should_pause_initial_no_evidence_prefetch(
    *,
    completed_children: int,
    busy_count: int,
    pool_size: int,
) -> bool:
    """Avoid blind scientific prefetch before the first worker result.

    The first tick already launches the deterministic root-coverage warmstart.
    While all worker slots are occupied and no ResultRecord exists yet, extra
    Planner/Supervisor calls only see the same low-evidence prompt and tend to
    queue cheap Complexa variants. Those queued candidates can later run under
    the soft stale policy before real feedback is incorporated. Pause refill
    until the first completed worker result creates actual evidence.
    """
    return (
        int(completed_children or 0) <= 0
        and int(busy_count or 0) >= int(pool_size or 0) > 0
    )


#: One launch of planning lookahead in campaign mode. Depth 1 is
#: deliberate: a queued candidate in campaign mode is never dropped for staleness
#: because an approved wave member holds an explicit lease, so every slot of lookahead
#: is a decision that will certainly execute on evidence older than the dispatch.
#: One slot is enough to keep the queue non-empty when a worker frees; a second
#: would buy nothing and double the exposure.
PLANNING_LOOKAHEAD_SLOTS = 1


def _fold_review_into_planning(*, pool, pending, barrier, mode, task_barrier_active) -> bool:
    """Under the shared decision rules (structural campaigns), run a due scientific
    review as this loop's planning tick.

    Only when this loop is certain to plan: a worker is free, nothing is queued (so the
    refill count is positive), the safety barrier does not block planning and the
    campaign is adaptive. Otherwise the slot-0 control review runs on its own (always
    under target-frame).
    """
    from .decision_rule_profiles import a5x_decision_rules
    return bool(a5x_decision_rules() and any(not slot.busy for slot in pool) and not pending
                and not barrier["blocks_planning"] and mode != "fixed_qualification" and not task_barrier_active)


def _campaign_refill_slots(*, pool_size: int, free_slots: int, pending_count: int) -> int:
    """How many launches this campaign planning tick may authorize.

    **When to start the call and how many slots to declare are two different
    questions.** Whenever any worker is free, the declared count is
    ``free_slots - pending_count``, never queue room, so the model is told the real
    free-slot count. The same expression is also the ``if refill_n > 0`` trigger, so on
    its own the blocking Planner+Supervisor call could start only once a worker was
    *already* idle, and its full latency would land on the critical path every cycle.
    Measured on live campaigns with that trigger alone: ``awaiting_llm`` was 92% of all
    idle time and 16.6-18.2% of allocated GPU-h, and **every** round with ``refill>0``
    also had ``queued=0`` -- the queue was empty exactly when a worker needed it.

    Therefore, when **no** worker is free and **nothing** is queued, one launch may be
    planned, so the call overlaps the running workers and the next freed slot finds
    work. The controller still dispatches at most this many, so ``dispatch_slots``
    ("how many launches are allowed") stays true; the one lookahead launch simply
    starts when the next worker frees.

    Nothing here weakens the per-launch evaluation obligation or the canonical-L
    accounting: this chooses *when* to ask, not what evidence the answer is judged on.
    A free worker is *a* planning trigger and planning is asynchronous; a free worker
    is not the *only* trigger, and the safety terms of
    ``barrier["blocks_planning"]`` are checked before this is reached.
    """
    if pool_size > 0 and free_slots == 0 and pending_count == 0:
        return PLANNING_LOOKAHEAD_SLOTS
    return max(0, free_slots - pending_count)


#: Standby cap per GPU worker (``_standby_slots``).
STANDBY_SLOTS_PER_GPU_WORKER = 2


def _standby_slots(pool, *, asynchronous: bool = True) -> int:
    """Extra candidates a planning decision is encouraged to supply.

    Twice the GPU worker count, a constant for the run, so the decision instruction
    (static block) does not change between ticks. Only under the shared decision rules
    (structural_campaign), where a continue beyond dispatch_slots is
    ranked-not-dispatched; under the other profiles it rejects the whole decision, so they
    get no advisory count. Synchronous planning uses no forecast."""
    from .decision_rule_profiles import a5x_decision_rules
    if not asynchronous or not a5x_decision_rules():
        return 0
    from .execution.cpu_workers import gpu_slots
    return STANDBY_SLOTS_PER_GPU_WORKER * len(gpu_slots(pool))


#: Recent planning decisions whose median duration estimates the next one, and recent
#: finished launches per method family whose median runtime estimates a running one.
RUNTIME_ESTIMATE_WINDOW = 5


def _median(values) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def _standby_requested(*, running, decision_s, family_runtime_s, free_slots, pending_count, refill_n,
                       standby_slots, now) -> int:
    """GPU workers beyond ``refill_n`` expected to be free, with nothing queued for them, when
    this decision arrives.

    This estimate guides how much additional work to propose; each startup needs its own grant. ``running`` holds
    (method family, launched_at) of each busy GPU worker as planning sees it. A running launch
    counts when its family's median runtime in this run, minus its elapsed time, is at most
    ``decision_s`` (median recent decision time); a family with no finished launch yet does not
    count, and nothing counts before the first decision finished. Queued launches and this
    decision's own ``refill_n`` launches take the free and freeing workers first. Bounded by
    ``standby_slots``; 0 when standby is not offered."""
    if standby_slots <= 0 or decision_s is None:
        return 0
    expected = sum(1 for family, launched_at in running
                   if family in family_runtime_s and family_runtime_s[family] - (now - launched_at) <= decision_s)
    return max(0, min(int(standby_slots), free_slots + expected - pending_count - refill_n))


def _dispatch_pending_to_free_slots(
    pool,
    pending,
    cand_by_id,
    *,
    archive,
    target,
    target_pdb,
    archive_root,
    round_id,
    dispatch_fn,
    dispatch_retries: dict[str, int] | None = None,
    dispatch_defer_seen: set[str] | None = None,
) -> int:
    """Bind controller callbacks to the dispatch queue state machine (``trex.execution.dispatch``)."""

    if not dispatch_open():
        return 0
    dependencies = DispatchQueueDependencies(
        prioritize_pending_queue=_prioritize_pending_queue,
        high_cost_defer_reason=_high_cost_dispatch_defer_reason,
        latest_launch_decision=_latest_launch_decision,
        dispatch_record_metadata=_dispatch_record_metadata,
        short_id=_short_id,
        process_start_ticks=_pid_start_ticks,
    )
    return dispatch_pending_to_free_slots(
        worker_slots=pool,
        pending_candidate_ids=pending,
        candidates_by_id=cand_by_id,
        archive=archive,
        target=target,
        target_pdb=target_pdb,
        archive_root=archive_root,
        round_id=round_id,
        dispatch_candidate=dispatch_fn,
        dependencies=dependencies,
        retry_counts=dispatch_retries,
        deferred_audits=dispatch_defer_seen,
        max_dispatch_retries=_MAX_DISPATCH_RETRIES,
    )


def _require_foldseek_available(binary: str = "foldseek") -> str:
    # Fail fast when official Foldseek-deduped SU cannot be computed.
    path = shutil.which(binary)
    if path:
        return path
    raise SystemExit(
        "[trex_controller][FATAL] Foldseek binary not found on PATH. "
        "Official SU requires Foldseek-deduped bins and has no per-result fallback. "
        f"Requested binary={binary!r}."
    )


def _require_p2_runtime_available(
    *,
    require_af2: bool,
    require_proteinmpnn: bool,
    timeout_s: float = 90.0,
    runtime_paths: RuntimePaths | None = None,
) -> str | None:
    """Fail before worker dispatch if the shared AF2/ProteinMPNN venv is unusable."""
    if not (require_af2 or require_proteinmpnn):
        return None
    paths = runtime_paths or RUNTIME_PATHS
    if not paths.complexa_python.is_file() or not os.access(
        paths.complexa_python,
        os.X_OK,
    ):
        raise SystemExit(
            f"[trex_controller][FATAL] AF2/ProteinMPNN Python is not executable: "
            f"{paths.complexa_python}"
        )
    if require_af2 and not paths.af2_data_dir.is_dir():
        raise SystemExit(
            f"[trex_controller][FATAL] AF2 parameter directory is missing: "
            f"{paths.af2_data_dir}"
        )
    if require_proteinmpnn:
        weights = paths.proteinmpnn_weights
        if not weights.is_file():
            raise SystemExit(
                f"[trex_controller][FATAL] ProteinMPNN weights are missing: {weights}"
            )

    modules = ["jax"]
    if require_af2:
        modules.append("community_models.colabdesign")
    if require_proteinmpnn:
        modules.append("torch")
    probe = (
        "import importlib,sys;"
        f"mods={modules!r};"
        "[importlib.import_module(m) for m in mods];"
        "print('executable='+sys.executable);"
        "print('prefix='+sys.prefix);"
        "print('modules='+','.join(mods))"
    )
    env = _isolated_env_for_subprocess(paths.complexa_python.parent.parent)
    env["PYTHONPATH"] = f"{paths.repo_root}:" + env.get("PYTHONPATH", "")
    # Imports exercise environment activation without reserving a worker GPU.
    env["CUDA_VISIBLE_DEVICES"] = ""
    try:
        completed = subprocess.run(
            [str(paths.complexa_python), "-c", probe],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=max(1.0, float(timeout_s)),
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(
            f"[trex_controller][FATAL] AF2/ProteinMPNN runtime preflight failed "
            f"for {paths.complexa_python}: {type(exc).__name__}: {exc}"
        ) from exc
    output = (completed.stdout or "").strip()
    if completed.returncode != 0:
        raise SystemExit(
            f"[trex_controller][FATAL] AF2/ProteinMPNN runtime preflight exited "
            f"{completed.returncode} for {paths.complexa_python}:\n"
            f"{output[-4000:]}"
        )
    return output


def _with_runtime_tool_paths(
    config: LiveTickConfig,
    runtime_paths: RuntimePaths,
) -> LiveTickConfig:
    """Bind resolved Foldseek/MMseqs commands to one live-tick config."""

    return dc_replace(
        config,
        foldseek=dc_replace(
            config.foldseek,
            binary=runtime_paths.foldseek_command,
        ),
        sequence_dedup=dc_replace(
            config.sequence_dedup,
            binary=runtime_paths.mmseqs_command,
        ),
    )


def _resolve_worker_hard_ceiling_seconds(method_family: str) -> float:
    """Resolve one built-in or extension backend's hang backstop."""

    from .tasks.control import enabled, active_control
    if enabled():
        return float(active_control().action_caps_s.get(method_family, 30))
    configured = json.loads(os.environ.get("TREX_WORKER_TIMEOUT_S", "{}"))
    if method_family in configured:
        from .campaign.execution_policy import validate_worker_timeouts
        validate_worker_timeouts(configured)
        return float(configured[method_family])
    extension_adapter = get_backend_adapter(method_family)
    return float(
        HARD_CEILING_S.get(
            method_family,
            extension_adapter.hard_ceiling_seconds
            if extension_adapter is not None
            else _DEFAULT_HARD_CEILING_S,
        )
    )


def _worker_supervision_dependencies() -> WorkerSupervisionDependencies:
    """Bind controller parsing and process operations to lifecycle supervision."""

    return WorkerSupervisionDependencies(
        parse_worker_output=_parse_and_archive_worker_output,
        record_parse_failure=_append_parse_failed_dispatch_record,
        parse_incremental_output=_archive_incremental_output,
        resolve_hard_ceiling_seconds=_resolve_worker_hard_ceiling_seconds,
        terminate_worker_process=_terminate_process_group,
    )


def _progress_checkpoint_dependencies() -> ProgressCheckpointDependencies:
    """Bind controller evidence callbacks to durable progress reporting."""

    return ProgressCheckpointDependencies(
        score_conversion_feedback_inflight=_score_conversion_feedback_inflight,
        capture_current_work=_current_work_snapshot,
        run_live_tick=run_live_tick,
        charged_gpu_count=_checkpoint_charged_gpu_count,
        build_cheap_evidence=_cheap_checkpoint_evidence,
        write_checkpoint=_write_controller_checkpoint,
    )


def _main(
    argv: list[str] | None = None,
    *,
    runtime_paths: RuntimePaths | None = None,
    loop_config: ControllerLoopConfig | None = None,
    cleanup_callbacks: list | None = None,
) -> None:
    args = parse_controller_args(argv)
    from .campaign.execution_policy import require_simple_controller_environment
    try:
        config_path = Path(require_simple_controller_environment())
    except ValueError as exc:
        raise ControllerStartupError(str(exc)) from exc
    try:
        tranche_config = json.loads(config_path.read_text())
    except (FileNotFoundError, IsADirectoryError, json.JSONDecodeError) as exc:
        raise ControllerStartupError(f"T-REX controller config {config_path}: {exc}") from exc
    worker_gpus = [g.strip() for g in args.worker_gpus.split(",") if g.strip()]
    if not worker_gpus:
        worker_gpus = ["0", "1", "2", "3"]
    if len(set(worker_gpus)) != len(worker_gpus):
        raise ControllerStartupError(
            "[trex_controller][FATAL] TREX_WORKER_GPUS must contain unique GPU identifiers"
        )
    active_loop_config = loop_config or ControllerLoopConfig()
    active_runtime_paths = runtime_paths or RuntimePaths.from_environment(
        default_repo_root=_REPO_ROOT
    )

    global RUN_SEED
    RUN_SEED = int(args.seed)
    print(f"[trex_controller] run_seed={RUN_SEED}", flush=True)
    print(
        "[trex_controller] runtime_paths="
        + json.dumps(active_runtime_paths.as_dict(), sort_keys=True),
        flush=True,
    )

    archive = Archive(args.archive_root)
    if os.environ.get("TREX_TARGET_CONTEXT"):
        os.environ["TREX_TARGET_DIAGNOSTICS_DIR"] = str(archive.root / "target_diagnostics")
    # Hold the archive lease through drain, including embedded main() calls.
    # Reverse cleanup order releases it after worker/result cleanup.
    _controller_lock_fd = _acquire_controller_lock(args.archive_root)
    assert _controller_lock_fd >= 0
    if cleanup_callbacks is not None:
        cleanup_callbacks.append(lambda: os.close(_controller_lock_fd))
    tgt_data = json.loads(args.target_constraint.read_text())
    target = TargetConstraint(**tgt_data)

    # Bind output chain verification to the configured target reference.
    global TARGET_PDB_PATH, TARGET_RES_COUNT, TARGET_CHAIN_IDS
    TARGET_PDB_PATH = Path(args.target_pdb).resolve()
    TARGET_CHAIN_IDS = tuple(target.chain_ids)
    from .execution.tranche_controller import TrancheController
    tranche_loop = None
    allocation_facts = None
    round_id, latest_state = 0, None
    scheduler_started_at = time.time()
    cleanup_reserve_s = float(os.environ.get("TREX_CLEANUP_RESERVE_S", "120"))
    from .tasks.control import enabled as task_enabled
    from .archive import _reconstruct
    if task_enabled():
        raise ValueError("Sequence tranches cannot run a second task-portfolio controller")
    tranches = TrancheController(archive, target=target, target_pdb=TARGET_PDB_PATH, config=tranche_config)
    if tranches.campaign_seed is not None and tranches.campaign_seed != RUN_SEED:
        raise ControllerStartupError(f"--seed {RUN_SEED} differs from the frozen canonical evaluation seed "
                                     f"{tranches.campaign_seed} of this campaign")
    from .execution import cutoff
    if cutoff.enabled(tranche_config) and tranches.ledger.read().get("allocation_closed_at") is not None:
        raise ControllerStartupError("Campaign allocation is closed; use CPU readout")
    from .execution.production import validate_launch
    validate_launch(tranches, args)
    if cutoff.enabled(tranche_config):
        from .execution import allocation_accounting
        llm_gpu = os.environ.get("TREX_LLM_GPU", "none").strip()
        allocated_devices = set(worker_gpus)
        if llm_gpu and llm_gpu.lower() != "none":
            allocated_devices.add(llm_gpu)
        allocation_facts = allocation_accounting.begin(tranches,
            max_wall_h=args.max_wall_h, worker_gpu_count=len(worker_gpus),
            allocated_gpu_count=len(allocated_devices),
            deadline=allocation_deadline(args.max_wall_h))
        os.environ["TREX_ALLOCATION_DEADLINE_EPOCH"] = str(allocation_facts["deadline"])
        if cleanup_callbacks is not None:
            def _record_allocation_cutoff():
                reason = os.environ.get("TREX_OPERATOR_SHUTDOWN") or "controller_exit"
                current = allocation_accounting.summary(tranches.ledger.read())
                # The existing cleanup reserve is part of the total budget.
                # A shorter scheduler allocation or external stop is a pause.
                budget_stop = allocation_accounting.at_budget_cutoff(current,
                    cleanup_reserve_s, interrupted=bool(os.environ.get("TREX_OPERATOR_SHUTDOWN")))
                if tranche_loop is not None:
                    tranche_loop.close_allocation(deadline=current["deadline"], reason=reason,
                        stop_provider_calls=True, budget_exhausted=budget_stop)
                else:
                    resume_round_id, _ = _archive_resume_state(archive, target_id=target.target_id)
                    _write_stop_checkpoint(archive, target_id=target.target_id, round_id=resume_round_id,
                        elapsed_wall_h=current["elapsed_wall_h"],
                        maximum_wall_hours=args.max_wall_h, worker_gpu_count=len(worker_gpus),
                        latest_state=latest_state)
                    cutoff.finish(tranches, deadline=current["deadline"], reason=reason,
                                  budget_exhausted=budget_stop)
            cleanup_callbacks.append(_record_allocation_cutoff)
    tranches.qualify_evaluator(Path(tranche_config["evaluator_qualification_report"]) if tranche_config.get("evaluator_qualification_report") else None)
    fixed_wave = [_reconstruct(ActionCandidate, row) for row in tranche_config.get("fixed_wave", [])]
    if fixed_wave:
        if tranche_config["mode"] != "fixed_qualification":
            raise ValueError("Adaptive mode cannot inherit fixed actions without scientific approval")
        tranches.reserve_candidates(fixed_wave, request_id="fixed_qualification_wave")
    known_candidates = {c.candidate_id: c for c in archive.iter_records(ActionCandidate)}
    known_launches = {x.candidate_id for x in archive.iter_records(LaunchDecision)}
    for candidate in fixed_wave:
        if candidate.candidate_id in known_candidates and known_candidates[candidate.candidate_id] != candidate:
            from .identity import ResumeConfigurationChanged
            raise ResumeConfigurationChanged("Fixed qualification candidate changed on resume")  # deterministic start failure
        if candidate.candidate_id not in known_candidates:
            archive.append(candidate)
        if candidate.candidate_id not in known_launches:
            archive.append(LaunchDecision(launch_id=f"qualification:{candidate.candidate_id}",
                tick_id="qualification", candidate_id=candidate.candidate_id, status="selected",
                mode=None,
                system_reason="Explicit bounded pipeline qualification action; no adaptive planning"))
    _tcounts = _pdb_residues_per_chain(Path(args.target_pdb))
    TARGET_RES_COUNT = max(_tcounts.values()) if _tcounts else None
    print(
        f"[trex_controller] target_res_count={TARGET_RES_COUNT} "
        f"target_chains={_csv_chains(TARGET_CHAIN_IDS)} (pdb_chains={_tcounts})",
        flush=True,
    )

    # One controller process serves one target. Reject archives containing another
    # target to avoid mixing evidence (evidence summaries count too, so an
    # archive root reused for another target is refused before it is resumed).
    foreign_targets = ({r.target_id for r in archive.iter_records(ResultRecord)}
                       | {e.target_id for e in archive.iter_records(EvidenceSummary)}) - {
        target.target_id
    }
    if foreign_targets:
        raise ControllerStartupError(
            f"[trex_controller] archive {args.archive_root} contains foreign "
            f"target_ids {sorted(foreign_targets)} — refuse to run multi-target"
        )

    from .af2_protocol import selected_protocol
    selected_scoring = selected_protocol()
    incompatible = [r.result_id for r in archive.iter_records(ResultRecord)
                    if (r.bins or {}).get("campaign_scoring_protocol", "af2_legacy_refold") != selected_scoring]
    if incompatible:
        raise ControllerStartupError("Archive scoring protocol differs from this campaign; use a fresh archive")

    # Limit the available registry to the explicitly enabled families.
    from .capability_registry import default_registry

    backend_registry = default_registry()
    all_method_families = tuple(backend_registry.capabilities.keys())
    if args.enabled_families.strip():
        whitelist = {f.strip() for f in args.enabled_families.split(",") if f.strip()}
        # Diagnostic-only families require standardized evaluation. Enable
        # structure_refilter when needed so their outputs can qualify.
        diagnostic_native_families = {
            family
            for family in whitelist
            if (capability := backend_registry.get(family)) is not None
            and getattr(capability, "outputs_diagnostic_only", False)
            and getattr(capability, "role", "generator")
            in ("generator", "seq_redesign", "refilter")
        }
        if diagnostic_native_families and "structure_refilter" not in whitelist:
            print(
                "[trex_controller][WARN] diagnostic-only families "
                f"{sorted(diagnostic_native_families)} "
                f"need structure_refilter to yield official strict/SU (their artifacts "
                f"auto-chain through it); it was missing from --enabled-families → "
                f"auto-enabling structure_refilter to avoid a dead lane.",
                flush=True,
            )
            whitelist.add("structure_refilter")
        configured_unavailable_families: tuple[str, ...] = tuple(
            family for family in all_method_families if family not in whitelist
        )
        print(f"[trex_controller] enabled families: {sorted(whitelist)}", flush=True)
        print(
            "[trex_controller] disabled by --enabled-families: "
            f"{sorted(configured_unavailable_families)}",
            flush=True,
        )
    else:
        configured_unavailable_families = ()
    base_cfg = _with_runtime_tool_paths(
        LiveTickConfig(),
        active_runtime_paths,
    )
    foldseek_cfg = dc_replace(
        base_cfg.foldseek,
        min_tm_score=float(args.foldseek_su_tm_score),
        collapse_tm_score=float(args.foldseek_collapse_tm_score),
    )
    selector_cfg = dc_replace(
        base_cfg.selector,
        mode_window_k=int(args.selector_mode_window_k),
    )
    cfg = dc_replace(
        base_cfg,
        # Controller arguments already resolve the provider and decoding settings.
        planner=dc_replace(
            base_cfg.planner,
            base_url=args.vllm_base_url,
            model=args.llm_model,
            timeout_s=args.llm_timeout_s, max_tokens=args.llm_max_tokens,
            max_retries=args.llm_max_retries,
            enable_thinking=bool(args.llm_thinking), effort=args.llm_effort,
            capture_thinking=bool(args.llm_capture_thinking),
            temperature=args.llm_planner_temperature,
        ),
        supervisor=dc_replace(
            base_cfg.supervisor,
            base_url=args.vllm_base_url,
            model=args.llm_model,
            timeout_s=args.llm_timeout_s, max_tokens=args.llm_max_tokens,
            max_retries=args.llm_max_retries,
            enable_thinking=bool(args.llm_thinking), effort=args.llm_effort,
            capture_thinking=bool(args.llm_capture_thinking),
            temperature=args.llm_supervisor_temperature,
        ),
        # Critic guard config; campaign profiles reject --enable-critic 1
        # in controller_args, so it stays disabled.
        critic=dc_replace(
            base_cfg.critic,
            base_url=args.vllm_base_url,
            model=args.llm_model,
            enabled=bool(args.enable_critic),
        ),
        selector=selector_cfg,
        foldseek=foldseek_cfg,
        unavailable_families=configured_unavailable_families,
        skip=dc_replace(base_cfg.skip, enabled=bool(args.enable_evidence_skip)),
        enable_exemplars=bool(args.enable_exemplars),
        worker_wall_gpu_count=len(worker_gpus),
    )
    # Campaign runs use the wall-clock recent window with the objective denominator.
    from .execution.tranche_controller import recent_window_h
    cfg = dc_replace(cfg, recent_window_h=recent_window_h(tranches.config))
    enabled_method_families = set(all_method_families) - set(
        configured_unavailable_families
    )
    p2_runtime = _require_p2_runtime_available(
        require_af2="structure_refilter" in enabled_method_families,
        require_proteinmpnn="proteinmpnn_redesign" in enabled_method_families,
        runtime_paths=active_runtime_paths,
    )
    if p2_runtime:
        print(
            "[trex_controller] AF2/ProteinMPNN runtime preflight=ok "
            + " | ".join(p2_runtime.splitlines()),
            flush=True,
        )
    foldseek_path = _require_foldseek_available(cfg.foldseek.binary)
    print(f"[trex_controller] foldseek_binary={foldseek_path}", flush=True)
    print(
        f"[trex_controller] exemplars={'on' if args.enable_exemplars else 'off'}",
        flush=True,
    )
    print(
        f"[trex_controller] evidence_skip={'on' if args.enable_evidence_skip else 'off'} (no effect)",
        flush=True,
    )
    print(
        f"[trex_controller] mode_window_k={cfg.selector.mode_window_k}",
        flush=True,
    )
    print(
        f"[trex_controller] foldseek_su_tm={cfg.foldseek.min_tm_score:.2f} "
        f"foldseek_collapse_tm={cfg.foldseek.collapse_tm_score:.2f} "
        "structure_scope=binder_chain alignment_type=1 "
        "min_seq_id=0.0 cov_mode=0 threads=1",
        flush=True,
    )

    round_id, elapsed_offset_h = _archive_resume_state(
        archive, target_id=target.target_id
    )
    if allocation_facts is not None:
        from .execution import allocation_accounting
        elapsed_offset_h = allocation_accounting.summary(tranches.ledger.read())["elapsed_wall_h"]
    controller_started_monotonic = time.monotonic()
    # Keep selected jobs queued so a free worker can start while planning replenishes
    # the queue.
    pending: list[str] = []
    chain_backfill_seen: set[
        str
    ] = set()  # Evaluation candidates already queued for idle-slot backfill.
    dispatch_retries: dict[
        str, int
    ] = {}  # Transient dispatch retry counts per candidate.
    dispatch_defer_seen: set[
        str
    ] = set()  # One audit row per candidate and temporary capacity limit.
    # Restore campaign state so resumed dispatch applies the current evaluation
    # throttle.
    prior_evidence_summaries = list(archive.iter_records(EvidenceSummary))
    latest_state: str | None = (
        prior_evidence_summaries[-1].state_label if prior_evidence_summaries else None
    )
    resume_checkpoint = _read_controller_checkpoint(archive)
    if (
        resume_checkpoint is not None
        and str(resume_checkpoint.get("target_id")) == target.target_id
    ):
        checkpoint_state = (resume_checkpoint.get("evidence") or {}).get("state_label")
        if checkpoint_state:
            latest_state = str(checkpoint_state)
    print(
        f"[trex_controller] target={target.target_id} start={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        flush=True,
    )
    print(f"[trex_controller] archive={args.archive_root}", flush=True)
    print(f"[trex_controller] decision model={args.llm_model}", flush=True)
    print(
        f"[trex_controller] worker_gpus={worker_gpus} "
        f"worker_wall_gpu_count={len(worker_gpus)}",
        flush=True,
    )
    if round_id or elapsed_offset_h:
        print(
            f"[trex_controller] resumed archive at round={round_id} "
            f"elapsed_wall_h={elapsed_offset_h:.3f}",
            flush=True,
        )

    # Reap each completed worker independently and refill free slots while other jobs
    # continue.
    pool = [_WorkerSlot(slot_id=i, gpu_id=g) for i, g in enumerate(worker_gpus)]
    from .execution.cpu_workers import make_slots
    proton_config = tranches.config.get('proton') or {}
    required_threads = (proton_config.get('center_preparation') or {}).get('cpu_threads', 1)
    pool.extend(make_slots(len(pool), enabled=bool(proton_config), required_threads=required_threads))
    from .execution.scheduler_accounting import SchedulerMeter, pending_counts
    scheduler_meter = SchedulerMeter(archive.root, started_at=scheduler_started_at)

    def observe_scheduler(activity=None):
        # Advisory observation attempts are observation work, never pending generation.
        barrier, queue = tranches.ledger.scheduler_state()
        cpu_batches = tranches.ledger.native_cpu_resources()
        gpu_pending = [cid for cid in pending if cid not in cpu_batches]
        from . import decision_phase
        scheduler_meter.observe(pool, barrier=barrier, **pending_counts(gpu_pending),
                                queue=queue, activity=activity,
                                decision_phase=decision_phase.current() if activity == "awaiting_llm" else None)
    dispatch_candidate = partial(
        _dispatch_candidate_to_gpu,
        runtime_paths=active_runtime_paths,
    )
    worker_supervision = _worker_supervision_dependencies()
    adaptive_timeouts = AdaptiveTimeoutConfig.from_environment()
    # The shared allocation deadline bounds planning, supervision and drain.
    campaign_deadline = (allocation_facts["deadline"] if allocation_facts is not None
        else allocation_deadline(max(0.0, args.max_wall_h - elapsed_offset_h)))
    planning_deadline = campaign_deadline - cleanup_reserve_s
    os.environ["TREX_PLANNING_DEADLINE_EPOCH"] = str(planning_deadline)
    supervision_deadline = campaign_deadline
    os.environ["TREX_LLM_AUDIT_DIR"] = str(Path(args.archive_root) / "llm_inputs")
    if adaptive_timeouts.enabled:
        from dataclasses import asdict
        print("[campaign_execution_policy] " + json.dumps({
            "adaptive_timeout": asdict(adaptive_timeouts),
            "campaign_deadline": campaign_deadline,
        }, sort_keys=True), flush=True)
    progress_checkpoint_dependencies = _progress_checkpoint_dependencies()
    poll_interval_s = active_loop_config.poll_interval_seconds
    chain_seq_ref = [0]  # mutable counter for auto_chain candidate_ids
    _recover_worker_outputs(archive, target, chain_seq_ref)
    tranches.assert_recovery_settled()
    tranches.recover_auxiliary_attempts()  # Observations held, canaries closed; never a restart refusal
    recovered_pending = _recover_undispatched_launch_ids(
        archive,
        chain_backfill_seen=chain_backfill_seen,
    )
    if recovered_pending:
        if tranches.adaptive and len(recovered_pending) > 1:
            from .execution.campaign_runtime import restore_approved_order
            restore_approved_order(recovered_pending, tranches.ledger.read())
        pending.extend(recovered_pending)
        print(
            f"[trex_controller] recovered {len(recovered_pending)} "
            f"selected-but-not-dispatched candidate(s) from archive",
            flush=True,
        )
    if cleanup_callbacks is not None:
        def drain_pool():
            settlement_deadline = min(campaign_deadline, allocation_deadline(cleanup_reserve_s / 3600.0))
            drain_worker_slots(
                pool, grace_seconds_per_slot=600.0, archive=archive, target=target,
                auto_chain_sequence=chain_seq_ref, dependencies=worker_supervision,
                operator_shutdown_reason=os.environ.get("TREX_OPERATOR_SHUTDOWN", ""),
                campaign_deadline=settlement_deadline - _worker_settlement_reserve(pool),
                settlement_deadline=settlement_deadline)
        cleanup_callbacks.append(drain_pool)
    from .llm.auth_health import AuthenticationHealthGuard
    auth_health = AuthenticationHealthGuard(archive, args.llm_model)
    from .llm.context_health import ContextHealthGuard
    context_health = ContextHealthGuard(archive, args.llm_model)
    # All campaign execution uses the T-REX controller loop.
    tranche_loop = _TrancheLoop(
        args=args, archive=archive, target=target, tranches=tranches, pool=pool, pending=pending,
        cfg=cfg, round_id=round_id, elapsed_offset_h=elapsed_offset_h,
        started_monotonic=controller_started_monotonic, planning_deadline=planning_deadline,
        supervision_deadline=supervision_deadline, worker_supervision=worker_supervision,
        adaptive_timeouts=adaptive_timeouts, dispatch_candidate=dispatch_candidate,
        chain_seq_ref=chain_seq_ref, dispatch_retries=dispatch_retries,
        dispatch_defer_seen=dispatch_defer_seen, observe_scheduler=observe_scheduler,
        guards=(auth_health, context_health), loop_config=active_loop_config,
        latest_state=latest_state, worker_gpu_count=len(worker_gpus),
        checkpoint_dependencies=progress_checkpoint_dependencies,
    )
    tranche_loop.run()
    return _loop_exit_code(tranche_loop)


#: A campaign whose planning stopped permanently (a context-integrity stop; LLM auth/context
#: health stops are planning faults, retried) drains admitted work, then exits
#: with this code so the launch loop and Slurm do not report it as a completed campaign.
PLANNING_STOP_EXIT_CODE = 3


def _loop_exit_code(tranche_loop) -> int | None:
    """None for a completed loop; PLANNING_STOP_EXIT_CODE after a permanent planning stop."""
    if tranche_loop.llm_stop is None:
        return None
    print(f"[planning_stop] exit {PLANNING_STOP_EXIT_CODE}: {tranche_loop.llm_stop}", flush=True)
    return PLANNING_STOP_EXIT_CODE
#: An exception in one tranche-loop iteration is recorded and the next
#: iteration proceeds; this many consecutive failed iterations (about one poll
#: interval each) stop the controller, which then drains as after any crash.
MAX_CONSECUTIVE_LOOP_ERRORS = 10
#: A planning tick that raised, or whose model call returned no output (transport
#: failure), is retried after this delay instead of the zero-approval hold. An
#: invalid model output re-plans at the next poll instead; a failed control review
#: retries at its next review time.
DECISION_RETRY_S = 60.0
#: After MAX_CONSECUTIVE_LOOP_ERRORS consecutive planning-tick exceptions the campaign
#: keeps running (approved, standby and backfill work still dispatch); planning is
#: retried with a doubling delay up to this bound until a tick returns.
PLANNING_FAULT_MAX_RETRY_S = 900.0


class _DecisionRunner:
    """At most one LLM decision (planning tick or control review) in flight.

    Asynchronous mode runs the decision in a daemon thread so the loop keeps
    reaping workers and dispatching admitted L and approved launches meanwhile;
    synchronous mode runs it inline (kept as an ablation).
    The archive and the tranche ledger serialize their writes with per-call file
    locks, so the decision needs no other shared state: everything else it reads is
    computed by the loop before the decision starts."""

    def __init__(self, *, asynchronous: bool, wake_event=None):
        self.asynchronous = bool(asynchronous)
        self.wake_event = wake_event
        self.job: dict | None = None
        self._thread = None
        self._outcome: tuple | None = None

    @property
    def busy(self) -> bool:
        return self.job is not None

    def start(self, job: dict, call) -> None:
        if self.job is not None:
            raise RuntimeError("An LLM decision is already in flight")
        self.job, self._outcome = job, None

        def run():
            from . import decision_phase
            decision_phase.set_phase(decision_phase.PREPARING_EVIDENCE)
            try:
                from .execution.deadline import planning_work
                with planning_work():
                    outcome = (call(), None)
            except BaseException as exc:  # noqa: BLE001 - handed to the loop with its job
                outcome = (None, exc)
            finally:
                decision_phase.set_phase(None)
            self._outcome = outcome
            if self.wake_event is not None:
                self.wake_event.set()

        if self.asynchronous:
            import threading
            self._thread = threading.Thread(target=run, name=f"decision:{job['tick_id']}", daemon=True)
            self._thread.start()
        else:
            run()

    def join_until(self, deadline: float) -> None:
        """Wait only within the allocation; an operator stop can shorten it."""
        while self._thread is not None and self._thread.is_alive():
            remaining = allocation_deadline(max(0.0, deadline - time.time()) / 3600.0) - time.time()
            if remaining <= 0:
                break
            self._thread.join(min(0.2, remaining))

    def collect(self):
        """``(job, summary, error)`` of a finished decision; None while one runs or none was started."""
        if self.job is None or self._outcome is None:
            return None
        if self._thread is not None:
            self._thread.join()
        finished = (self.job, *self._outcome)
        self.job, self._thread, self._outcome = None, None, None
        return finished


def _zero_approval_cause(summary: dict) -> str:
    """The selector's recorded reason for a tick that launched nothing ('' when none)."""
    selector = summary.get("selector") or {}
    if selector.get("stop_reason"):
        return f" ({selector['stop_reason']})"
    ranked = selector.get("ranked_without_continue") or []
    return f" (ranked without continue: {len(ranked)})" if ranked else ""


def _zero_approval_hold_applies(summary: dict) -> bool:
    """Use the normal state-change/timer trigger after a completed Planner cycle.

    Supervisor-only semantic failures have already used their role-local rewrite allowance,
    and a Supervisor that used up its own role time has ended its cycle. Neither restarts
    the Planner. New evidence or the normal planning interval starts a new cycle; invalid
    Planner output retains its existing retry.
    """
    planner = summary.get("planner") or {}
    if not planner.get("valid") or _decision_transport_failed(summary):
        return False
    return not (planner.get("n_cards") and not (summary.get("candidates") or {}).get("n_total"))


def _decision_transport_failed(summary: dict) -> bool:
    """A role call returned no output, so planning retries after ``DECISION_RETRY_S``.

    A role call's parse status is the prefix of its fail reason (``live_tick._llm_call_record``):
    ``call_error`` is a provider call that raised, ``timeout`` a call that used up its own role
    time (``call_outcome.call_failure_reason``). The tick summary carries the Planner's fail
    reason and, for an invalid Supervisor, the Supervisor's as ``fallback_reason``
    (``tick.supervision.run_supervision_phase``). A Planner without output retries after the
    delay either way. Only a Supervisor provider error does; a Supervisor that used up its own
    time ended its cycle, and one whose response or request could not be accepted is
    ``schema_fail``, so a valid Planner is not restarted for either."""
    planner, supervisor = summary.get("planner") or {}, summary.get("supervisor") or {}
    status = lambda reason: str(reason or "").split(":")[0]  # noqa: E731
    return ((not planner.get("valid") and status(planner.get("fail_reason")) in {"call_error", "timeout"})
            or (not supervisor.get("valid") and status(summary.get("fallback_reason")) == "call_error"))


def _worker_settlement_reserve(pool) -> float:
    """Keep the per-GPU-slot I/O margin and allow cleanup for active CPU workers."""
    from .execution.cpu_workers import is_cpu
    return 20.0 * sum(not is_cpu(slot) or slot.busy for slot in pool)


class _TrancheLoop:
    """The campaign loop under the sequence-tranche ledger (campaign profiles).

    One iteration: free finished workers' slots and give them queued work,
    then parse the finished outputs and enforce leases; write the progress
    checkpoint; ledger maintenance and queueing (admitted L, observations, approved
    launches); add the launches of a finished LLM decision; dispatch admitted L
    first, then other queued work. Use unused funded proposals, a recent SU repeat and,
    with nothing queued, idle fills of recent productive setups on free workers. Plan or
    review with the updated worker state, and evaluate remaining finals on workers still free.
    This is the campaign's sole execution loop."""

    def __init__(self, *, args, archive, target, tranches, pool, pending, cfg, round_id, elapsed_offset_h,
                 started_monotonic, planning_deadline, supervision_deadline, worker_supervision,
                 adaptive_timeouts, dispatch_candidate, chain_seq_ref, dispatch_retries, dispatch_defer_seen,
                 observe_scheduler, guards, loop_config, latest_state, worker_gpu_count,
                 checkpoint_dependencies):
        from .execution.tranche_controller import planning_mode
        self.args, self.archive, self.target, self.tranches = args, archive, target, tranches
        self.pool, self.pending, self.cfg, self.round_id = pool, pending, cfg, round_id
        self.elapsed_offset_h, self.started_monotonic = elapsed_offset_h, started_monotonic
        self.planning_deadline, self.supervision_deadline = planning_deadline, supervision_deadline
        self.worker_supervision, self.adaptive_timeouts = worker_supervision, adaptive_timeouts
        self.dispatch_candidate, self.chain_seq_ref = dispatch_candidate, chain_seq_ref
        self.dispatch_retries, self.dispatch_defer_seen = dispatch_retries, dispatch_defer_seen
        self.observe, self.guards, self.loop_config = observe_scheduler, guards, loop_config
        self.latest_state, self.worker_gpu_count = latest_state, worker_gpu_count
        # Under the ledger, canonical L is admitted per launch: the score-conversion
        # refresh of the checkpoint (a full evidence recomputation) has nothing to refresh.
        self.checkpoint_dependencies = dc_replace(
            checkpoint_dependencies, score_conversion_feedback_inflight=lambda archive, slots: False)
        import threading
        self.wake_event = tranches.wake_event = threading.Event()
        self.runner = _DecisionRunner(asynchronous=planning_mode(tranches.config) == "async",
                                      wake_event=self.wake_event)
        self.llm_stop: str | None = None
        self.planning_hold: dict | None = None
        self.retry_planning_at = 0.0
        self.progress_checkpoint_at = 0.0
        self.completed_iterations = 0
        self.consecutive_errors = 0
        self.consecutive_tick_errors = 0  # consecutive planning ticks that raised
        self.planning_fault: str | None = None  # set after persistent planning-tick exceptions
        self.health_faults = 0  # LLM health stops since the last planning tick that returned
        self.unsettled = []  # detached finished workers not yet parsed and settled
        from .decision_rule_profiles import a5x_decision_rules
        from .execution.ready_pool import ReadyPool
        self.standby_slots = _standby_slots(pool, asynchronous=self.runner.asynchronous)
        self.ready_pool = ReadyPool(archive.root) if tranches.adaptive and a5x_decision_rules() else None
        self.repeat_evidence = None
        self.last_repeat_anchor = None
        if self.ready_pool is not None and self.ready_pool.path.exists():
            self.ready_pool.recover(tranches.ledger._read_view())
        if self.ready_pool is not None and round_id:
            for evidence in archive.iter_records(EvidenceSummary, copy_records=False):
                self._remember_repeat_evidence(evidence)
        # Measured in this controller process: planning decision durations and finished
        # GPU launch runtimes per method family (``_standby_requested``).
        self.decision_seconds: collections.deque = collections.deque(maxlen=RUNTIME_ESTIMATE_WINDOW)
        self.family_runtime_s: dict[str, collections.deque] = {}
        # Wall-clock starts of recent planning decisions (``capacity.decision_interval_s``).
        from .execution.capacity import DECISION_CYCLE_WINDOW
        self.decision_starts: collections.deque = collections.deque(maxlen=DECISION_CYCLE_WINDOW + 1)
        self.planning_started_at: float | None = None
        # Launches whose first-lease extension was decided (``first_lease.extend_without_finals``).
        self.first_lease_checked: set[str] = set()

    # ------------------------------------------------------------------ loop
    def run(self) -> None:
        from .identity import ContextIntegrityError
        from .llm.auth_health import AuthenticationHealthStop
        from .llm.context_health import ContextHealthStop
        from .llm.local_server import LocalServerExited
        print(f"[trex_controller] tranche loop planning_mode="
              f"{'async' if self.runner.asynchronous else 'sync'}", flush=True)
        try:
            while True:
                # Clear before inspecting state. Completion during this iteration
                # stays signalled until wait(), so there is no lost wake-up.
                self.wake_event.clear()
                try:
                    if self._iteration() == "stop":
                        break
                    self.consecutive_errors = 0
                except (AuthenticationHealthStop, ContextHealthStop, ContextIntegrityError, LocalServerExited,
                        SettlementIntegrityError):
                    raise
                except Exception as exc:  # noqa: BLE001 - recorded; bounded by MAX_CONSECUTIVE_LOOP_ERRORS
                    self.consecutive_errors += 1
                    _record_controller_error(self.archive, tick_id=f"tick{self.round_id:03d}_loop",
                                             phase="loop_iteration", error=exc)
                    print(f"[loop_error] {type(exc).__name__}: {exc} "
                          f"({self.consecutive_errors}/{MAX_CONSECUTIVE_LOOP_ERRORS} consecutive)", flush=True)
                    if self.consecutive_errors >= MAX_CONSECUTIVE_LOOP_ERRORS:
                        raise
                self.wake_event.wait(min(self.loop_config.poll_interval_seconds,
                                         max(0.0, self.planning_deadline - time.time())))
        finally:
            from .execution import cutoff
            if cutoff.enabled(self.tranches.config):
                # Async response arrival during worker cleanup cannot authorize work.
                os.environ["TREX_PLANNING_DEADLINE_EPOCH"] = str(time.time())
            self._exit_records()

    def close_allocation(self, *, deadline: float, reason: str, stop_provider_calls: bool = False,
                         budget_exhausted: bool = False):
        """Freeze readout inputs only after both worker and decision writers settle.

        Called after the worker cleanup, with dispatch already closed. Reserve the
        existing per-slot settlement margin for checkpoint/cutoff I/O. A decision
        that outlives that boundary makes readout provisional, never falsely final.
        After an operator stop no decision can authorize work, so ``stop_provider_calls``
        first ends a provider call still in flight (``trex.llm.provider_calls``): the
        decision then ends as a failed call with unknown cost instead of outliving the cutoff.
        """
        from .execution import cutoff
        if stop_provider_calls and self.runner.busy:
            from .llm.provider_calls import stop_all
            if stopped := stop_all():
                print(f"[controller_shutdown] stopped {stopped} provider call(s) in flight", flush=True)
            from .llm.local_server import stop_owned_server
            if stop_owned_server():
                print("[controller_shutdown] stopped owned local model server for in-flight HTTP call", flush=True)
        self.runner.join_until(deadline - _worker_settlement_reserve(self.pool))
        finished = self.runner.collect()
        if finished is not None:
            job, _, error = finished
            if error is not None:
                _record_controller_error(self.archive, tick_id=job["tick_id"],
                                         phase="decision_at_cutoff", error=error)
        unresolved = dict(self.runner.job) if self.runner.busy else None
        if unresolved is not None:
            unresolved.pop("result_count_at_start", None)  # In-flight comparison, not restart state.
        from .proton.preparation import shutdown as shutdown_preparation
        auxiliary = shutdown_preparation(self.tranches, deadline=deadline - 5.0)
        if auxiliary["errors"]:
            _record_controller_error(self.archive, tick_id=f"tick{self.round_id:03d}_loop",
                phase="auxiliary_at_cutoff", error=RuntimeError(str(auxiliary["errors"])))
        from .execution import allocation_accounting
        allocation = allocation_accounting.summary(self.tranches.ledger.read())
        elapsed = (allocation["elapsed_wall_h"] if allocation is not None else
            self.elapsed_offset_h + (time.monotonic() - self.started_monotonic) / 3600.0)
        _write_stop_checkpoint(self.archive, target_id=self.target.target_id, round_id=self.round_id,
            elapsed_wall_h=elapsed, maximum_wall_hours=self.args.max_wall_h,
            worker_gpu_count=self.worker_gpu_count, latest_state=self.latest_state)
        return cutoff.finish(self.tranches, deadline=deadline, reason=reason,
                             budget_exhausted=budget_exhausted, unresolved_decision=unresolved)

    def _exit_records(self) -> None:
        """At any loop exit, normal or raised: finished workers not yet settled are
        settled (the outer cleanup drains only the pool, whose slots were already freed), and
        a decision still running is recorded. Neither raises over an exiting error.

        The campaign's elapsed time is captured first, before settlement
        retries and the worker drain, and written as the stop cutoff (resume and final SU)."""
        try:
            _write_stop_checkpoint(
                self.archive, target_id=self.target.target_id, round_id=self.round_id,
                elapsed_wall_h=self.elapsed_offset_h + (time.monotonic() - self.started_monotonic) / 3600.0,
                maximum_wall_hours=self.args.max_wall_h, worker_gpu_count=self.worker_gpu_count,
                latest_state=self.latest_state)
        except Exception as exc:  # noqa: BLE001 - recorded; the periodic checkpoint remains
            _record_controller_error(self.archive, tick_id=f"tick{self.round_id:03d}_loop",
                                     phase="stop_checkpoint_at_exit", error=exc)
        if self.unsettled:
            try:
                self._settle()
            except Exception as exc:  # noqa: BLE001 - recorded; the worker drain and restart recovery follow
                _record_controller_error(self.archive, tick_id=f"tick{self.round_id:03d}_loop",
                                         phase="settle_at_exit", error=exc)
        if self.unsettled:
            # What this process leaves unsettled, with each typed error (restart recovery
            # settles a pending one and refuses one the ledger rejected).
            try:
                message = "; ".join(
                    f"{getattr(getattr(slot, 'cand', None), 'candidate_id', '?')}: "
                    f"{getattr(slot, 'settlement_error', '') or 'settlement pending on storage'}"
                    for slot in self.unsettled)
                print(f"[unsettled_at_exit] {message}", flush=True)
                self.archive.record_controller_error(tick_id=f"tick{self.round_id:03d}_loop",
                                                     phase="unsettled_at_exit", error=RuntimeError(message))
            except Exception as exc:  # noqa: BLE001 - recording never turns exit into a failure
                print(f"[controller_error_archive_failed] {type(exc).__name__}", flush=True)
        if self.runner.busy:
            message = (f"{self.runner.job['tick_id']} still running at loop exit; "
                       "its approved launches stay reserved for drain/restart")
            print(f"[decision_abandoned] {message}", flush=True)
            try:  # the abandoned decision is part of the run record, not only the log
                self.archive.record_controller_error(tick_id=self.runner.job["tick_id"],
                                                     phase="decision_abandoned_at_exit",
                                                     error=RuntimeError(message))
            except Exception as exc:  # noqa: BLE001 - recording never turns exit into a failure
                print(f"[controller_error_archive_failed] {type(exc).__name__}", flush=True)

    def _iteration(self):
        tranches = self.tranches
        state = tranches.ledger.read()
        # A detached worker whose settlement is pending (``unsettled``, e.g. an
        # advisory observation the barrier does not hold) holds the exit like a busy one.
        if ((tranches.config["mode"] == "fixed_qualification" or state.get("scientific_stop_requested"))
                and not any(slot.busy for slot in self.pool) and not self.unsettled
                and all(b["batch_sealed"] for b in state["batches"].values())):
            # A settled closure (administrative_no_budget) never holds this exit.
            tranches.quarantine_settled_incompletes()
            # This exit means "admitted L drained", not "planning may run".
            # Tau-calibration repeats are committed with their block and drain like L.
            from .execution import cutoff
            if cutoff.drained(tranches, tranches.ledger.read()):
                print("[sequence_tranche] fixed qualification wave and admitted L drained", flush=True)
                return "stop"
        _check_llm_health(self, tranches)
        _require_owned_local_server(self.archive, tick_id=f"tick{self.round_id:03d}_loop")
        maximum = self.loop_config.maximum_iterations
        if maximum is not None and self.completed_iterations >= maximum:
            print(f"[trex_controller] bounded loop completed {self.completed_iterations} iteration(s); "
                  "draining workers", flush=True)
            return "stop"
        self.completed_iterations += 1
        elapsed_h = self.elapsed_offset_h + (time.monotonic() - self.started_monotonic) / 3600.0
        if elapsed_h >= self.args.max_wall_h or not dispatch_open():
            print(f"[trex_controller] max wall reached ({elapsed_h:.2f} h); draining remaining workers and exit",
                  flush=True)
            return "stop"

        # 1. Reap finished workers; the lease is the only bound on running work.
        self.observe("io")
        # A finished worker's slot takes queued work before its output is parsed and
        # archived (from a detached copy).
        self._detach_finished()
        running = [slot for slot in self.pool if slot.busy]
        if self.unsettled:
            self._refill_before_settlement()
        self._settle()
        self._supervise_running(running)
        self._extend_first_leases()
        self._stop_on_settlement_error()
        # 2. Wall-clock progress checkpoint (no evidence recomputation).
        self._checkpoint(elapsed_h)
        # 3. Ledger maintenance; queue admitted L, observations and approved launches.
        tranches.maintain()
        tranches.queue_evaluations(self.pending)
        if tranches.adaptive and not self.runner.busy:
            # Outbox replay (approved but not yet archived launches) runs only while no
            # decision is in flight: a tick appends its LaunchDecision rows just after
            # committing the approval, and replaying in between would duplicate them.
            from .execution.campaign_runtime import queue_approved_generation
            queue_approved_generation(tranches, self.pending)
        # 4. A finished LLM decision adds its approved launches to the queue.
        self._collect_decision()
        # 5. Admitted L first, then the rest of the queue.
        self._dispatch_ready_L()
        if self.llm_stop is not None:
            # During an LLM outage only admitted L and running leases proceed.
            if tranches.outage_drain_complete(busy=any(slot.busy for slot in self.pool)):
                print(f"[planning_stop] admitted L drained; planning stopped ({self.llm_stop}); exiting", flush=True)
                return "stop"
            return None
        self._dispatch_pending()
        # Use a free worker before building the next snapshot, so the roles see the started batch.
        self._dispatch_standby()
        # 6. Control review or planning tick.
        if self._decide(elapsed_h) == "stop":
            return "stop"
        # 7. A synchronous decision finished above: queue and dispatch what it approved.
        self._collect_decision()
        self._dispatch_pending()
        # Collect grants returned synchronously, or by a provider that just finished.
        self._dispatch_standby()
        self._idle_backfill()
        self.observe("awaiting_llm" if self.runner.busy else None)
        return None

    # ------------------------------------------------------------------ steps
    def _detach_finished(self) -> None:
        """Copies of the finished workers for parsing; their pool slots are freed now.

        Parsing and archiving every finished worker (archive scans, PDB identity, ledger
        writes) before any dispatch would leave the freed GPUs idle. Each copy is
        parsed and settled exactly once. Adaptive mode only: there the charge is
        the resource watcher's measured process interval, not the reap time, so detaching
        does not change it; fixed qualification charges the reap time and keeps reap-then-dispatch order.
        The copies wait in ``unsettled`` (not a local) until ``_settle`` handled them.
        A slot whose resource watcher is still ending the worker's process group
        (the leader exited first) keeps its GPU until the group is gone; it is detached on a later pass."""
        if not self.tranches.adaptive:
            return
        for slot in self.pool:
            if slot.busy and slot.is_done():
                watcher = getattr(slot.proc, "_trex_resource_watch", None)
                if watcher is not None:
                    watcher.join(timeout=0.5)
                    if watcher.is_alive():
                        continue
                family = getattr(slot.cand, "method_family", None)
                if family and slot.launched_at and slot.gpu_id != "cpu":
                    self.family_runtime_s.setdefault(
                        family, collections.deque(maxlen=RUNTIME_ESTIMATE_WINDOW)).append(time.time() - slot.launched_at)
                self.unsettled.append(dc_replace(slot, archived_result_ids=set(slot.archived_result_ids)))
                slot.free()

    def _extend_first_leases(self) -> None:
        """A clamped first lease whose launch has no final shortly before its cap gets the GPU-h the
        Supervisor approved (``first_lease``), after this pass parsed the running outputs."""
        if not self.tranches.adaptive:
            return
        from .execution.first_lease import extend_without_finals
        running = [slot for slot in self.pool if slot.busy and not slot.is_done()]
        try:
            records = extend_without_finals(self.tranches.ledger, running, self.first_lease_checked)
        except Exception as exc:  # noqa: BLE001 - an extension is optional; the run continues
            # The launch that failed is already in first_lease_checked, so it keeps its shortened
            # cap and is not retried; the other launches are checked on the next pass.
            print(f"  [first_lease_error] {type(exc).__name__}: {exc}"[:400], flush=True)
            return
        for record in records:
            print(f"  [first_lease] {record}"[:400], flush=True)

    def _refill_before_settlement(self) -> None:
        # Newly published finals may not have reached the in-memory dispatch queue.
        gpu_free = sum(slot.gpu_id != "cpu" and not slot.busy for slot in self.pool)
        if gpu_free > sum(cid.startswith("tranche_L_") for cid in self.pending):
            self.tranches.queue_evaluations(self.pending)
        self._dispatch_queued()

    def _supervise_running(self, running) -> None:
        options = dict(archive=self.archive, target=self.target, auto_chain_sequence=self.chain_seq_ref,
                       dependencies=self.worker_supervision, campaign_deadline=self.supervision_deadline,
                       adaptive_config=self.adaptive_timeouts)
        if not self.tranches.adaptive or self.tranches.config.get("evaluation_tail_policy") != "supervisor":
            supervise_worker_slots(running, **options)
            return
        # Parsing one generator can publish a batch while another GPU finishes.
        # Refill between workers; a replacement process gets its own supervision pass next tick.
        for slot, process in [(s, s.proc) for s in running]:
            detached = len(self.unsettled)
            self._detach_finished()
            if len(self.unsettled) > detached:
                self._refill_before_settlement()
            if slot.busy and slot.proc is process:
                supervise_worker_slots([slot], **options)

    def _settle(self) -> None:
        """Parse and settle the detached finished workers.

        Supervision frees each copy right after its parse attempt (a parse error is recorded
        there), so a copy still busy afterwards was not reached: an exception in dispatch or
        supervision, or a storage write that failed (SettlementPending),
        leaves it in ``unsettled`` and the next iteration retries it. Each output is still
        archived and settled once. A copy the ledger refused stays too, held
        with its ``settlement_error`` and never retried (``_stop_on_settlement_error``)."""
        if not self.unsettled:
            return
        try:
            supervise_worker_slots(self.unsettled, archive=self.archive, target=self.target,
                                   auto_chain_sequence=self.chain_seq_ref, dependencies=self.worker_supervision,
                                   campaign_deadline=self.supervision_deadline,
                                   adaptive_config=self.adaptive_timeouts)
        finally:
            self.unsettled = [slot for slot in self.unsettled if slot.busy]

    def _stop_on_settlement_error(self) -> None:
        """A worker the tranche ledger refused to settle stops the controller.

        Supervision recorded the error once and held the worker with its typed reason, never
        as a parse failure. Here its GPU slot is released (its copy joins ``unsettled``) and the
        loop stops at once, as a restart refuses it ("Cannot resume ... not settled in the
        tranche ledger"): retrying cannot settle it, and its open obligation or batch would keep
        every drain from completing. The exit records it; the worker drain stops the others."""
        for slot in self.pool:
            if slot.busy and getattr(slot, "settlement_error", ""):
                self.unsettled.append(dc_replace(slot, archived_result_ids=set(slot.archived_result_ids)))
                slot.free()
        held = [slot for slot in self.unsettled if getattr(slot, "settlement_error", "")]
        if held:
            raise SettlementIntegrityError(
                "Finished worker(s) not settled in the tranche ledger: " + "; ".join(
                    f"{slot.cand.candidate_id}: {slot.settlement_error}" for slot in held)
                + "; the controller stops (a restart refuses to resume until the ledger is repaired)")

    def _checkpoint(self, elapsed_h: float) -> None:
        result = refresh_progress_checkpoint(
            ProgressCheckpointRequest(
                archive=self.archive, target=self.target, worker_slots=self.pool,
                pending_candidate_ids=self.pending, live_tick_config=self.cfg, round_id=self.round_id,
                elapsed_wall_hours=elapsed_h, maximum_wall_hours=self.args.max_wall_h,
                elapsed_offset_hours=self.elapsed_offset_h,
                controller_started_monotonic=self.started_monotonic,
                worker_gpu_count=self.worker_gpu_count, latest_state=self.latest_state,
                last_checkpoint_at=self.progress_checkpoint_at,
                interval_seconds=self.loop_config.progress_checkpoint_interval_seconds,
                # The detached copies awaiting settlement count in flight (not as busy).
                unsettled_slots=self.unsettled),
            self.checkpoint_dependencies)
        self.progress_checkpoint_at = result.last_checkpoint_at
        self.latest_state = result.latest_state

    def _dispatch(self, queue: list[str], candidates_by_id: dict, label: str) -> int:
        try:
            return _dispatch_pending_to_free_slots(
                self.pool, queue, candidates_by_id, archive=self.archive, target=self.target,
                target_pdb=self.args.target_pdb, archive_root=self.args.archive_root, round_id=self.round_id,
                dispatch_fn=self.dispatch_candidate, dispatch_retries=self.dispatch_retries,
                dispatch_defer_seen=self.dispatch_defer_seen)
        except Exception as exc:  # noqa: BLE001 - one failed dispatch pass never stops the loop
            print(f"  [dispatch_loop_err][{label}] {type(exc).__name__}: {exc}", flush=True)
            _record_controller_error(self.archive, tick_id=f"tick{self.round_id:03d}_dispatch",
                                     phase=f"dispatch_{label}", error=exc)
            return 0

    def _dispatch_ready_L(self) -> None:
        if not self.pending or all(slot.busy for slot in self.pool):
            return
        # Admitted L, evaluator canaries and committed tau-calibration repeats
        # (dispatch_order priority 0) go before planning.
        candidates_by_id = {c.candidate_id: c for c in self.archive.iter_records(ActionCandidate)}
        ready_eval = self.tranches.canonical_priority_ids(self.pending, candidates_by_id)
        if not ready_eval:
            return
        ready = set(ready_eval)
        rest = [cid for cid in self.pending if cid not in ready]
        try:
            self._dispatch(ready_eval, candidates_by_id, "ready_L")
        finally:
            self.pending[:] = ready_eval + rest
        self.observe("io")

    def _dispatch_pending(self) -> None:
        if not self.pending or all(slot.busy for slot in self.pool):
            return
        self._dispatch(self.pending, {c.candidate_id: c for c in self.archive.iter_records(ActionCandidate)},
                       "pending")

    def _dispatch_queued(self) -> None:
        """Dispatch already-queued work as step 5 does: admitted L first, then, unless
        an LLM outage stopped new generation, the rest of the queue."""
        self._dispatch_ready_L()
        if self.llm_stop is None:
            self._dispatch_pending()

    def _idle_backfill(self) -> None:
        """Free workers with an empty queue (no admitted L, canary,
        observation or approved launch) each start one canonical L of an unevaluated final
        (``TrancheController.idle_backfill``). Runs after planning had its turn, only while
        the campaign plans (adaptive mode, no LLM outage, provider authority left): a
        stopped or exhausted campaign drains and ends without backfill."""
        from .execution.cpu_workers import gpu_slots
        free = sum(not slot.busy for slot in gpu_slots(self.pool))
        if not free or self._gpu_pending() or not self.tranches.adaptive or self.llm_stop is not None:
            return
        from .execution.provider_budget import ProviderBudget
        if ProviderBudget(self.archive.root).exhausted():
            return
        if self.tranches.idle_backfill(free):
            self.tranches.queue_evaluations(self.pending)
            self._dispatch_ready_L()

    def _remember_repeat_evidence(self, evidence) -> None:
        """Publish only after the archive append; restart replays the same evidence stream."""
        from .execution.su_repeat import record_su_publication
        if evidence.target_id == self.target.target_id:
            anchor = record_su_publication(self.tranches, evidence)
            self.repeat_evidence = (evidence, anchor) if anchor else None

    def _dispatch_standby(self) -> None:
        """Fill otherwise free GPU slots from the ranked pool, then one confirmed SU repeat, then,
        while a decision is in flight and nothing was queued, one idle fill per remaining free
        worker (``idle_fill``)."""
        pool = self.ready_pool
        if pool is None or self.llm_stop is not None or self.runner._outcome is not None:
            return
        publication = self.repeat_evidence
        can_repeat = publication is not None and publication[1] != self.last_repeat_anchor
        if not pool and publication is None:
            return
        from .execution.cpu_workers import gpu_slots
        queued = len(self._gpu_pending())
        room = sum(not slot.busy for slot in gpu_slots(self.pool)) - queued
        if room <= 0:
            return
        from .execution.provider_budget import ProviderBudget
        if ProviderBudget(self.archive.root).exhausted():
            return
        from .execution.control_actions import ActionRejected, apply_standby
        from .execution.campaign_runtime import queue_approved_generation
        if pool:
            state = self.tranches.ledger._read_view()
            pool.prune(state)
            if state['evaluator_health'] != 'healthy':
                return
        committed_ids = []
        while room > 0 and pool:
            item = pool.first()
            if item is None:
                break
            cid = item.candidate.candidate_id
            try:
                launch = apply_standby(self.tranches, item)
            except ActionRejected as exc:
                pool.discard(item)
                print(f"  [standby] {cid} ({item.tick_id}) declined: {exc.code}: {exc.reason}"[:400], flush=True)
                continue
            if launch is None:
                break  # The common barrier deferred this offer and all lower ranks.
            committed_ids.append(launch.candidate_id)
            pool.discard(item)
            room -= 1
            print(f"  [standby] {cid} from {item.tick_id}, rank {item.decision.global_rank}, {item.tier}", flush=True)
        if room and not pool and can_repeat:
            from .execution.su_repeat import try_su_repeat
            evidence, anchor = publication
            repeat = try_su_repeat(self.tranches, evidence, tick_id=evidence.tick_id)
            if repeat is not None:
                committed_ids.append(repeat.candidate_id)
                self.last_repeat_anchor = anchor
                print(f"  [su_repeat] {repeat.candidate_id} from SU result {self.last_repeat_anchor}", flush=True)
        planning_waits = time.time() < getattr(self, "retry_planning_at", 0.0)  # a failed decision waits to retry
        if room and not pool and not queued and publication is not None and (self.runner.busy or planning_waits):
            # While a decision is in flight or a failed one waits to retry, nothing was queued and no
            # standby offer remains: one fill per free worker. Between decisions the next decision's
            # launches go first.
            from .execution.idle_fill import try_idle_fill
            evidence = publication[0]
            while room > 0:
                fill = try_idle_fill(self.tranches, evidence, tick_id=evidence.tick_id)
                if fill is None:
                    break
                committed_ids.append(fill.candidate_id)
                room -= 1
                print(f"  [idle_fill] {fill.candidate_id}: {fill.system_reason}"[:400], flush=True)
        if committed_ids:
            # The ledger outbox recovers every committed launch after an interrupted poll.
            queue_approved_generation(self.tranches, self.pending, candidate_ids=committed_ids)
            self._dispatch_pending()

    def _gpu_pending(self):
        cpu_batches = self.tranches.ledger.native_cpu_resources()
        return [cid for cid in self.pending if cid not in cpu_batches]

    def _planning_pool(self) -> list:
        """The pool as planning sees it. A worker running an idle-backfill L counts as
        free: it frees within one L attempt and queued launches dispatch before any further
        backfill, so backfill never lowers the slots a planning tick may fill or keeps a due
        review from folding into planning."""
        from .execution.cpu_workers import gpu_slots
        pool = gpu_slots(self.pool)
        running = self.tranches.idle_backfill_running()
        if not running:
            return pool
        return [_WorkerSlot(slot_id=slot.slot_id, gpu_id=slot.gpu_id)
                if slot.busy and slot.cand is not None
                and slot.cand.config_delta.get("tranche_obligation_id") in running else slot
                for slot in pool]

    def _decide(self, elapsed_h: float):
        from .execution.tranches import drain_complete
        tranches = self.tranches
        barrier = tranches.ledger.barrier()
        self.observe(None)
        folded: dict = {}
        if tranches.adaptive:
            from .execution.campaign_runtime import mark_review_attempt, review_schedule
            from .execution.provider_budget import ProviderBudget
            provider_exhausted = ProviderBudget(self.archive.root).exhausted()
            if not provider_exhausted and not self.runner.busy:
                schedule = review_schedule(tranches, self.pool)
                if schedule["unchanged"]:
                    # Nothing new and the lease is not ending: reset the timer, no LLM call.
                    mark_review_attempt(tranches, schedule["unchanged"], outcome="skipped_unchanged")
                due = schedule["due"]
                if due and _fold_review_into_planning(pool=self._planning_pool(), pending=self._gpu_pending(), barrier=barrier,
                                                      mode=tranches.config["mode"], task_barrier_active=False):
                    # A worker is free, so this loop plans; that tick is the review.
                    folded, self.planning_hold = schedule["signatures"], None
                    print(f"  [scientific_review] {len(due)} due review(s) folded into this planning tick",
                          flush=True)
                elif due:
                    # Ready L does not postpone a due review (a lease may expire first).
                    self._start_review(due, elapsed_h, schedule["signatures"])
                    return None
            if provider_exhausted:
                if not any(slot.busy for slot in self.pool) and not self.pending and not self.runner.busy:
                    # Ending the campaign is a drain question, not a planning one.
                    if not drain_complete(barrier):
                        # Typed wait (operator resolves) instead of ending the campaign.
                        tranches.record_wait_state(tranches.wait_state(busy=False, pending=self.pending,
                                                                       provider_exhausted=True))
                        return None
                    print("[campaign] provider authority exhausted; approved work drained", flush=True)
                    return "stop"
                return None
        # Nothing running or queued while the barrier blocks planning is a typed
        # wait state (canary / operator receipts resolve it), never a RuntimeError.
        tranches.record_wait_state(tranches.wait_state(busy=any(slot.busy for slot in self.pool),
                                                       pending=self.pending))
        # `blocks_planning` is safety-only; fixed qualification never plans.
        if tranches.config["mode"] == "fixed_qualification" or barrier["blocks_planning"]:
            return None
        if not self.runner.busy and not self._start_planning(elapsed_h, folded) and folded:
            # The folded review's planning tick did not start (e.g. the
            # transport-failure wait); the due review runs on its own instead of being lost.
            self._start_review(list(folded), elapsed_h, folded)
        return None

    def _start_review(self, due: list[str], elapsed_h: float, signatures: dict) -> None:
        self.round_id += 1
        tick_id, tick_int = f"tick{self.round_id:03d}_control", self.round_id
        now = time.time()
        remaining_h = max(0.0, (self.planning_deadline - now) / 3600)
        busy = sum(slot.busy for slot in self.pool)
        # As planning sees it; with the detached copies awaiting settlement and the family load.
        inflight_gpu_h = _inflight_gpu_h([*self.pool, *self.unsettled], now)
        current_work = _current_work_snapshot(
            self.pool, self.pending, {c.candidate_id: c for c in self.archive.iter_records(ActionCandidate, copy_records=False)})
        # The review may stop a pending standby launch.
        standby = self.ready_pool.subjects() if self.ready_pool else ()

        def call():
            return run_live_tick(self.archive, self.target, tick_id=tick_id, tick_id_int=tick_int,
                                 elapsed_wall_h=elapsed_h, remaining_wall_h=remaining_h, pending_children=busy,
                                 cfg=self.cfg, available_slots_override=0, control_review_only=True,
                                 inflight_gpu_h=inflight_gpu_h, current_work=current_work,
                                 review_batch_ids=tuple(due), **({"standby": standby} if standby else {}),
                                 on_published_evidence=self._remember_repeat_evidence if self.ready_pool is not None else None)

        self.observe("awaiting_llm")
        self.runner.start({"kind": "review", "tick_id": tick_id, "batch_ids": list(due),
                           "signatures": dict(signatures)}, call)

    def _start_planning(self, elapsed_h: float, folded: dict) -> bool:
        """Start a planning tick; False when none started (the caller then
        runs a folded review on its own)."""
        pool, pending = self.pool, self.pending
        from .execution.cpu_workers import gpu_slots
        gpu_pool, gpu_pending = gpu_slots(pool), self._gpu_pending()
        # Committed AF2 has dispatch priority. It may overlap the one planning call
        # that selects work for after the initial evaluations.
        eval_lookahead = (self.tranches.config.get("evaluation_tail_policy") == "supervisor" and self.runner.asynchronous
                          and bool(gpu_pending) and all(cid.startswith("tranche_L_") for cid in gpu_pending))
        if (len(gpu_pending) >= len(gpu_pool) and not eval_lookahead) or time.time() < self.retry_planning_at:
            return False
        busy = sum(slot.busy for slot in pool)
        results = sum(1 for r in self.archive.iter_records(ResultRecord, copy_records=False) if r.target_id == self.target.target_id)
        if _should_pause_initial_no_evidence_prefetch(completed_children=results, busy_count=sum(s.busy for s in gpu_pool),
                                                      pool_size=len(gpu_pool)):
            return False
        # Free slots minus queued work, or one lookahead launch.
        refill_n = _campaign_refill_slots(pool_size=len(gpu_pool),  # backfill L counts as free
                                             free_slots=sum(not s.busy for s in self._planning_pool()),
                                             pending_count=len(gpu_pending))
        if refill_n == 0 and eval_lookahead:
            refill_n = 1
        if refill_n <= 0:
            return False
        # After a valid tick that approved nothing, re-plan only on a planning-relevant
        # state change or after the bounded hold; reaping and dispatch continue meanwhile.
        signature = _tranche_planning_signature(self.archive, self.target, pool, pending, self.tranches)
        if (self.planning_hold is not None and self.planning_hold["signature"] == signature
                and time.time() < self.planning_hold["until"]):
            return False
        self.planning_hold = None
        self.round_id += 1
        tick_id, tick_int = f"tick{self.round_id:03d}", self.round_id
        now = time.time()
        # Backfill can trigger planning, but it still occupies a physical GPU.
        standby_requested = _standby_requested(
            running=[(slot.cand.method_family, slot.launched_at) for slot in gpu_pool
                     if slot.busy and slot.cand is not None],
            decision_s=_median(self.decision_seconds),
            family_runtime_s={family: _median(runs) for family, runs in self.family_runtime_s.items() if runs},
            free_slots=sum(not slot.busy for slot in gpu_pool), pending_count=len(gpu_pending),
            refill_n=refill_n, standby_slots=self.standby_slots, now=now)
        print(f"\n[trex_controller] ===== round {self.round_id} (elapsed {elapsed_h:.2f} h, "
              f"busy={busy}/{len(pool)}, queued={len(pending)}, refill={refill_n}"
              + (f", standby_requested={standby_requested}" if self.standby_slots else "") + ") =====", flush=True)
        # Running workers' compute counts toward the time since the last new SU; so does a
        # detached finished worker's until it is settled.
        inflight_gpu_h = _inflight_gpu_h([*pool, *self.unsettled], now)
        candidates = {c.candidate_id: c for c in self.archive.iter_records(ActionCandidate, copy_records=False)}
        current_work = _current_work_snapshot(pool, pending, candidates)
        remaining_h = max(0.0, min(self.args.max_wall_h - elapsed_h, (self.planning_deadline - now) / 3600))
        capacity = None
        if self.standby_slots:
            from .execution.capacity import capacity_until_next_decision, decision_interval_s
            expected_s = decision_interval_s(self.decision_starts)
            capacity = capacity_until_next_decision(
                expected_s=expected_s, gpu_pool=gpu_pool, pending=gpu_pending, candidates=candidates,
                state=self.tranches.ledger._read_view() if expected_s is not None else None, now=now)
        self.decision_starts.append(now)

        standby = self.ready_pool.subjects() if self.ready_pool else ()

        def call():
            return run_live_tick(self.archive, self.target, tick_id=tick_id, tick_id_int=tick_int,
                                 elapsed_wall_h=elapsed_h, remaining_wall_h=remaining_h, pending_children=busy,
                                 cfg=self.cfg, available_slots_override=refill_n, inflight_gpu_h=inflight_gpu_h,
                                 current_work=current_work, review_batch_ids=tuple(folded),
                                 standby=standby, on_published_evidence=self._remember_repeat_evidence if self.ready_pool is not None else None,
                                 **({"standby_slots": self.standby_slots, "standby_requested": standby_requested,
                                     "capacity": capacity} if self.standby_slots else {}))

        self.observe("awaiting_llm")
        self.planning_started_at = time.monotonic()
        self.runner.start({"kind": "planning", "tick_id": tick_id, "folded_review": list(folded),
                           "signatures": dict(folded), "result_count_at_start": signature[0]}, call)
        return True

    def _collect_decision(self) -> None:
        finished = self.runner.collect()
        if finished is None:
            return
        job, summary, error = finished
        if error is not None and not isinstance(error, Exception):
            raise error
        from .execution.campaign_runtime import mark_review_attempt
        tranches, tick_id = self.tranches, job["tick_id"]
        if job["kind"] == "review":
            outcome = "incomplete"
            if error is not None:
                print(f"[scientific_review] {type(error).__name__}: {error}; existing leases remain authoritative",
                      flush=True)
                _record_controller_error(self.archive, tick_id=tick_id, phase="scientific_review", error=error)
            else:
                outcome = "valid" if summary.get("valid") else "invalid_or_unavailable"
            mark_review_attempt(tranches, job["batch_ids"], outcome=outcome, tick_id=tick_id,
                                signatures=job["signatures"])
            return
        started = getattr(self, "planning_started_at", None)
        if started is not None:
            self.decision_seconds.append(time.monotonic() - started)
            self.planning_started_at = None
        if job["folded_review"]:  # the folded review was attempted by this tick
            mark_review_attempt(tranches, job["folded_review"], outcome="folded_into_planning_tick", tick_id=tick_id,
                                signatures=job["signatures"])
        if self.ready_pool is not None and self.ready_pool.path.exists():
            self.ready_pool.recover(self.tranches.ledger._read_view())
        if error is not None:
            _record_controller_error(self.archive, tick_id=tick_id, phase="live_tick", error=error)
            print(f"  [live_tick exception] {type(error).__name__}: {error}", flush=True)
            self.llm_stop = self.llm_stop or _context_integrity_stop(error, self.archive, tranches)
            # Persistent planning-tick errors are a planning fault, not an LLM outage: the
            # campaign keeps dispatching approved, standby and backfill work, and planning
            # is retried with a doubling delay until a tick returns.
            self.consecutive_tick_errors += 1
            retry_s = DECISION_RETRY_S
            if self.llm_stop is None and self.consecutive_tick_errors >= MAX_CONSECUTIVE_LOOP_ERRORS:
                fault = (f"planning_tick_errors: {self.consecutive_tick_errors} consecutive planning-tick "
                         f"exceptions; last {type(error).__name__}: {error}")
                if getattr(self, "planning_fault", None) is None:
                    _record_planning_fault(self.archive, fault)
                self.planning_fault = fault
                retry_s = min(PLANNING_FAULT_MAX_RETRY_S,
                              DECISION_RETRY_S * 2 ** (self.consecutive_tick_errors - MAX_CONSECUTIVE_LOOP_ERRORS + 1))
                print(f"[planning_fault] {fault}; dispatch continues, planning retried in {retry_s:.0f}s", flush=True)
            self.retry_planning_at = time.time() + retry_s
            _check_llm_health(self, tranches)  # may lengthen the wait; never stops dispatch
            if self.llm_stop is None:
                # Launches the tick recorded before it raised are queued, as on success.
                self._queue_launches(tick_id)
            return
        self.consecutive_tick_errors = 0  # a planning tick that returned resets the count
        if getattr(self, "planning_fault", None) is not None:
            print(f"[planning_fault] cleared: {tick_id} returned after {self.planning_fault}", flush=True)
            self.planning_fault = None
        # A tick that returned is accepted; a health stop seen now only delays the next tick. The
        # back-off grows while health stops continue (a failed call can still return a tick) and
        # resets once a tick returns without a new one.
        faults = getattr(self, "health_faults", 0)
        _check_llm_health(self, tranches)
        if getattr(self, "health_faults", 0) == faults:
            self.health_faults = 0
        if self.llm_stop is not None:
            return
        self.latest_state = (summary.get("evidence") or {}).get("state_label", self.latest_state)
        new_ids = self._queue_launches(tick_id)
        if not new_ids:
            from .execution.tranche_controller import replan_after_s
            cause = _zero_approval_cause(summary)
            if _zero_approval_hold_applies(summary):
                signature = _tranche_planning_signature(
                    self.archive, self.target, self.pool, self.pending, tranches)
                # The first signature member counts this target's results. Use this
                # same snapshot for the hold so a concurrent result cannot be absorbed.
                if signature[0] == job["result_count_at_start"]:
                    hold_s = replan_after_s(tranches.config)
                    self.planning_hold = {"signature": signature, "until": time.time() + hold_s}
                    print(f"  [planning_backoff] zero approvals{cause}; next planning tick on state change or in "
                          f"{hold_s:.0f}s", flush=True)
                else:
                    self.planning_hold = None
                    print("  [planning_retry] new results arrived during planning; reconsider at the next poll",
                          flush=True)
            elif _decision_transport_failed(summary):
                # A transport failure (no output) can recur at once; keep the wait (or a longer
                # health back-off already set above).
                self.retry_planning_at = max(getattr(self, "retry_planning_at", 0.0), time.time() + DECISION_RETRY_S)
                print(f"  [planning_retry] zero approvals{cause} after a model call returned no output; "
                      f"next planning tick in {DECISION_RETRY_S:.0f}s", flush=True)
            else:
                # An invalid model output re-plans at the next poll (no wait).
                print(f"  [planning_retry] zero approvals{cause} after an invalid model output; "
                      "next planning tick at the next poll", flush=True)
        print(f"  state={(summary.get('evidence') or {}).get('state_label', '?')}  planned={len(new_ids)}  "
              f"queued_now={len(self.pending)}", flush=True)

    def _queue_launches(self, tick_id: str) -> list[str]:
        """Queue the launches a planning tick recorded; returns their candidate ids."""
        batches = self.tranches.ledger._read_view()["batches"] if self.ready_pool is not None else {}
        new_ids = []
        for launch in self.archive.iter_records(LaunchDecision, copy_records=False):
            if launch.tick_id != tick_id or not launch_status_is_selected(launch.status):
                continue
            batch = batches.get(launch.candidate_id)
            if batch and (batch.get("su_repeat_origin") or batch.get("dispatch_state") != "reserved"
                          or batch.get("stop_requested")):
                continue  # Already handled by the controller, or no longer available.
            new_ids.append(launch.candidate_id)
        for cid in new_ids:
            if cid not in self.pending:
                self.pending.append(cid)
        return new_ids


def _tranche_planning_signature(archive, target, pool, pending, tranches) -> tuple:
    """Planning-relevant state; a change ends a zero-approval backoff.

    Worker completions/dispatches, new results, the barrier, evaluator health,
    budget commitments, approved/rejected decisions and the tau blinding state
    (blinded completions, calibration receipts, tau freeze/unblinding) count;
    cost-only ledger revisions (incremental charges) do not.

    A launch's evaluation obligation becoming met is a planning trigger, so
    per-batch evidence readiness is part of the signature; without it a
    zero-approval backoff could outlive the evidence that would change the next
    decision."""
    state = tranches.ledger.read()
    barrier = tranches.ledger._barrier(state)
    results = sum(1 for r in archive.iter_records(ResultRecord, copy_records=False) if r.target_id == target.target_id)
    busy = tuple(sorted(slot.cand.candidate_id for slot in pool if slot.busy and slot.cand is not None))
    batches = tuple(sorted((bid, b["dispatch_state"], b["batch_sealed"],
                            tranches.ledger._launch_evidence(state, bid)["evidence_ready"])
                           for bid, b in state["batches"].items()))
    from .proton.blinding import planning_signature as tau_signature
    return (results, busy, tuple(pending), barrier["blocks_planning"], state["evaluator_health"],
            tuple(barrier.get("unacknowledged_overruns") or ()), batches,
            len(state.get("scientific_decisions", {})), bool(state.get("ph_reservation_release")),
            tau_signature(state))  # tau blinding: blinded completions, calibration receipt, freeze/unblinding


def _context_integrity_stop(exc, archive, tranches) -> str | None:
    """An internally inconsistent evidence view cannot be repaired by another tick.

    Reuse the existing planning-stop/mandatory-evaluation drain. Model reference
    validation remains card-local; only the typed internal snapshot error enters
    this path. Preserve a receipt so a clean drain is not reported as success.
    """
    from .identity import ContextIntegrityError
    if not isinstance(exc, ContextIntegrityError):
        return None
    reason = f"context_integrity: {exc}"
    _record_planning_stop(archive, reason)
    if tranches is None or not getattr(tranches, "adaptive", False):
        raise exc
    print(f"[context_integrity_stop] {reason}; admitted L keeps draining", flush=True)
    return reason


def _record_planning_stop(archive, reason: str) -> None:
    """The planning-stop receipt (``context_integrity_stop.json``); its reason names the cause.

    Written by the context-integrity stop. Repeated planning-tick exceptions do not
    stop planning; they are recorded in ``planning_fault.json`` and retried."""
    from .identity import atomic_json
    atomic_json(archive.root / "context_integrity_stop.json", {
        "status": "stopped", "reason": reason, "observed_at": time.time(),
        "scope": "planning and new generation stopped; admitted L drains",
    })


def _record_planning_fault(archive, reason: str) -> None:
    """Receipt of persistent planning-tick exceptions (``planning_fault.json``); the run continues."""
    from .identity import atomic_json
    atomic_json(archive.root / "planning_fault.json", {
        "status": "planning_retrying", "reason": reason, "observed_at": time.time(),
        "scope": "planning retried with a doubling delay; approved, standby and backfill work keep dispatching",
    })


def _check_llm_health(loop, tranches) -> None:
    """An LLM authentication or context health stop is a planning fault in an adaptive campaign.

    Planning is retried after a doubling delay (DECISION_RETRY_S up to PLANNING_FAULT_MAX_RETRY_S),
    recorded in ``planning_fault.json``; approved, standby, idle-fill and backfill work keep
    dispatching. The guards keep their evidence file per stop. Outside adaptive tranche mode the
    stop still propagates (``_llm_outage_stop``)."""
    if loop.llm_stop is not None:
        return
    reason = _llm_outage_stop(loop.guards, loop.archive, tranches)
    if reason is None:
        return
    loop.health_faults = getattr(loop, "health_faults", 0) + 1
    retry_s = min(PLANNING_FAULT_MAX_RETRY_S, DECISION_RETRY_S * 2 ** (loop.health_faults - 1))
    fault = f"llm_health: {reason}"
    if getattr(loop, "planning_fault", None) is None:
        _record_planning_fault(loop.archive, fault)
    loop.planning_fault = fault
    loop.retry_planning_at = max(getattr(loop, "retry_planning_at", 0.0), time.time() + retry_s)
    print(f"[planning_fault] {fault}; dispatch continues, planning retried in {retry_s:.0f}s", flush=True)


def _llm_outage_stop(guards, archive, tranches) -> str | None:
    """An LLM authentication/context stop is an outage of planning only.

    In an adaptive tranche campaign the stop reason is returned and the loop treats it as a
    planning fault (``_TrancheLoop._check_llm_health``): planning waits and is retried, and
    approved, standby, idle-fill and backfill work keep dispatching. Elsewhere the stop
    propagates (to the worker-drain ``finally`` of ``main``)."""
    from .llm.auth_health import AuthenticationHealthStop
    from .llm.context_health import ContextHealthStop
    try:
        for guard in guards:
            guard.check(archive)
    except (AuthenticationHealthStop, ContextHealthStop) as exc:
        if tranches is None or not getattr(tranches, "adaptive", False):
            raise
        print(f"[llm_outage] {exc}; planning pauses and is retried, dispatch continues", flush=True)
        return str(exc)
    return None


class _CampaignInterrupted(BaseException):
    pass


def main(argv=None, *, runtime_paths=None, loop_config=None):
    import threading
    names = ("TREX_PLANNING_DEADLINE_EPOCH", "TREX_LLM_AUDIT_DIR", "TREX_ALLOCATION_DEADLINE_EPOCH", "TREX_OPERATOR_SHUTDOWN")
    previous = {name: os.environ.get(name) for name in names}
    callbacks = []
    handlers = {}
    cleanup = {"started": False}
    def request_shutdown(signum, frame):
        os.environ["TREX_OPERATOR_SHUTDOWN"] = f"controller received signal {signum}"
        os.environ["TREX_PLANNING_DEADLINE_EPOCH"] = str(time.time())
        os.environ["TREX_ALLOCATION_DEADLINE_EPOCH"] = str(time.time() + 30)
        for sig in handlers:
            signal.signal(sig, signal.SIG_IGN)
        if cleanup["started"]:
            # The worker drain and the archive lease release are already running and
            # the shortened allocation deadline above bounds them; interrupting them would
            # leave workers unsettled and skip the remaining cleanup.
            print(f"[controller_shutdown] signal {signum} during cleanup; finishing it", flush=True)
            return
        raise _CampaignInterrupted(f"signal {signum}; stopping dispatch and salvaging workers")
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGINT):
            handlers[sig] = signal.signal(sig, request_shutdown)
    try:
        return _main(argv, runtime_paths=runtime_paths, loop_config=loop_config, cleanup_callbacks=callbacks)
    except _CampaignInterrupted as exc:
        print(f"[controller_shutdown] {exc}", flush=True)
    finally:
        cleanup["started"] = True
        try:
            cleanup_error = None
            for callback in reversed(callbacks):
                try:
                    callback()
                except Exception as exc:
                    cleanup_error = cleanup_error or exc
                    print(f"[cleanup_error] {type(exc).__name__}: {exc}", flush=True)
            if cleanup_error is not None:
                raise cleanup_error
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


if __name__ == "__main__":
    main()
