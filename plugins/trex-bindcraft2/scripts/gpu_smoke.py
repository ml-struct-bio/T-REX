"""Bounded real dispatch -> parser -> canonical refilter, with no LLM calls."""
from __future__ import annotations

import argparse
import json
import os
import signal
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path

import trex
from trex.archive import Archive
from trex.backend_extensions import BackendLaunchContext
from trex.controller import _dispatch_candidate_to_gpu
from trex.execution.result_processing import WorkerOutputRequest, process_worker_output
from trex.execution.score_conversion_scheduling import result_requires_score_conversion
from trex.schemas import ActionCandidate, TargetConstraint
from trex.success_criteria import is_strict_success
from trex_bindcraft2.adapter import create_adapter, preflight


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def wait_worker(process, seconds):
    started = time.monotonic()
    deadline = started + seconds
    while process.poll() is None and time.monotonic() < deadline:
        try:
            process.wait(timeout=min(20, max(0.01, deadline - time.monotonic())))
        except TimeoutError:
            pass
        except __import__("subprocess").TimeoutExpired:
            print(f"smoke worker pid={process.pid} elapsed={time.monotonic()-started:.0f}s", flush=True)
    timed_out = process.poll() is None
    if timed_out:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except __import__("subprocess").TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)
    return process.returncode, (time.monotonic() - started) / 3600, timed_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--mode", choices=("specified", "unconstrained", "paired"), required=True)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--refilter-replay", action="store_true")
    parser.add_argument("--generation-seconds", type=int, default=1350)
    parser.add_argument("--refilter-seconds", type=int, default=300)
    args = parser.parse_args()
    if args.refilter_replay and not args.replay:
        parser.error("--refilter-replay requires --replay")
    if Path(trex.__file__).resolve().parent.parent != args.host_root.resolve():
        raise ValueError(f"Wrong host imported: {trex.__file__}")
    root = args.output_root.resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError("Use a new smoke directory; never resume/overwrite a smoke")
    root.mkdir(parents=True, exist_ok=True)
    report_path = root / "smoke_report.json"
    report = {"host_root": str(args.host_root.resolve()), "mode": args.mode,
              "status": "started", "llm_calls": 0,
              "biological_success_claimed": False, "su_claimed": False}
    save(report_path, report)
    tool = create_adapter()
    backend = Path(os.environ["TREX_BINDCRAFT2_REPO"])
    target_pdb = backend / "settings/target/structures/hPDL1.pdb"
    target = TargetConstraint("bc2_software_smoke_hPDL1", "immune_checkpoint",
                              hotspots=["A54", "A56", "A66", "A115"] if args.mode != "unconstrained" else [],
                              chain_ids=["A"])
    if args.mode == "paired":
        from smoke_inputs import paired_profile
        profile = paired_profile(backend, target.target_id, root / "paired-profile.json")
        os.environ["TREX_BINDCRAFT2_TARGET_PROFILE"] = str(profile)
    else:
        os.environ.pop("TREX_BINDCRAFT2_TARGET_PROFILE", None)
    cand = ActionCandidate(
        candidate_id=f"bc2_smoke_{args.mode}", hypothesis_refs=[], parent_result_id=None,
        method_family="bindcraft2", config_delta={"target_length_min": 80, "target_length_max": 80},

    )
    archive = Archive(root / "archive")
    if args.replay:
        out = root / "replayed_native"
        shutil.copytree(args.replay.resolve(), out,
                        ignore=shutil.ignore_patterns("jax_cache", "1_Trajectories", "workers", "trex_candidates"))
        returncode, hours, timed_out = None, 0.0, False
        targets, binder = "A", "B"
        report["gpu_work_launched"] = False
    else:
        ok, detail = preflight()
        report["preflight"] = {"ok": ok, "detail": detail}
        if not ok:
            report["status"] = "preflight_failed"
            save(report_path, report)
            return 2
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not gpu or "," in gpu:
            raise ValueError("Smoke requires one scheduler-assigned visible GPU")
        dispatched = _dispatch_candidate_to_gpu(
            cand, gpu_id=gpu, archive=archive, target=target, target_pdb=str(target_pdb),
            round_id=1, archive_root=archive.root,
        )
        if dispatched is None:
            raise ValueError("Host did not dispatch the plugin")
        process, out, _, _, targets, binder = dispatched
        report.update(output_dir=str(out), gpu_work_launched=True, worker_pid=process.pid)
        save(report_path, report)
        returncode, hours, timed_out = wait_worker(process, args.generation_seconds)
    processed = process_worker_output(WorkerOutputRequest(
        candidate=cand, requested_output_directory=out, target=target,
        tick_id="bc2_smoke", target_pdb_path=str(target_pdb),
        target_chains_csv=targets, binder_chain=binder, elapsed_gpu_hours=hours,
        runtime_bucket_id=tool.capability.runtime_bucket_id,
    ))
    records = list(processed.result_records)
    report.update(output_dir=str(out), returncode=returncode, timeout=timed_out,
                  charged_worker_gpu_h=hours, parser_error=processed.parser_error,
                  parsed_records=len(records), result_ids=[r.result_id for r in records],
                  native_metrics_are_diagnostic=all(not {"pLDDT", "iPAE", "binder_scRMSD"} & set(r.metrics) for r in records),
                  score_conversion_eligible=[result_requires_score_conversion("bindcraft2", r) for r in records])
    save(root / "parsed_records.json", [asdict(r) for r in records])
    for record in records:
        archive.append(record)
    if args.replay and not args.refilter_replay:
        report["status"] = "replay_pass" if records and processed.parser_error is None else "replay_no_valid_candidates"
        save(report_path, report)
        print(json.dumps(report), flush=True)
        return 0 if records and processed.parser_error is None else 2
    if processed.parser_error or (returncode != 0 and not args.replay) or not records:
        report["status"] = ("parse_failed" if processed.parser_error else
                            "worker_failed" if returncode != 0 else "native_completed_no_refolded_candidates")
        save(report_path, report)
        print(json.dumps(report), flush=True)
        return 2
    parent = records[0]
    refilter = replace(cand, candidate_id=f"chain_bc2_smoke_{args.mode}",
                       parent_result_id=parent.result_id, method_family="structure_refilter",
                       config_delta={},

                       refilter_role="canonical_score_conversion")
    dispatched = _dispatch_candidate_to_gpu(
        refilter, gpu_id=os.environ["CUDA_VISIBLE_DEVICES"], archive=archive,
        target=target, target_pdb=str(target_pdb), round_id=2, archive_root=archive.root,
    )
    if dispatched is None:
        report["status"] = "canonical_refilter_not_dispatched"
        save(report_path, report)
        return 2
    process, refout, parent_pdb, parent_id, targets, binder = dispatched
    rc, refhours, timed_out = wait_worker(process, args.refilter_seconds)
    converted = process_worker_output(WorkerOutputRequest(
        candidate=refilter, requested_output_directory=refout, target=target,
        tick_id="bc2_smoke", target_pdb_path=str(target_pdb), parent_pdb_path=parent_pdb,
        parent_result_id=parent_id, parent_method_family="bindcraft2",
        target_chains_csv=targets, binder_chain=binder, elapsed_gpu_hours=refhours,
        runtime_bucket_id=tool.capability.runtime_bucket_id,
    ))
    converted_records = list(converted.result_records)
    for record in converted_records:
        archive.append(record)
    save(root / "canonical_records.json", [asdict(r) for r in converted_records])
    canonical_ok = bool(converted_records) and all(
        r.exit_status == "ok" and {"pLDDT", "iPAE", "binder_scRMSD"} <= set(r.metrics)
        for r in converted_records
    )
    report.update(canonical_returncode=rc, canonical_timeout=timed_out,
                  canonical_gpu_work_launched=True,
                  canonical_gpu_h=refhours, canonical_parser_error=converted.parser_error,
                  canonical_records=len(converted_records),
                  strict_gate_results=[is_strict_success(r.metrics) for r in converted_records],
                  status="integration_pass" if rc == 0 and canonical_ok and not converted.parser_error else "canonical_refilter_failed")
    save(report_path, report)
    print(json.dumps(report), flush=True)
    return 0 if report["status"] == "integration_pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
