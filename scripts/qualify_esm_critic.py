"""One real ESMFold2 fold through the production parser, archive and reduced evidence."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time
import traceback

from scripts.qualification_routes import wait_worker
from trex.archive import Archive
from trex.backend_extensions import BackendLaunchContext
from trex.campaign.runtime.worker import WorkerSlot
from trex.methods import adapters
from trex.methods.contracts import complex_identity, sha256, target_identity, write_json
from trex.methods.evidence import evaluation_feedback
from trex.schemas import ActionCandidate, ResultRecord, TargetConstraint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("esmfold2_full", "esmfold2_fast"), required=True)
    parser.add_argument("--target-pdb", type=Path, required=True)
    parser.add_argument("--parent-pdb", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=3300)
    args = parser.parse_args()
    if not 60 <= args.seconds <= 7200:
        parser.error("Worker timeout must be 60..7200 seconds")
    args.output.mkdir(parents=True, exist_ok=False)
    report_path = args.output / "report.json"
    report = {"status": "started", "family": args.family,
              "job_id": os.environ.get("SLURM_JOB_ID"),
              "scope": "full target and one existing binder; real GPU fold, parser, archive and reduced evidence",
              "usage": "outer_loop_selection", "n_day_qualification": False,
              "experimental_binding_claimed": False, "canonical_su_claimed": False}
    write_json(report_path, report)
    process = None
    try:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not visible or "," in visible:
            raise ValueError("Exactly one scheduler assigned GPU is required")
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True, timeout=20).strip()
        if "H100" not in gpu:
            raise ValueError("This qualification is specified for H100")
        report["gpu"] = gpu
        target_identity_info = target_identity(args.target_pdb, "A")
        parent_identity = complex_identity(args.parent_pdb, target_identity_info["sequence"])
        report.update(target_sha256=target_identity_info["sha256"],
                      target_length=len(target_identity_info["sequence"]),
                      parent_sha256=sha256(args.parent_pdb),
                      binder_length=len(parent_identity["binder_sequence"]))
        target = TargetConstraint(
            "esm_critic_qualification_target", "protein", chain_ids=["A"])
        candidate = ActionCandidate(
            candidate_id="qualification_" + args.family + "_outer_loop",
            hypothesis_refs=[], parent_result_id="qualified_parent", method_family=args.family,
            config_delta={"critic_usage": "outer_loop_selection", "num_evaluations": 1})
        archive = Archive(args.output / "archive")
        archive.append(candidate)
        command = adapters.build_launch(BackendLaunchContext(
            candidate=candidate, output_root=args.output / "worker", target=target,
            target_pdb=args.target_pdb, gpu_id=visible, length_range=(80, 80),
            parent_pdb=args.parent_pdb, parent_result_id="qualified_parent",
            target_chains_csv="A"), qualification_smoke=True)
        launch = json.loads((command.output_dir / "launch.json").read_text())
        if launch["protocol"]["search_parameters"]["critic_usage"] != "outer_loop_selection":
            raise ValueError("Effective launch lost selected critic use")
        write_json(args.output / "command.json",
                   {"argv": list(command.argv), "cwd": str(command.cwd),
                    "env": dict(command.env), "launch_sha256": sha256(command.output_dir / "launch.json")})
        started = time.time()
        with (args.output / "worker.log").open("w") as log:
            process = subprocess.Popen(
                command.argv, cwd=command.cwd,
                env={**os.environ, **command.env}, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True)
            returncode, timed_out = wait_worker(process, args.seconds)
        hours = (time.time() - started) / 3600.0
        from trex import controller
        controller.TARGET_PDB_PATH = args.target_pdb

        def slot():
            return WorkerSlot(
                0, visible, proc=process, cand=candidate, out_dir=command.output_dir,
                parent_pdb_str=str(args.parent_pdb), parent_result_id="qualified_parent",
                target_chains_csv="A", binder_chain="B",
                tick_id="qualification", launched_at=started)

        parsed = controller._parse_and_archive_slot(
            slot(), rc=returncode, archive=archive, target=target,
            chain_seq_ref=[0], elapsed_gpu_h=hours)
        before = list(archive.iter_records(ResultRecord))
        controller._parse_and_archive_slot(
            slot(), rc=returncode, archive=archive, target=target,
            chain_seq_ref=[0], elapsed_gpu_h=hours)
        after = list(archive.iter_records(ResultRecord))
        charged = sum(row.gpu_h for row in after)
        if (returncode != 0 or timed_out or parsed != 1 or before != after
                or not math.isclose(charged, hours, rel_tol=1e-8, abs_tol=1e-8)):
            raise RuntimeError("GPU worker, parser, replay or cost accounting failed")
        rows = [row for row in after if row.artifacts.get("pdb_path")]
        if len(rows) != 1:
            raise RuntimeError("Expected one completed diagnostic result")
        row = rows[0]
        if (row.method_family != args.family or row.exit_status != "ok"
                or row.bins.get("output_chain_identity") != "verified"
                or row.bins.get("scoring_protocol_status") != "verified"
                or row.bins.get("critic_usage") != "outer_loop_selection"
                or row.bins.get("held_out_evaluation") != "false"
                or "qualified_parent" not in row.parent_ids
                or "esmfold2_full_iptm" not in row.metrics and args.family == "esmfold2_full"
                or {"pLDDT", "iPAE", "binder_scRMSD"} & row.metrics.keys()):
            raise RuntimeError("Critic identity, provenance, metrics or SU separation failed")
        feedback = evaluation_feedback(after)
        groups = feedback.get("protocols", [])
        if (len(groups) != 1 or groups[0].get("critic_usage") != "outer_loop_selection"
                or len(groups[0].get("examples", [])) != 1
                or row.result_id not in feedback.get("evidence_refs", [])):
            raise RuntimeError("Critic selection feedback was not delivered")
        from trex.evidence_reducer import reduce_evidence
        evidence = reduce_evidence(
            tick_id="qualification", target_id=target.target_id, target_class="protein",
            elapsed_wall_h=hours, remaining_wall_h=1, pending_children=0,
            recorded_gpu_h_total=hours, all_results=after, window_results=after,
            run_su_count=0, run_su_count_delta=0, duplicate_fraction=None,
            near_miss_count=0, top_bin_share=None)
        if evidence.independent_evaluations != feedback:
            raise RuntimeError("EvidenceSummary lost or changed the archived critic evidence")
        write_json(args.output / "evidence.json", evidence.independent_evaluations)
        report.update(status="passed", returncode=returncode, timeout=timed_out,
                      parsed_records=parsed, result_ids=[row.result_id for row in after],
                      worker_gpu_h=hours, archived_gpu_h=charged,
                      restart_replay_idempotent=True,
                      protocol_sha256=launch["protocol_sha256"],
                      launch_sha256=sha256(command.output_dir / "launch.json"),
                      metrics=row.metrics, evaluation_example_count=len(groups[0]["examples"]),
                      llm_api_call_made=False)
        write_json(report_path, report)
        receipt = {key: launch["protocol"][key] for key in (
            "integration_sha256", "environment_sha256", "asset_digest",
            "worker_sha256", "plugin_source_sha256")}
        receipt.update(status="passed", family=args.family,
                       adapter_sha256=sha256(adapters.__file__),
                       evidence_report=str(report_path),
                       evidence_report_sha256=sha256(report_path),
                       target_sha256=target_identity_info["sha256"],
                       usage="outer_loop_selection",
                       limitation="one real GPU fold/parser/archive/reduced-evidence check; no campaign soak, role-input verification or LLM API call")
        write_json(args.output / "gpu_qualification.json", receipt)
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        write_json(report_path, report)
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
    print(json.dumps(report), flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
