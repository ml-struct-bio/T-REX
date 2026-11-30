"""One full-target generator -> canonical AF2 -> full ESMFold2 qualification.

Uses the existing controller's parsers, archive, charge journal and automatic
follow-up candidates. SU need not be positive, but all three stages must finish.
This operator-only native launch bypasses only the not-yet-earned GPU receipt.
"""
import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback

from trex.archive import Archive
from trex.backend_extensions import BackendLaunchContext
from trex.campaign.runtime.worker import WorkerSlot
from trex.methods import adapters
from trex.methods.contracts import complex_identity, sha256, target_identity, write_json
from trex.schemas import ActionCandidate, ResultRecord, TargetConstraint
from trex.success_criteria import is_strict_success
from scripts.qualification_routes import canonical_inputs, complete_route, restore_native, wait_worker
from trex.output_identity import annotate_output_identity
from trex.refilter_roles import CANONICAL_SCORE_CONVERSION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("esmfold2_design", "guideflip", "pxdesign", "rfdiffusion3", "bindcraft2",
                        "complexa_beam", "complexa_best_of_n", "complexa_fk_steering",
                        "complexa_mcts", "proteinmpnn_redesign"), required=True)
    parser.add_argument("--target-chains", default="A")
    parser.add_argument("--canonical-only", action="store_true",
                        help="Evaluate the selected quota of unique native finals; no optional R or production promotion")
    parser.add_argument("--evaluation-tranche-size", type=int,
                        help="Canonical-only quota from resolved campaign YAML; default 16")
    parser.add_argument("--observation-profile", choices=("canonical_af2_target_aligned",), default="canonical_af2_target_aligned")
    parser.add_argument("--target-id", required=True)
    parser.add_argument("--config-delta", default="{}", help="Operator-owned reviewed JSON settings")
    parser.add_argument("--target-pdb", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parent-pdb", type=Path, help="Required only for parent-bound ProteinMPNN")
    parser.add_argument("--resume-native-from", type=Path,
                        help="Reuse completed native stage in a new archive after harness failure")
    parser.add_argument("--native-only", action="store_true",
                        help="Stop after archived native generation; no production GPU receipt")
    parser.add_argument("--hotspot", action="append", default=[])
    parser.add_argument("--length", type=int, default=80)
    parser.add_argument("--campaign-seed", type=int, default=0)
    parser.add_argument("--generation-seconds", type=int, default=5400)
    parser.add_argument("--evaluation-seconds", type=int, default=1200)
    args = parser.parse_args()
    from trex.execution.tranches import evaluation_tranche_size
    if args.evaluation_tranche_size is not None and not args.canonical_only:
        parser.error("--evaluation-tranche-size applies only to --canonical-only")
    evaluation_config = ({} if args.evaluation_tranche_size is None else
                         {"evaluation_tranche_size": args.evaluation_tranche_size})
    try:
        quota = evaluation_tranche_size(evaluation_config)
    except ValueError as exc:
        parser.error(str(exc))
    if (not 25 <= args.length <= 250 or not 60 <= args.generation_seconds <= 21600
            or not 60 <= args.evaluation_seconds <= 7200):
        parser.error("Invalid operator qualification limits")
    if bool(args.parent_pdb) != (args.family == "proteinmpnn_redesign"):
        parser.error("--parent-pdb is required only for proteinmpnn_redesign")
    if args.resume_native_from and args.family in {"esmfold2_design", "proteinmpnn_redesign"}:
        parser.error("Native reuse is not implemented for this family")
    if args.native_only and args.resume_native_from:
        parser.error("--native-only cannot be combined with --resume-native-from")
    args.output.mkdir(parents=True, exist_ok=False)
    report_path = args.output / "report.json"
    report = {"status": "started", "family": args.family, "job_id": os.environ.get("SLURM_JOB_ID"),
              "scope": ("one full-target generator/native validation only" if args.native_only
                        else "fixed native-to-canonical-L qualification; no optional R" if args.canonical_only
                        else "one full-target generator/native validation/canonical AF2/independent full ESMFold2"),
              "n_day_qualification": False, "stages": [],
              "qualification_script_sha256": sha256(Path(__file__)),
              "runtime_profile_sha256": os.environ.get("TREX_RUNTIME_PROFILE_SHA256")}
    if args.canonical_only:
        report["evaluation_tranche_size"] = quota
    write_json(report_path, report)
    process = None
    try:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not visible or "," in visible:
            raise ValueError("Exactly one scheduler-assigned GPU is required")
        if not args.native_only and not args.canonical_only and os.environ.get("TREX_REQUIRE_ESMFOLD2") != "1":
            raise ValueError("Qualification requires the production full ESMFold2 follow-up queue")
        report["gpu"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True, timeout=20).strip()
        from trex import controller
        controller.TARGET_PDB_PATH = args.target_pdb
        controller.RUN_SEED = args.campaign_seed
        report["campaign_seed"] = args.campaign_seed
        chains = args.target_chains.split(",")
        if not chains or len(set(chains)) != len(chains):
            raise ValueError("Invalid target chains")
        controller.TARGET_CHAIN_IDS = tuple(chains)
        identity = target_identity(args.target_pdb, args.target_chains)
        controller.TARGET_RES_COUNT = len(identity["sequence"].replace("|", ""))
        os.environ["TREX_CANONICAL_OBSERVATION_PROFILE"] = args.observation_profile
        os.environ["TREX_AF2_PROTOCOL"] = "af2_refold"
        binder_chain = next(c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in chains)
        report.update(target_sha256=identity["sha256"], target_length=len(identity["sequence"].replace("|", "")),
                      binder_length=args.length, hotspots_author=args.hotspot)
        target = TargetConstraint(args.target_id, "protein",
                                  chain_ids=chains, hotspots=args.hotspot)
        from trex.capability_registry import default_registry, validate_config_delta
        cap = default_registry().get(args.family)
        if cap is None:
            raise ValueError("Qualification family is not registered")
        candidate = ActionCandidate(
            candidate_id=f"qualification_{args.family}", hypothesis_refs=[],
            parent_result_id="qualification_input_parent" if args.parent_pdb else None,
            method_family=args.family, config_delta=json.loads(args.config_delta))
        ok, reasons = validate_config_delta(cap, candidate.config_delta)
        if not ok:
            raise ValueError(f"Invalid qualification settings: {reasons}")
        report["config_delta"] = candidate.config_delta
        report["target_id"] = args.target_id
        if args.family not in {"guideflip", "esmfold2_design", "pxdesign", "rfdiffusion3"}:
            report["binder_length"] = None
            report["binder_length_note"] = "Native campaign range; actual sequence lengths retained in archive"
        archive = Archive(args.output / "archive")
        if not args.resume_native_from:
            archive.append(candidate)
        if args.parent_pdb:
            parent_identity = complex_identity(args.parent_pdb, identity["sequence"])
            report["parent_sha256"] = sha256(args.parent_pdb)
            parent_record = annotate_output_identity(ResultRecord(
                result_id=candidate.parent_result_id, parent_ids=[], target_id=args.target_id,
                method_family="qualification_fixture", 
                metrics={}, gpu_h=0.0, exit_status="ok",
                bins={}, artifacts={
                    "pdb_path": str(args.parent_pdb.resolve()),
                    "binder_chain": parent_identity["binder_chain"],
                    "target_chains": parent_identity["target_chain"]}),
                target_pdb=args.target_pdb, target_chains=tuple(chains))
            if parent_record.bins.get("output_chain_identity") != "verified":
                raise ValueError("Qualification input parent has unverified chain identity")
            archive.append(parent_record)
        command, launch = None, None
        if args.family in {"guideflip", "esmfold2_design", "pxdesign", "rfdiffusion3"}:
            command = adapters.build_launch(BackendLaunchContext(
                candidate=candidate, output_root=args.output / "native", target=target,
                target_pdb=args.target_pdb, gpu_id="0", length_range=(args.length, args.length),
                target_chains_csv=args.target_chains, binder_chain=binder_chain, campaign_seed=args.campaign_seed), qualification_smoke=True)
            launch = json.loads((command.output_dir / "launch.json").read_text())
            write_json(args.output / "native_command.json", {
                "argv": command.argv, "cwd": str(command.cwd), "env": dict(command.env)})

        def parse_stage(slot, limit):
            nonlocal process
            process = slot.proc
            rc, timeout = wait_worker(process, limit)
            hours = (time.time() - slot.launched_at) / 3600
            count = controller._parse_and_archive_slot(
                slot, rc=rc, archive=archive, target=target, chain_seq_ref=[0], elapsed_gpu_h=hours,
                runtime_bucket_id="qualification" if args.canonical_only and slot.cand.method_family == "structure_refilter" else None)
            before = list(archive.iter_records(ResultRecord))
            recovered = WorkerSlot(slot.slot_id, slot.gpu_id, proc=process, cand=slot.cand,
                                   out_dir=slot.out_dir, parent_pdb_str=slot.parent_pdb_str,
                                   parent_result_id=slot.parent_result_id, target_chains_csv=slot.target_chains_csv,
                                   binder_chain=slot.binder_chain, tick_id=slot.tick_id, launched_at=slot.launched_at)
            controller._parse_and_archive_slot(recovered, rc=rc, archive=archive, target=target,
                                               chain_seq_ref=[0], elapsed_gpu_h=hours,
                runtime_bucket_id="qualification" if args.canonical_only and slot.cand.method_family == "structure_refilter" else None)
            after = list(archive.iter_records(ResultRecord))
            records = [r for r in after if slot.cand.candidate_id in r.parent_ids and r.artifacts.get("pdb_path")]
            charge = sum(r.gpu_h for r in after if slot.cand.candidate_id in r.parent_ids)
            stage = dict(family=slot.cand.method_family, candidate=slot.cand.candidate_id,
                         returncode=rc, timeout=timeout, parsed_records=count, worker_gpu_h=hours,
                         archived_gpu_h=charge, restart_replay_idempotent=before == after,
                         result_ids=[r.result_id for r in records])
            report["stages"].append(stage)
            write_json(report_path, report)
            # A stopped native process can retain valid rejected/final candidates.
            # Preserve its terminal state; canonical L must still complete normally.
            native_salvage = args.canonical_only and slot.cand.method_family == args.family
            stage["native_partial_salvage"] = bool(native_salvage and (rc or timeout) and records)
            if ((rc or timeout) and not native_salvage) or not records or before != after or not math.isclose(charge, hours, abs_tol=1e-8):
                raise RuntimeError(f"Incomplete worker/parser/accounting stage: {slot.cand.method_family}")
            if any(r.bins.get("output_chain_identity") != "verified" for r in records):
                raise RuntimeError("Target/binder mapping was not verified")
            return records

        started = time.time()
        if args.resume_native_from:
            native, native_stage, reuse = restore_native(args.resume_native_from, archive, {
                key: report[key] for key in ("family", "target_id", "target_sha256",
                                             "hotspots_author", "config_delta", "binder_length")})
            if launch is not None:
                prior_launch = json.loads((args.resume_native_from / "native/results/launch.json").read_text())
                if (prior_launch.get("protocol_sha256") != launch["protocol_sha256"]
                        or prior_launch.get("target", {}).get("sha256") != identity["sha256"]
                        or prior_launch.get("seed") != launch["seed"]
                        or prior_launch.get("search_parameters") != launch.get("search_parameters")):
                    raise ValueError("Native reuse launch/protocol differs from current qualification")
                reuse["prior_launch_sha256"] = sha256(args.resume_native_from / "native/results/launch.json")
            report["stages"].append(native_stage)
            report["native_reuse"] = reuse
            write_json(report_path, report)
        elif command is not None:
            with (args.output / "native_worker.log").open("w") as log:
                process = subprocess.Popen(command.argv, cwd=command.cwd,
                                           env={**os.environ, **command.env}, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                native = parse_stage(WorkerSlot(0, "0", proc=process, cand=candidate,
                                     out_dir=command.output_dir, target_chains_csv=args.target_chains, binder_chain=binder_chain,
                                     tick_id="qualification", launched_at=started), args.generation_seconds)
        else:
            dispatched = controller._dispatch_candidate_to_gpu(
                candidate, gpu_id="0", archive=archive, target=target, target_pdb=str(args.target_pdb),
                round_id=1, archive_root=archive.root)
            if dispatched is None:
                raise RuntimeError(f"Production dispatcher did not launch {args.family}")
            process, out, parent_pdb, parent_id, chains, binder = dispatched
            native = parse_stage(WorkerSlot(0, "0", proc=process, cand=candidate, out_dir=out,
                parent_pdb_str=parent_pdb, parent_result_id=parent_id, target_chains_csv=chains,
                binder_chain=binder, tick_id="qualification", launched_at=started), args.generation_seconds)
        if args.native_only:
            report.update(status="native_passed", protocol_sha256=launch["protocol_sha256"] if launch else None,
                          limitation="Native generation/parser/archive only; canonical follow-up remains pending")
            write_json(args.output / "all_results.json", [asdict(r) for r in archive.iter_records(ResultRecord)])
            write_json(report_path, report)
            print(json.dumps(report), flush=True)
            return 0
        def followup_stage(cand, round_id):
            started = time.time()
            dispatched = controller._dispatch_candidate_to_gpu(
                cand, gpu_id="0", archive=archive, target=target, target_pdb=str(args.target_pdb),
                round_id=round_id, archive_root=archive.root)
            if dispatched is None:
                raise RuntimeError(f"Production dispatcher did not launch {cand.method_family}")
            proc, out, parent_pdb, parent_id, chains, binder = dispatched
            return parse_stage(WorkerSlot(0, "0", proc=proc, cand=cand, out_dir=out,
                               parent_pdb_str=parent_pdb, parent_result_id=parent_id,
                               target_chains_csv=chains, binder_chain=binder,
                               tick_id="qualification", launched_at=started), args.evaluation_seconds)

        if args.canonical_only:
            from trex.af2_observation import verify_observation
            # Deterministic parser emission order; never select by native scores.
            selected = canonical_inputs(native, identity["sequence"], evaluation_config=evaluation_config)
            if not selected:
                raise ValueError("No final native candidates eligible for canonical L")
            measured = []
            for index, row in enumerate(selected):
                # State the role explicitly, exactly as production does
                # (controller._lazy_rechain / the chain-refilter lane both set
                # refilter_role=CANONICAL_SCORE_CONVERSION on the candidate). Without it
                # refilter_roles.infer_refilter_role falls back to the
                # ``chain_`` candidate_id convention, which this driver's
                # ``canonical_{index}`` ids do not satisfy, so the parser would classify every
                # qualification measurement as PARENT_MODEL_REFOLD (advisory refold_*
                # metrics, L_class "unavailable") and a strict pass could never be shown.
                # The candidate_id itself is kept distinct from the production ``chain_*``
                # namespace on purpose; the role is the authority, the prefix only a fallback.
                action = ActionCandidate(
                    candidate_id=f"canonical_{index}", hypothesis_refs=[], parent_result_id=row.result_id,
                    method_family="structure_refilter", config_delta={},
                    refilter_role=CANONICAL_SCORE_CONVERSION)
                archive.append(action)
                outputs = followup_stage(action, index + 2)
                if len(outputs) != 1:
                    raise ValueError("Canonical observation count mismatch")
                result = outputs[0]
                if result.bins.get("observation_profile") != args.observation_profile:
                    raise ValueError("Canonical observation profile mismatch")
                if result.bins.get("evaluation_status") != "complete":
                    raise ValueError("Canonical measurement incomplete")
                raw_report = Path(result.artifacts["af2_report_path"])
                verify_observation(json.loads(raw_report.read_text()), raw_report.parent)
                measured.append(result.result_id)
            report.update(status="passed", native_final_count=len(native), admitted_unique=len(selected),
                          canonical_result_ids=measured, observation_profile=args.observation_profile,
                          production_qualified=False,
                          limitation="Fixed native-to-L integration only; no Claude or tranche-controller qualification",
                          current_run_gpu_h=sum(stage["worker_gpu_h"] for stage in report["stages"]))
            write_json(args.output / "all_results.json", [asdict(row) for row in archive.iter_records(ResultRecord)])
            write_json(report_path, report)
            return 0

        from trex.af2_protocol import selected_protocol
        canonical, independent, route = complete_route(
            native, lambda: archive.iter_records(ActionCandidate), followup_stage,
            protocol=selected_protocol())
        report["route"] = route
        report.update(status="passed", canonical_su=[is_strict_success(r.metrics) for r in canonical],
                      independent_result_ids=[r.result_id for r in independent],
                      protocol_sha256=launch["protocol_sha256"] if launch else None,
                      current_run_gpu_h=sum(s["worker_gpu_h"] for s in report["stages"] if not s.get("reused_from")),
                      historical_native_gpu_h=sum(s["worker_gpu_h"] for s in report["stages"] if s.get("reused_from")))
        write_json(report_path, report)
        write_json(args.output / "all_results.json", [asdict(r) for r in archive.iter_records(ResultRecord)])
        if launch is None:
            write_json(report_path, report)
            print(json.dumps(report), flush=True)
            return 0  # Built-ins retain the real stage report, not an optional-adapter receipt.
        receipt = {key: launch["protocol"][key] for key in (
            "integration_sha256", "environment_sha256", "asset_digest", "worker_sha256", "plugin_source_sha256")}
        receipt.update(status="passed", family=args.family, adapter_sha256=sha256(adapters.__file__),
                       evidence_report=str(report_path), evidence_report_sha256=sha256(report_path),
                       target_sha256=identity["sha256"],
                       limitation="One full-target end-to-end attempt, not a multi-day soak")
        if args.family == "guideflip":
            receipt["guideflip_validation_protocol"] = launch["runtime"].get("guideflip_validation_protocol", "native_af3_v1")
            receipt["objective_profile"] = launch.get("search_parameters", {}).get(
                "objective_profile", "native_v1")
        write_json(args.output / "gpu_qualification.json", receipt)
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
        write_json(report_path, report)
    print(json.dumps(report), flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
