#!/usr/bin/env python3
"""Two real Claude -> native redesign -> mandatory L rounds and control smoke.

Requires the completed real-pipeline qualification receipt (manifest ``pipeline_qualification_root``) and an
allocated GPU. This is a bounded integration qualification, not an experiment or production
binder campaign.
"""
import argparse
import json
import os
import subprocess
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

from trex.af2_observation import file_sha256, verify_observation
from trex.archive import Archive
from trex.evaluation_policy import record_binding
from trex.campaign.runtime import RuntimePaths, WorkerSlot
from trex.execution.campaign_runtime import queue_approved_generation
from trex.execution.tranche_controller import TrancheController
from trex.execution.tranches import drain_complete
from trex.identity import atomic_json, digest
from trex.live_tick import LiveTickConfig, run_live_tick
from trex.schemas import ActionCandidate, ResultRecord, TargetConstraint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--decision-only", action="store_true",
                        help="Real CPU provider/build/action preflight; never native or L dispatch")
    args = parser.parse_args()
    spec = json.loads(args.manifest.read_text())
    root, source = args.manifest.parent, Path(spec["source_root"])
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Compute allocation required")
    if not args.decision_only and int(os.environ.get("SLURM_GPUS_ON_NODE", "0")) != 1:
        raise ValueError("One allocated GPU required for native/L qualification")
    provider_timeout_s = spec.get("provider_timeout_s", 120)
    provider_output_tokens = spec["provider_limits"]["max_output_tokens_per_call"]
    if type(provider_timeout_s) is not int or not 0 < provider_timeout_s <= spec["wall_limit_s"]:
        raise ValueError("Provider timeout must fit the frozen qualification wall limit")
    if spec.get("foldseek_binary"):
        if file_sha256(Path(spec["foldseek_binary"])) != spec["foldseek_sha256"]:
            raise ValueError("Frozen Foldseek binary changed")
        os.environ["TREX_FOLDSEEK_BIN"] = spec["foldseek_binary"]
    for name, sha in spec["source_hashes"].items():
        if file_sha256(source / name) != sha:
            raise ValueError("Qualification source changed: " + name)
    prior_root = Path(spec["pipeline_qualification_root"])
    prior = json.loads((prior_root / "run_result.json").read_text())
    if prior.get("status") != "passed" or not prior.get("controller_reopened"):
        raise ValueError("The real-pipeline qualification at pipeline_qualification_root is incomplete")
    prior_manifest = json.loads((prior_root / "manifest.json").read_text())
    # The pipeline_qualification_root receipt demonstrates the native output shape. This job qualifies the
    # adapter/runtime, so its temporary capability is explicitly qualification-only.
    native_sources = ["plugins/trex-proteinmpnn/src/trex_proteinmpnn/launch.py",
                      "plugins/trex-proteinmpnn/src/trex_proteinmpnn/parser.py"]
    for path, sha in spec["native_runtime_hashes"].items():
        if file_sha256(Path(path)) != sha:
            raise ValueError("Native runtime changed before qualification")
    prior_config = json.loads((prior_root / "archive/tranche_controller_config.json").read_text())
    report_path = prior_root / "evaluator_preflight/af2_refilter_result.json"
    report = json.loads(report_path.read_text())
    checked_metrics = verify_observation(report, report_path.parent)
    parent_metrics = {"pLDDT": checked_metrics["plddt"] * 100,
                      "iPAE": checked_metrics["i_pae"],
                      "binder_scRMSD": checked_metrics["binder_scrmsd_ca"],
                      "iptm": report["metrics"]["iptm"]}
    parent_input = Path(report["input_pdb"])
    if file_sha256(parent_input) != report["execution_input"]["input_sha256"]:
        raise ValueError("Qualification parent differs from the measured original input")
    os.environ.update(TREX_CAMPAIGN_GOAL_PROFILE="target_frame_campaign", TREX_INFORMATION_PROFILE="target_frame_task_context",
        TREX_PLANNER_CARD_PROFILE="hypothesis_cards", TREX_CONTROLLER_POLICY="llm_adaptive",
        TREX_CANONICAL_OBSERVATION_PROFILE="canonical_af2_target_aligned", TREX_AF2_PROTOCOL="af2_refold",
        TREX_EVALUATION_POLICY="sequence_evaluation_batches", TREX_STRUCTURAL_DIVERSITY_PROFILE="tm_score_0_6",
        TREX_REPO_ROOT=str(source), TREX_COMPLEXA_PYTHON=prior_manifest["backend_python"],
        TREX_LEGACY_COMPLEXA_REPO=str(Path(prior_manifest["community_root"]).parent))
    # These parameter domains are from the actual native parser (positive counts
    # and positive sampling temperature). Workload is bounded by resource leases.
    qualification = {"schema": "trex.method-qualification.v1", "status": "qualification_only",
        "method_family": "proteinmpnn_redesign", "scope": "same_target_small_native_and_canonical_L",
        "target_profile_sha256": digest(prior_config["target_profile"]),
        "evaluator_profile_sha256": digest(prior_config["evaluator_profile"]),
        "native_sources": {name: file_sha256(source / name) for name in native_sources},
        "runtime_files": spec["native_runtime_hashes"],
        "receipt_sha256": file_sha256(prior_root / "run_result.json"),
        "native_parameters": {"num_seq_per_target": {"type": "integer", "minimum": 1, "maximum": 2},
                              "sampling_temp": {"type": "number", "exclusiveMinimum": 0}},
        "output_bound_semantics": {"kind": "qualified_exact_parameter_bound", "parameter": "num_seq_per_target", "default": 8},
        "control_support": {"stop": True, "extend_current_process_lease": True,
                            "checkpoint_resume": False, "change_running_sample_count": False}}
    qualification_path = root / "proteinmpnn_qualification.json"
    atomic_json(qualification_path, qualification)
    config = {**prior_config, "mode": "adaptive_qualification", "explicit_adaptive_qualification": True, "total_gpu_h": spec["total_gpu_h"],
              "campaign": {"capabilities": {"proteinmpnn_redesign": {
                  "qualification_receipt": str(qualification_path), "qualification_sha256": file_sha256(qualification_path)}},
                  "provider_limits": spec["provider_limits"],
                  "observation_protocols": {"canonical_af2_target_aligned": {"kind": "af2_refold", "qualified": True}},
                  "qualification_task": "This is a bounded two-round transport/action qualification, not a production campaign. The qualification_parent is the exact original input of a verified full621 canonical-L preflight; its metrics are that measurement in canonical units, not native generator confidence. It is excluded from campaign primary/SU accounting and has no PH admission. Only native ProteinMPNN followed by mandatory descendant L is executable here; standalone observation dispatch is not qualified. Each proposed native launch must use 1 or 2 sequences. After the first tranche drains, inspect the actual L feedback and propose one further justified small action; abstention is allowed but leaves next-dispatch qualification incomplete. End with an existing-work control review. No experimental phenotype is measured."}}
    target_pdb = prior_root / "target.pdb"
    target = TargetConstraint(prior_config["target_profile"]["target_id"], "receptor", chain_ids=["A"])
    archive = Archive(root / "archive")
    adapter = TrancheController(archive, target=target, target_pdb=target_pdb, config=config)
    adapter.qualify_evaluator(report_path)
    # A new, explicitly labelled qualification input view, never an imported
    # de novo root or a second copy of the source result/SU credit.
    archive.append(ResultRecord("qualification_parent", [], target.target_id, "qualification_input", parent_metrics, 0., "ok",
        bins={**record_binding(adapter.evaluation_policy), "known_control": "qualification_only", "origin_receipt_sha256": file_sha256(report_path),
              "observation_profile": "canonical_af2_target_aligned", "evaluation_status": "complete", "canonical_primary": False,
              "origin_metrics": json.dumps(parent_metrics, sort_keys=True)},
        artifacts={"pdb_path": str(parent_input)}))
    from trex import controller
    controller.TARGET_PDB_PATH = target_pdb
    controller.TARGET_CHAIN_IDS = ("A",)
    controller.TARGET_RES_COUNT = len(prior_config["target_profile"]["residue_mapping"])
    controller.RUN_SEED = 0
    paths = RuntimePaths.from_environment()
    cfg = LiveTickConfig()
    cfg = replace(cfg, available_slots=1, worker_wall_gpu_count=0 if args.decision_only else 1,
                  foldseek=replace(cfg.foldseek, binary=str(paths.foldseek_binary or "foldseek")),
                  planner=replace(cfg.planner, timeout_s=provider_timeout_s, max_retries=0, max_tokens=provider_output_tokens, capture_thinking=False),
                  supervisor=replace(cfg.supervisor, timeout_s=provider_timeout_s, max_retries=0, max_tokens=provider_output_tokens, capture_thinking=False))
    os.environ["TREX_LLM_AUDIT_DIR"] = str(archive.root / "llm_inputs")
    begun = time.time()
    first = run_live_tick(archive, target, tick_id="tick001", tick_id_int=1, elapsed_wall_h=0,
                         remaining_wall_h=spec["wall_limit_s"]/3600, available_slots_override=1, cfg=cfg)
    pending = []
    queue_approved_generation(adapter, pending)
    if len(pending) != 1:
        raise ValueError("Claude did not authorize one native qualification action")
    native_id = pending[0]
    native = next(c for c in archive.iter_records(ActionCandidate) if c.candidate_id == native_id)
    if native.config_delta.get("num_seq_per_target", 8) not in {1, 2}:
        raise ValueError("Bounded qualification requires one or two native outputs")
    if args.decision_only:
        atomic_json(root / "run_result.json", {"status": "passed", "scope": "real_provider_build_action_CPU_preflight",
            "job_id": os.environ["SLURM_JOB_ID"], "first_tick": first,
            "approved_candidate_id": native_id, "native_parameters": native.config_delta,
            "native_dispatched": False, "L_dispatched": False, "production_qualified": False,
            "source_manifest_sha256": file_sha256(args.manifest),
            "elapsed_s": time.time()-begun})
        print(json.dumps({"status": "passed", "scope": "CPU_decision_only"}))
        return
    pool = [WorkerSlot(0, "0")]
    dispatch = partial(controller._dispatch_candidate_to_gpu, runtime_paths=paths)
    attempts = []
    for index in range(6):
        adapter.queue_evaluations(pending)
        if not pending:
            break
        by_id = {c.candidate_id: c for c in archive.iter_records(ActionCandidate)}
        started = controller._dispatch_pending_to_free_slots(pool, pending, by_id, archive=archive, target=target,
            target_pdb=str(target_pdb), archive_root=archive.root, round_id=index+2, dispatch_fn=dispatch, dispatch_retries={})
        if started != 1:
            raise ValueError("Approved action did not dispatch")
        slot = pool[0]
        try:
            rc = slot.proc.wait(timeout=config["canonical_evaluation_attempt_cap_s"] + 10)
        except subprocess.TimeoutExpired:
            from trex.backends.process_management import terminate_process_group
            terminate_process_group(slot.proc)
            rc = -1
        cid = slot.cand.candidate_id
        controller._parse_and_archive_slot(slot, rc=rc, archive=archive, target=target, chain_seq_ref=[0],
                                           elapsed_gpu_h=(time.time()-slot.launched_at)/3600)
        attempts.append({"candidate_id": cid, "return_code": rc})
        slot.free()
    if not drain_complete(adapter.ledger.barrier()):
        raise ValueError("Claude-generated outputs did not drain canonical L")
    batch = adapter.ledger.summary()["batches"][native_id]
    if not batch["pool_evaluation_complete"] or not batch["valid_canonical_evaluation_complete"]:
        raise ValueError("Native-to-L chain is incomplete")
    # A syntactically valid empty control response is not next-action dispatch.
    # Require a second actual native launch chosen after all first-round L rows.
    feedback = run_live_tick(archive, target, tick_id="tick020", tick_id_int=20,
        elapsed_wall_h=(time.time()-begun)/3600,
        remaining_wall_h=max(0., (spec["wall_limit_s"]-(time.time()-begun))/3600),
        available_slots_override=1, cfg=cfg)
    queue_approved_generation(adapter, pending)
    if len(pending) != 1 or pending[0] == native_id:
        raise ValueError("Measured feedback did not authorize a new bounded action; qualification incomplete")
    feedback_native_id = pending[0]
    feedback_native = next(c for c in archive.iter_records(ActionCandidate) if c.candidate_id == feedback_native_id)
    if feedback_native.config_delta.get("num_seq_per_target", 8) not in {1, 2}:
        raise ValueError("Feedback action exceeds the small qualification output bound")
    for index in range(6):
        adapter.queue_evaluations(pending)
        if not pending:
            break
        by_id = {c.candidate_id: c for c in archive.iter_records(ActionCandidate)}
        started = controller._dispatch_pending_to_free_slots(pool, pending, by_id, archive=archive, target=target,
            target_pdb=str(target_pdb), archive_root=archive.root, round_id=index+21,
            dispatch_fn=dispatch, dispatch_retries={})
        if started != 1:
            raise ValueError("Feedback action did not dispatch")
        slot = pool[0]
        try:
            rc = slot.proc.wait(timeout=config["canonical_evaluation_attempt_cap_s"]+10)
        except subprocess.TimeoutExpired:
            from trex.backends.process_management import terminate_process_group
            terminate_process_group(slot.proc)
            rc = -1
        cid = slot.cand.candidate_id
        controller._parse_and_archive_slot(slot, rc=rc, archive=archive, target=target, chain_seq_ref=[0],
                                           elapsed_gpu_h=(time.time()-slot.launched_at)/3600)
        attempts.append({"candidate_id": cid, "return_code": rc, "phase": "after_measured_feedback"})
        slot.free()
    next_batch = adapter.ledger.summary()["batches"][feedback_native_id]
    if not drain_complete(adapter.ledger.barrier()) or not next_batch["pool_evaluation_complete"] or not next_batch["valid_canonical_evaluation_complete"]:
        raise ValueError("Second native action did not complete its canonical L obligations")
    control = run_live_tick(archive, target, tick_id="tick040_control", tick_id_int=40,
        elapsed_wall_h=(time.time()-begun)/3600,
        remaining_wall_h=max(0., (spec["wall_limit_s"]-(time.time()-begun))/3600),
        available_slots_override=0, cfg=cfg, control_review_only=True)
    if not control["valid"] or control["abstain"] or not control["applied_action_count"]:
        raise ValueError("Control review did not apply an explicit validated action")
    native_receipts = list((archive.root / "worker_outputs").glob("*/proteinmpnn_input_receipt.json"))
    if len(native_receipts) != 2:
        raise ValueError("Missing exact native runtime/weights/input receipt")
    for native_path in native_receipts:
        native_receipt = json.loads(native_path.read_text())
        if native_receipt["runtime_files"] != spec["native_runtime_hashes"]:
            raise ValueError("Executed native runtime differs from qualification manifest")
    receipt = {"status": "passed", "scope": "real_provider_native_L_feedback_dispatch",
               "job_id": os.environ["SLURM_JOB_ID"], "first_tick": first, "feedback": feedback, "control": control,
               "feedback_native_candidate_id": feedback_native_id,
               "attempts": attempts, "ledger": adapter.ledger.summary(), "experimental_phenotype": "unmeasured",
               "source_manifest_sha256": file_sha256(args.manifest),
               "worker_wall_gpu_count": cfg.worker_wall_gpu_count,
               "provider_timeout_s": provider_timeout_s,
               "target_scope": prior_config["target_profile"]["scope"],
               "allocation_elapsed_GPU_h": (time.time()-begun)/3600}
    receipt["native_input_receipt_sha256"] = {str(p): file_sha256(p) for p in native_receipts}
    atomic_json(root / "run_result.json", receipt)
    # A harness never self-issues a qualified receipt: qualification_only evidence for
    # the reviewed `trex campaign method-receipt`.
    atomic_json(root / "proteinmpnn_feedback_evidence.json", {**qualification, "status": "qualification_only",
                "feedback_receipt_sha256": file_sha256(root / "run_result.json"),
                "review_required": "only `trex campaign method-receipt` with an explicit reviewer issues status=qualified; this file is "
                "evidence for that review"})
    print(json.dumps({"status": "passed", "receipt": str(root / "run_result.json")}))


if __name__ == "__main__":
    main()
