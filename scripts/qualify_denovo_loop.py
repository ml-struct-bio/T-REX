#!/usr/bin/env python3
"""Two real configured-LLM -> native generator -> L rounds and control smoke.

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
from trex.campaign.runtime import RuntimePaths, WorkerSlot
from trex.execution.campaign_runtime import queue_approved_generation
from trex.execution.tranche_controller import TrancheController
from trex.execution.tranches import drain_complete
from trex.identity import atomic_json, digest
from trex.live_tick import LiveTickConfig, run_live_tick
from trex.schemas import ActionCandidate, ResultRecord, TargetConstraint


def with_role_model(cfg, model, *, base_url=None):
    """Bind both roles explicitly; unavailable models never fall back here."""
    if not isinstance(model, str) or not model or any(c.isspace() for c in model):
        raise ValueError("Explicit nonempty LLM model identifier required")
    from trex.llm.registry import detect_provider, validate_local_qwen_endpoint
    if detect_provider(model, campaign=True) == "vllm":
        validate_local_qwen_endpoint(base_url or "")
    elif base_url:
        raise ValueError("Claude CLI qualification cannot use an API endpoint")
    return replace(cfg, planner=replace(cfg.planner, model=model, base_url=base_url),
                   supervisor=replace(cfg.supervisor, model=model, base_url=base_url))


OUTPUT_BOUND_PARAMETER = {"rfdiffusion3": "num_samples", "pxdesign": "return_topk"}


def qualification_method(family, *, length_range=None):
    """The method's own native-API domain: no smoke cap, no `required` count.

    Omitting a parameter runs the official/initial default (trex.methods.official_defaults).
    An exact-length method (PXDesign) additionally takes the Planner's required integer
    ``binder_length`` inside ``length_range``.
    """
    from trex.methods.catalog import definition_for
    if family not in OUTPUT_BOUND_PARAMETER:
        raise ValueError("Unsupported de novo qualification method")
    spec = definition_for(family).spec
    parameters = {}
    for name, rule in spec["parameters"].items():
        if rule["type"] == "enum":
            parameters[name] = {"enum": list(rule["values"])}
        else:
            parameters[name] = {"type": "integer", "minimum": rule["min"], "maximum": rule["max"]}
    from trex.length_policy import EXACT_LENGTH_PARAMETER, request_mode
    if request_mode(family) == "exact":
        native_lo, native_hi = spec["length_range"]
        if (not isinstance(length_range, (tuple, list)) or len(length_range) != 2
                or any(type(value) is not int for value in length_range)
                or not native_lo <= length_range[0] <= length_range[1] <= native_hi):
            raise ValueError(f"{family} needs an integer binder length range inside its native API "
                             f"{spec['length_range']}; got {length_range!r}")
        lo, hi = length_range
        parameters[EXACT_LENGTH_PARAMETER] = {"type": "integer", "minimum": lo, "maximum": hi, "required": True}
    default = spec["parameters"][OUTPUT_BOUND_PARAMETER[family]]["default"]
    bound = {"kind": "qualified_exact_parameter_bound", "parameter": OUTPUT_BOUND_PARAMETER[family],
             "default": default}
    description = {"rfdiffusion3": "RFdiffusion3 (official binder sampler; official 8 designs per launch)",
                   "pxdesign": "PXDesign extended preset (official N_sample 500, return_topk 5)"}[family]
    return parameters, bound, description


def target_description(target_profile):
    """The frozen target the qualification task names: the prior run's target ID and chains
    (``tranche_controller_config.json`` target_profile)."""
    chains = [str(chain) for chain in target_profile["target_chains"]]
    return f"{target_profile['target_id']} ({'chain' if len(chains) == 1 else 'chains'} {', '.join(chains)})"


def qualification_sample_cap(spec, prior, prior_manifest):
    """Optional explicit first-launch count; only 16 with an actual full16 fixed-scale receipt."""
    initial = spec.get("initial_native_samples")
    if initial is None:
        return None
    if type(initial) is not int or initial != 16:
        raise ValueError("Explicit scale qualification requires initial_native_samples=16")
    batches = list(prior.get("ledger", {}).get("batches", {}).values())
    family = spec.get("method_family", "rfdiffusion3")
    if (prior.get("native_family") != family
            or prior_manifest.get("native_family") != family
            or prior_manifest.get("native_output_count") != 16 or len(batches) != 1
            or batches[0].get("unique_sequences") != 16
            or batches[0].get("valid_canonical_evaluation_complete") != 16
            or not batches[0].get("pool_evaluation_complete")):
        raise ValueError("Native 16 and 16 distinct canonical L receipts are required")
    return 16


def qualification_gpu_layout(model, allocated_gpus, server_config=None):
    """This helper runs one scientific worker; local serving owns GPU1."""
    from trex.llm.registry import detect_provider
    if detect_provider(model, campaign=True) == "vllm":
        if allocated_gpus != 2 or not server_config or server_config.get("gpu") != "1":
            raise ValueError("Qwen native qualification requires worker GPU0 and owned serving GPU1")
        return {"scientific_worker_gpus": 1, "serving_gpus": 1}
    if allocated_gpus != 1 or server_config:
        raise ValueError("Claude native qualification requires exactly one scientific GPU")
    return {"scientific_worker_gpus": 1, "serving_gpus": 0}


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
    gpu_layout = None
    if not args.decision_only:
        gpu_layout = qualification_gpu_layout(spec.get("llm_model", "claude-cli/claude-opus-5"),
            int(os.environ.get("SLURM_GPUS_ON_NODE", "0")),
            json.loads(os.environ.get("TREX_LOCAL_SERVER_CONFIG", "{}")))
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
    family = spec.get("method_family", "rfdiffusion3")
    os.environ["TREX_METHODS_RUNTIME"] = spec["methods_runtime"]
    prior_root = Path(spec["pipeline_qualification_root"])
    prior = json.loads((prior_root / "run_result.json").read_text())
    if prior.get("status") != "passed" or not prior.get("controller_reopened"):
        raise ValueError("The real-pipeline qualification at pipeline_qualification_root is incomplete")
    prior_manifest = json.loads((prior_root / "manifest.json").read_text())
    sample_cap = qualification_sample_cap(spec, prior, prior_manifest)
    length_range = tuple(spec.get("binder_length_range") or (spec["binder_length"], spec["binder_length"]))
    native_parameters, output_bound, method_description = qualification_method(family, length_range=length_range)
    if sample_cap is not None:
        scale_ref = spec["scale_qualification_audit"]
        if file_sha256(Path(scale_ref["path"])) != scale_ref["sha256"]:
            raise ValueError("Scale audit changed")
        scale = json.loads(Path(scale_ref["path"]).read_text())
        if (scale.get("status") != "passed"
                or scale.get("manifest_sha256") != file_sha256(prior_root / "manifest.json")
                or scale.get("result_sha256") != file_sha256(prior_root / "run_result.json")):
            raise ValueError("Independent scale audit does not bind this native receipt")
    sample_instruction = ("For the first launch propose exactly 16 samples to test full tranche feedback; afterwards "
                          "choose counts within the native domain and the frozen budget." if sample_cap == 16 else
                          "Choose native settings within the qualified native domain and the frozen GPU-h budget; "
                          "an omitted setting runs its official default (see omitted_parameter_defaults).")
    # The pipeline_qualification_root receipt demonstrates the native output shape. This job qualifies the
    # adapter/runtime, so its temporary capability is explicitly qualification-only.
    native_sources = spec["native_sources"]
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
    observation_profile = prior_config.get("observation_profile", "canonical_af2_target_aligned")
    target_chains = prior_config["target_profile"]["target_chains"]
    frozen_target = target_description(prior_config["target_profile"])
    os.environ.update(TREX_CAMPAIGN_GOAL_PROFILE="target_frame_campaign", TREX_INFORMATION_PROFILE="target_frame_task_context",
        TREX_PLANNER_CARD_PROFILE="hypothesis_cards", TREX_CONTROLLER_POLICY="llm_adaptive",
        TREX_CANONICAL_OBSERVATION_PROFILE=observation_profile, TREX_AF2_PROTOCOL="af2_refold",
        TREX_EVALUATION_POLICY="sequence_evaluation_batches", TREX_STRUCTURAL_DIVERSITY_PROFILE="tm_score_0_6",
        TREX_REPO_ROOT=str(source), TREX_COMPLEXA_PYTHON=prior_manifest["backend_python"],
        TREX_LEGACY_COMPLEXA_REPO=str(Path(prior_manifest["community_root"]).parent))
    # These parameter domains are the method's catalog native-API domain
    # (qualification_method). Workload is bounded by resource leases.
    qualification = {"schema": "trex.method-qualification.v1", "status": "qualification_only",
        "method_family": family,
        "scope": ("same_target_native16_L_and_feedback" if sample_cap == 16
                  else "same_target_native_domain_feedback_loop_qualification"),
        "target_profile_sha256": digest(prior_config["target_profile"]),
        "evaluator_profile_sha256": digest(prior_config["evaluator_profile"]),
        "native_sources": {name: file_sha256(source / name) for name in native_sources},
        "runtime_files": spec["native_runtime_hashes"],
        "receipt_sha256": file_sha256(prior_root / "run_result.json"),
        "native_parameters": native_parameters,
        # The length domain this qualification actually covered
        # (every launch is checked below to lie inside length_range).
        "length_domain": {"minimum": length_range[0], "maximum": length_range[1],
                          "basis": "every qualification launch used this binder length request (launch length_range verified)"},
        "output_bound_semantics": output_bound,
        "control_support": {"stop": True, "extend_current_process_lease": True,
                            "checkpoint_resume": False, "change_running_sample_count": False}}
    qualification_path = root / f"{family}_qualification.json"
    atomic_json(qualification_path, qualification)
    config = {**prior_config, "mode": "adaptive_qualification", "explicit_adaptive_qualification": True, "total_gpu_h": spec["total_gpu_h"],
              "campaign": {"capabilities": {family: {
                  "qualification_receipt": str(qualification_path), "qualification_sha256": file_sha256(qualification_path)}},
                  "provider_limits": spec["provider_limits"],
                  "observation_protocols": {observation_profile: {"kind": "af2_refold", "qualified": True}},
                  "qualification_task": f"This is a bounded two-round de novo transport/action qualification, not a production campaign. Generate from the frozen {frozen_target} target only, with its registered hotspot and binder length. Only {method_description} is executable here, followed by mandatory canonical L. {sample_instruction} There is no execution parent for de novo generation. After the first tranche drains, inspect actual L feedback before proposing another justified small action. Abstention is allowed but leaves next-dispatch qualification incomplete. Standalone re-evaluation is unavailable; do not create cards with empty method families. The final existing-work control means a Supervisor typed execution action such as stop, NOT a control measurement or biological experiment. No experimental phenotype is measured."}}
    target_pdb = prior_root / "target.pdb"
    target = TargetConstraint(prior_config["target_profile"]["target_id"], "receptor", chain_ids=target_chains, hotspots=prior_manifest["hotspots_author"])
    archive = Archive(root / "archive")
    adapter = TrancheController(archive, target=target, target_pdb=target_pdb, config=config)
    adapter.qualify_evaluator(report_path)
    from trex import controller
    controller.TARGET_PDB_PATH = target_pdb
    controller.TARGET_CHAIN_IDS = tuple(target_chains)
    controller.TARGET_RES_COUNT = len(prior_config["target_profile"]["residue_mapping"])
    controller.RUN_SEED = spec.get("campaign_seed", 0)
    controller.LENGTHS_PER_TARGET[target.target_id] = length_range
    paths = RuntimePaths.from_environment()
    cfg = LiveTickConfig()
    cfg = with_role_model(cfg, spec.get("llm_model", cfg.planner.model), base_url=spec.get("llm_base_url"))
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
    if sample_cap == 16 and native.config_delta.get("num_samples") != 16:
        raise ValueError("Native action does not match the declared initial qualification count")
    if args.decision_only:
        atomic_json(root / "run_result.json", {"status": "passed", "scope": "real_provider_build_action_CPU_preflight",
            "requested_llm_model": cfg.planner.model,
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
    for index in range(2 * 16 + 2):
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
            rc = slot.proc.wait(timeout=(spec["native_cap_s"] if slot.cand.method_family == family else config["canonical_evaluation_attempt_cap_s"]) + 10)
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
    if sample_cap == 16 and batch["valid_canonical_evaluation_complete"] != 16:
        raise ValueError("Full tranche feedback requires 16 distinct completed L observations")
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
    for index in range(2 * 16 + 2):
        adapter.queue_evaluations(pending)
        if not pending:
            break
        by_id = {c.candidate_id: c for c in archive.iter_records(ActionCandidate)}
        started = controller._dispatch_pending_to_free_slots(pool, pending, by_id, archive=archive, target=target,
            target_pdb=str(target_pdb), archive_root=archive.root, round_id=index+101,
            dispatch_fn=dispatch, dispatch_retries={})
        if started != 1:
            raise ValueError("Feedback action did not dispatch")
        slot = pool[0]
        try:
            rc = slot.proc.wait(timeout=(spec["native_cap_s"] if slot.cand.method_family == family else config["canonical_evaluation_attempt_cap_s"])+10)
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
    native_receipts = list((archive.root / "worker_outputs").glob("*/results/launch.json"))
    if len(native_receipts) != 2:
        raise ValueError("Missing two exact native launch receipts")
    for native_path in native_receipts:
        launch = json.loads(native_path.read_text())
        if (launch["family"] != family or launch["qualification_smoke"] or launch["parent"] is not None
                or launch["hotspots_author"] != target.hotspots
                or not (length_range[0] <= launch["length_range"][0] <= launch["length_range"][1] <= length_range[1])
                or (family == "rfdiffusion3" and launch["length_range"] != list(length_range))
                or launch["protocol"]["asset_digest"] != spec["native_asset_digest"]):
            raise ValueError("Native launch differs from frozen de novo qualification")
    before = adapter.ledger.read()
    reopened = TrancheController(Archive(archive.root), target=target, target_pdb=target_pdb, config=config)
    if reopened.ledger.read() != before or reopened.evaluation_candidates():
        raise ValueError("Completed de novo obligations changed on restart")
    receipt = {"status": "passed", "scope": "real_provider_denovo_L_feedback_dispatch", "family": family, "controller_reopened": True,
               "requested_llm_model": cfg.planner.model,
               "initial_native_parameters": native.config_delta,
               "first_tranche_unique_L": batch["valid_canonical_evaluation_complete"],
               "tested_native_parameters": native_parameters,
               "job_id": os.environ["SLURM_JOB_ID"], "first_tick": first, "feedback": feedback, "control": control,
               "feedback_native_candidate_id": feedback_native_id,
               "attempts": attempts, "ledger": adapter.ledger.summary(), "experimental_phenotype": "unmeasured",
               "source_manifest_sha256": file_sha256(args.manifest),
               "worker_wall_gpu_count": cfg.worker_wall_gpu_count,
               "provider_timeout_s": provider_timeout_s,
               "target_scope": prior_config["target_profile"]["scope"],
               "allocation_elapsed_GPU_h": (time.time()-begun)/3600 * sum(gpu_layout.values()),
               "gpu_layout": gpu_layout,
               "allocation_cost_scope": "decision_and_scientific_phase_excludes_server_startup",
               "serving_elapsed_GPU_h": (time.time()-begun)/3600 * gpu_layout["serving_gpus"]}
    receipt["native_input_receipt_sha256"] = {str(p): file_sha256(p) for p in native_receipts}
    atomic_json(root / "run_result.json", receipt)
    # A harness never self-issues a qualified receipt: it records the passed loop as
    # qualification_only evidence for the reviewed `trex campaign method-receipt`.
    atomic_json(root / f"{family}_feedback_evidence.json", {**qualification, "status": "qualification_only",
                "feedback_receipt_sha256": file_sha256(root / "run_result.json"),
                "review_required": "only `trex campaign method-receipt` with an explicit reviewer issues status=qualified; this file is "
                "evidence for that review"})
    print(json.dumps({"status": "passed", "receipt": str(root / "run_result.json")}))


if __name__ == "__main__":
    main()
