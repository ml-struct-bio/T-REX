#!/usr/bin/env python3
"""Bounded real ProteinMPNN -> tranche -> AF2 controller-boundary smoke.

Runs in a frozen source snapshot under a GPU allocation. This tests fixed
actions and restart materialization, not Claude integration or binder phenotype.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from functools import partial
from dataclasses import replace
import socket
import math

from Bio.PDB import PDBParser, PDBIO, Select

from trex.af2_observation import file_sha256
from trex.archive import Archive
from trex.backends.af2 import prepare_af2_refilter_launch
from trex.campaign.runtime import RuntimePaths, WorkerSlot
from trex.execution.tranche_controller import TrancheController, evaluator_profile
from trex.execution.tranches import evaluation_tranche_size, MAX_ATTEMPTS
from trex.identity import digest, atomic_json
from trex.output_identity import chain_sequences
from trex.schemas import ActionCandidate, LaunchDecision, ResultRecord, TargetConstraint


def precheck_reservation(spec):
    """Bound the requested smoke before any predictor call; not qualification.

    Initial admission uses the real ledger quota/retry constants. A tail smoke
    additionally budgets its requested full pool. Preflight cost is reported
    separately, as in the existing harness accounting.
    """
    size = evaluation_tranche_size(spec)
    count = spec.get("native_output_count", 2)
    native = spec.get("native_cap_s", 120)
    cap, total = spec["canonical_evaluation_attempt_cap_s"], spec["total_gpu_h"]
    if type(count) is not int or count <= 0:
        raise ValueError("Invalid native output count")
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
           for v in (native, cap, total)):
        raise ValueError("Smoke requires finite positive resource bounds")
    admitted = count if spec.get("tail_probe", False) else min(count, size)
    reserved = (native + admitted * cap * MAX_ATTEMPTS) / 3600
    if reserved > total + 1e-10:
        raise ValueError("Smoke ceiling cannot cover native plus mandatory L/retry reservation")
    return {"evaluation_tranche_size": size, "reserved_upper_gpu_h": reserved,
            "preflight_cost_scope": "reported_separately"}


def qualification_target(spec, parent, target_chains, target_pdb):
    """Target structure of the frozen target profile.

    Default: the target chains extracted from the input
    parent. A redesign parent produced by a native generator can carry the target
    in another frame/representation (RFD3 writes recentred, quantised coordinates),
    which would bind every L observation to a target profile that is not the
    campaign's. ``campaign_target_pdb``/``campaign_target_sha256`` make the profile
    the campaign target itself, as in production; the parent's target chains must
    have exactly the campaign target's chain sequences.
    """
    campaign = spec.get("campaign_target_pdb")
    if campaign is None:
        structure = PDBParser(QUIET=True).get_structure("parent", str(parent))

        class TargetOnly(Select):
            def accept_chain(self, chain):
                return chain.id in target_chains
        io = PDBIO()
        io.set_structure(structure)
        io.save(str(target_pdb), TargetOnly())
        return target_pdb
    campaign = Path(campaign)
    if file_sha256(campaign) != spec.get("campaign_target_sha256"):
        raise ValueError("Campaign target changed")
    expected, observed = chain_sequences(campaign), chain_sequences(parent)
    if any(not expected.get(c) or observed.get(c) != expected[c] for c in target_chains):
        raise ValueError("Qualification parent target chains differ from the campaign target sequence")
    target_pdb.write_bytes(campaign.read_bytes())
    return target_pdb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    spec = json.loads(args.manifest.read_text())
    if not os.environ.get("SLURM_JOB_ID") or int(os.environ.get("SLURM_GPUS_ON_NODE", "0")) != 1:
        raise ValueError("One allocated GPU required")
    root, source = args.manifest.parent, Path(spec["source_root"])
    for rel, sha in spec["source_hashes"].items():
        if file_sha256(source / rel) != sha:
            raise ValueError("Smoke source changed: " + rel)
    target_chains = spec.get("target_chains", ["A"])
    binder_chain = spec.get("binder_chain", "B")
    observation_profile = spec.get("observation_profile", "canonical_af2_target_aligned")
    parent = Path(spec["input_pdb"])
    if file_sha256(parent) != spec["input_sha256"]:
        raise ValueError("Input changed")
    count = spec.get("native_output_count", 2)
    family = spec.get("native_family", "proteinmpnn_redesign")
    tail_probe = spec.get("tail_probe", False)
    native_cap = spec.get("native_cap_s", 120)
    if type(count) is not int or not 1 <= count <= 32:
        raise ValueError("Smoke requires 1..32 bounded native outputs")
    if family not in {"proteinmpnn_redesign", "rfdiffusion3", "pxdesign", "esmfold2_design"}:
        raise ValueError("Unreviewed smoke family")
    if family != "proteinmpnn_redesign":
        # Reject an impossible request before paying for the evaluator preflight.
        # Adapter capacity is distinct from a qualified production capability.
        from trex.methods.catalog import definition_for
        method_spec = definition_for(family).spec
        parameter = method_spec["work_budget"]["parameters"][0]
        bounds = method_spec["parameters"][parameter]
        if not bounds["min"] <= count <= min(bounds["max"], method_spec["work_budget"]["cap"]):
            raise ValueError("Requested smoke output count exceeds the native method contract")
    campaign_seed = spec.get("campaign_seed", 0)
    if type(campaign_seed) is not int or campaign_seed < 0:
        raise ValueError("Campaign seed must be a nonnegative integer")
    size = evaluation_tranche_size(spec)
    if tail_probe and (family != "proteinmpnn_redesign" or count <= size):
        raise ValueError(f"Tail smoke needs more than {size} ProteinMPNN samples")
    reservation = precheck_reservation(spec)
    atomic_json(root / "reservation_precheck.json", reservation)
    if family != "proteinmpnn_redesign":
        runtime_path = Path(spec["methods_runtime"])
        if file_sha256(runtime_path) != spec["methods_runtime_sha256"]:
            raise ValueError("Method runtime changed")
        os.environ["TREX_METHODS_RUNTIME"] = str(runtime_path)
    os.environ.update(TREX_CANONICAL_OBSERVATION_PROFILE=observation_profile, TREX_AF2_PROTOCOL="af2_refold",
                      TREX_EVALUATION_POLICY="sequence_evaluation_batches", TREX_STRUCTURAL_DIVERSITY_PROFILE="tm_score_0_6")
    begun = time.monotonic()
    bootstrap = root / "evaluator_preflight"
    launch = prepare_af2_refilter_launch(output_dir=bootstrap, parent_pdb=parent,
        target_chain=",".join(target_chains), binder_chain=binder_chain, gpu_id="0", python=Path(spec["backend_python"]),
        community_root=Path(spec["community_root"]), af2_data_dir=Path(spec["af2_data_dir"]),
        trex_repo_root=source, candidate_id="pipeline_qualification_evaluator_preflight", campaign_seed=0, config_delta={})
    with (bootstrap / "worker.log").open("w") as log:
        subprocess.run(launch.argv, env=launch.environment, cwd=source, stdout=log, stderr=subprocess.STDOUT,
                       timeout=spec["canonical_evaluation_attempt_cap_s"], check=True)
    preflight_seconds = time.monotonic() - begun
    report_path = bootstrap / "af2_refilter_result.json"
    report = json.loads(report_path.read_text())
    evaluator = evaluator_profile(report)
    target_pdb = qualification_target(spec, parent, target_chains, root / "target.pdb")
    # Explicit receipt input from the qualification manifest, not an inferred
    # +24 transform applied to arbitrary production PDBs.
    mapping = spec["target_residue_mapping"]
    target = TargetConstraint(spec["target_id"], "receptor", chain_ids=target_chains,
                              hotspots=spec.get("hotspots_author", []))
    if len(mapping) != spec["canonical_target_residues"]:
        raise ValueError("Smoke target mapping length differs from frozen scope")
    config = {"schema": "trex.tranche-controller", "mode": "fixed_qualification",
              "evaluation_tranche_size": size,
              "total_gpu_h": spec["total_gpu_h"], "canonical_evaluation_attempt_cap_s": spec["canonical_evaluation_attempt_cap_s"],
              "target_profile": {"target_id": target.target_id, "target_chains": target_chains,
                  "scope": spec["target_scope"], "structure_sha256": file_sha256(target_pdb),
                  "sequence_sha256": digest({c: list(chain_sequences(target_pdb)[c]) for c in target_chains}),
                  "residue_mapping": mapping, "mapping_sha256": digest(mapping)},
              "evaluator_profile": evaluator, "observation_profile": observation_profile}
    archive = Archive(root / "archive")
    tranches = TrancheController(archive, target=target, target_pdb=target_pdb, config=config)
    tranches.qualify_evaluator(report_path)
    archive.append(ResultRecord("qualification_parent", [], target.target_id, "qualification_input", {}, 0., "ok",
                                artifacts={"pdb_path": str(parent)}))
    # Only the count is set; every other native setting (ProteinMPNN sampling_temp
    # 0.1, model v_48_020, ...) stays at its official/original default.
    native_config = ({"num_seq_per_target": count}
                     if family == "proteinmpnn_redesign" else
                     {"num_designs": count} if family == "esmfold2_design" else {"num_samples": count})
    candidate = ActionCandidate('pipeline_qualification_' + family, [], 'qualification_parent' if family == 'proteinmpnn_redesign' else None, family, {**native_config, 'resource_lease': {'max_worker_gpu_h': native_cap / 3600, 'lease_expires_at': time.time() + spec.get('wall_limit_s', 720), 'verified_max_outputs': count}})
    archive.append(candidate)
    tranches.reserve_candidates([candidate], request_id="pipeline_qualification_fixed_wave")
    archive.append(LaunchDecision("pipeline_qualification_launch", "pipeline_qualification", candidate.candidate_id, "selected", None, system_reason="Fixed qualification"))
    os.environ.update(TREX_REPO_ROOT=str(source), TREX_COMPLEXA_PYTHON=spec["backend_python"],
                      TREX_LEGACY_COMPLEXA_REPO=str(Path(spec["community_root"]).parent))
    paths = RuntimePaths.from_environment()
    from trex import controller
    controller.TARGET_PDB_PATH = target_pdb
    controller.TARGET_CHAIN_IDS = tuple(target_chains)
    controller.TARGET_RES_COUNT = len(mapping)
    controller.RUN_SEED = campaign_seed
    pool = [WorkerSlot(0, "0")]
    pending = [candidate.candidate_id]
    dispatch = partial(controller._dispatch_candidate_to_gpu, runtime_paths=paths)
    if family != "proteinmpnn_redesign":
        # Operator-only native qualification entry, never a production capability
        # receipt. The real slot/parser/tranche/L path remains unchanged.
        from trex.backend_extensions import BackendLaunchContext
        from trex.methods.adapters import build_launch
        ordinary_dispatch = dispatch
        def native_dispatch(cand, *, gpu_id, archive, target, target_pdb, round_id, archive_root):
            native_candidate = replace(cand, config_delta=native_config)
            output = archive_root / "worker_outputs" / cand.candidate_id
            command = build_launch(BackendLaunchContext(candidate=native_candidate,
                output_root=output, target=target, target_pdb=Path(target_pdb), gpu_id=gpu_id,
                length_range=(spec["binder_length"], spec["binder_length"]),
                target_chains_csv=",".join(target_chains), binder_chain=binder_chain, campaign_seed=campaign_seed), qualification_smoke=True)
            with (output / "worker.log").open("w") as log:
                proc = subprocess.Popen(command.argv, cwd=command.cwd,
                    env={**os.environ, **command.env}, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True)
            return proc, command.output_dir, None, None, ",".join(target_chains), binder_chain
        def dispatch(cand, **kwargs):
            if cand.method_family != family:
                return ordinary_dispatch(cand, **kwargs)
            return tranches.guarded_dispatch(cand, lambda: native_dispatch(cand, **kwargs))
    attempts, resumed, tail_receipt = [], False, None
    for index in range(2 * count + 4):
        tranches.queue_evaluations(pending)
        if not pending:
            if tail_probe and tail_receipt is None:
                before = tranches.ledger.summary()
                batch = before["batches"][candidate.candidate_id]
                if (batch["primary_selected"] != size or not batch["tranche_evaluation_complete"]
                        or batch["pool_evaluation_complete"] or batch["unselected_tail"] < 1):
                    raise ValueError(f"Did not actually reach a complete {size}-unique tranche plus retained tail")
                before_state = tranches.ledger.read()
                archive = Archive(archive.root)
                tranches = TrancheController(archive, target=target, target_pdb=target_pdb, config=config)
                if tranches.ledger.read() != before_state:
                    raise ValueError("Reopen changed the drained tranche ledger")
                request_id = f"pipeline_qualification_operator_tail_plus{size}"
                rid = tranches.ledger.evaluate_more(candidate.candidate_id, request_id=request_id,
                                                    additional_unique=size)
                once = tranches.ledger.read()
                repeated = tranches.ledger.evaluate_more(candidate.candidate_id, request_id=request_id,
                                                         additional_unique=size)
                if repeated != rid or len(tranches.ledger.read()["obligations"]) != len(once["obligations"]):
                    raise ValueError("Repeated tail request duplicated obligations")
                tail_receipt = {"authority": "fixed_operator_qualification_not_Claude",
                    "requested_additional_unique": size, "round_id": rid, "before": before,
                    "after": tranches.ledger.summary(), "restart_and_retry_checked": True}
                atomic_json(root / "tail_request.json", tail_receipt)
                tranches.queue_evaluations(pending)
            if not pending:
                break
        by_id = {c.candidate_id: c for c in archive.iter_records(ActionCandidate)}
        started = controller._dispatch_pending_to_free_slots(pool, pending, by_id, archive=archive,
            target=target, target_pdb=str(target_pdb), archive_root=archive.root,
            round_id=index+1, dispatch_fn=dispatch, dispatch_retries={})
        if started != 1:
            raise ValueError("Expected one dispatch")
        slot = pool[0]
        try:
            rc = slot.proc.wait(timeout=(native_cap if index == 0 else spec["canonical_evaluation_attempt_cap_s"]) + 10)
        except subprocess.TimeoutExpired:
            from trex.backends.process_management import terminate_process_group
            terminate_process_group(slot.proc)
            raise
        elapsed = (time.time() - slot.launched_at)/3600
        candidate_id = slot.cand.candidate_id
        controller._parse_and_archive_slot(slot, rc=rc, archive=archive, target=target,
                                           chain_seq_ref=[0], elapsed_gpu_h=elapsed)
        attempts.append({"candidate_id": candidate_id, "return_code": rc, "worker_gpu_h": elapsed})
        slot.free()
        atomic_json(root / "progress.json", {"attempts": attempts, "ledger": tranches.ledger.summary()})
        if index == 0:
            # Reopen after native completion; the durable ledger must recreate
            # exactly the same required evaluations without counting new output.
            archive = Archive(archive.root)
            tranches = TrancheController(archive, target=target, target_pdb=target_pdb, config=config)
            resumed = True
    summary = tranches.ledger.summary()
    batch = summary["batches"][candidate.candidate_id]
    if not batch["pool_evaluation_complete"] or batch["final_rows"] != count or batch["primary_selected"] < 1:
        raise ValueError("Incomplete native-to-canonical pipeline: " + json.dumps(summary))
    if tail_probe and tail_receipt is None:
        raise ValueError("Tail extension did not execute")
    if tranches.evaluation_candidates():
        raise ValueError("Completed evaluations were requeued")
    total = sum(r.gpu_h for r in archive.iter_records(ResultRecord))
    if abs(total-summary["spent_gpu_h"]) > 1e-8:
        raise ValueError("Archive and ledger worker costs disagree")
    receipt = {"status": "passed", "scope": "fixed_controller_boundaries", "job_id": os.environ["SLURM_JOB_ID"],
               "node": socket.gethostname(), "native_family": family,
               "operator_native_qualification_entry": family != "proteinmpnn_redesign",
               "production_qualified": False, "tail_probe": tail_receipt,
               "evaluation_tranche_size": size, "reservation_precheck": reservation,
               "controller_reopened": resumed, "attempts": attempts, "ledger": summary,
               "preflight_worker_gpu_h": preflight_seconds/3600, "campaign_worker_gpu_h": total,
               "total_worker_gpu_h": preflight_seconds/3600+total, "elapsed_s": time.monotonic()-begun,
               "source_manifest_sha256": file_sha256(args.manifest),
               "target_scope": spec["target_scope"], "target_residues": len(mapping),
               "allocation_elapsed_GPU_h": (time.monotonic()-begun)/3600}
    from trex.execution.acceptance_scope import evidence
    receipt.update(evidence(archive.root / "tranche_controller_config.json", source,
                            ("af2_refold", "tranche_restart")))
    (root / "run_result.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
