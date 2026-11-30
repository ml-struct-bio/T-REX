#!/usr/bin/env python3
"""Fixed registered-parent -> paired extension -> all L -> reopen qualification.

Prepare phase uses a CPU allocation. Run phase uses one GPU worker. Both use the
same immutable source snapshot and controller ledger. This is a fixed, not an
agentic, qualification.

An imported-parent manifest names the parent, its binder/target chains and the H block.
A profile-bound manifest may instead name an
automatically admitted campaign parent (``parent_registration_id``), the
campaign's frozen target chains and solver profile come from the controller
config, and a pilot-level budget receipt is written first.

Preparation is charged under a unique, replay-safe charge ID per parent /
family set / Proton source revision / scheduler job, so a second
parent prepared in the same archive never collides with the first. Stale
unreserved plans of this parent (or plans whose parent has a confirmed geometry
failure) are retired with an explicit receipt before new plans are registered.
The production path in
the campaign controller is ``trex.proton.preparation`` (``proton.auto_prepare_stage_a``).
"""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE))

from trex.af2_observation import file_sha256
from trex.archive import Archive
from trex.identity import atomic_json, digest
from trex.execution.tranche_controller import TrancheController
from trex.proton.registry import (bind_candidate, register_parent, register_plan, retire_unusable_plans,
                                  source_revision)
from trex.proton.budget import pilot_budget_receipt, pilot_level_budget_receipt
from trex.proton.profiles import campaign_profile, request_fields
from trex.schemas import ActionCandidate, LaunchDecision, ResultRecord, TargetConstraint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--phase", choices=["prepare", "run"], required=True)
    args = parser.parse_args()
    root = args.manifest.parent
    spec = json.loads(args.manifest.read_text())
    for path, sha in spec["source_hashes"].items():
        if file_sha256(SOURCE / path) != sha:
            raise ValueError("Source changed: " + path)
    for path, sha in spec["input_hashes"].items():
        if file_sha256(Path(path)) != sha:
            raise ValueError("Frozen input changed: " + path)
    if not os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_CPUS_PER_TASK") != "4":
        raise ValueError("Bounded four-core scheduler allocation required")
    config = json.loads((root / "controller_config.json").read_text())
    target_pdb = root / "target.pdb"
    observation_profile = config.get("observation_profile", "canonical_af2_target_aligned")
    target_chains = list(config["target_profile"]["target_chains"])
    solver = campaign_profile(observation_profile, config.get("proton"))
    target = TargetConstraint(config["target_profile"]["target_id"], "receptor", chain_ids=target_chains)
    os.environ.update(TREX_CANONICAL_OBSERVATION_PROFILE=observation_profile, TREX_AF2_PROTOCOL="af2_refold",
        TREX_EVALUATION_POLICY="sequence_evaluation_batches", TREX_STRUCTURAL_DIVERSITY_PROFILE="tm_score_0_6",
        TREX_BACKEND_PLUGINS="trex.proton.adapter:backend", TREX_DISABLE_ENTRYPOINT_BACKENDS="1")
    archive = Archive(root / "archive")
    adapter = TrancheController(archive, target=target, target_pdb=target_pdb, config=config)
    auto_parent = spec.get("parent_registration_id")
    if auto_parent is None:
        parent_import = json.loads((root / "parent_import.json").read_text())
        adapter.qualify_evaluator(Path(parent_import["L_report"]["path"]))
    else:
        adapter.qualify_evaluator(Path(spec["evaluator_qualification_report"]))
    families = spec.get("families", ["H", "D", "E"])
    begun = time.monotonic()
    if args.phase == "prepare":
        if auto_parent is None:
            parent = register_parent(adapter, parent_import)
        else:
            from trex.proton.registry import load_parent
            parent = load_parent(adapter, auto_parent)
        if parent["admission"]["status"] != "admissible":
            raise ValueError("Parent failed complete PH admission")
        if auto_parent is not None:
            pilot = pilot_level_budget_receipt(adapter.ledger.read(), parents=spec.get("eligible_parents", 1),
                native_gpu_cap_h_per_block=180/3600, native_cpu_cap_core_h_per_block=4*180/3600,
                design_cpu_core_h=4*300/3600, cost_components={"source": "fixed qualification caps"})
            atomic_json(root / "pilot_level_budget_receipt.json", pilot)
            if pilot["admissible_blocks"] < 1:
                raise ValueError("Pilot-level budget cannot cover one complete paired block")
        budget = pilot_budget_receipt(adapter.ledger.read(), blocks=1, native_gpu_cap_h=180/3600,
            native_cpu_cap_core_h=4*180/3600, additional_cpu_core_h=4*300/3600,
            cost_components={"center_preparation_cpu_cap_s": 300, "native_cpu_threads": 4,
                "calibration": "not_in_this_fixed_smoke", "R": "not_in_this_fixed_smoke",
                "pH_fraction": "qualification-only allocation dedicated to one paired block; not a production campaign"})
        atomic_json(root / "pilot_budget_receipt.json", budget)
        if not budget["admission_possible"]:
            raise ValueError("Insufficient complete-block resource commitment")
        request = {"mode": "prepare_centers", "runtime_manifest": spec["runtime_manifest"],
            "runtime_manifest_sha256": file_sha256(Path(spec["runtime_manifest"])),
            "parent_pdb": parent["frozen_parent"]["path"], "parent_sha256": parent["frozen_parent"]["sha256"],
            "parent_registration": parent["path"], "parent_registration_sha256": parent["sha256"],
            "binder_chain": parent["chain_map"]["binder_chain"],
            **request_fields(solver, parent["chain_map"]["target_chains"]),
            "cpu_threads": 4, "families": families}
        request_path = root / "preparation_request.json"; atomic_json(request_path, request)
        env = os.environ.copy(); env["PYTHONPATH"] = str(SOURCE)
        t0 = time.monotonic()
        completed = subprocess.run([config["proton"]["python"], "-m", "trex.proton.runner", "--request",
            str(request_path), "--output", str(root / "prepared")], cwd=SOURCE, env=env, timeout=300)
        elapsed = time.monotonic()-t0
        # The same charge rule as the controller's automatic Stage A
        # preparation (CPU core-hours outside the GPU worker pool, 0 worker GPU-h).
        from trex.proton.preparation import charge_basis
        basis = charge_basis(elapsed, 4)
        charge = {"job_id": os.environ["SLURM_JOB_ID"], "return_code": completed.returncode,
                  "wall_s": elapsed, "allocated_threads": 4, "allocated_core_h": basis["cpu_core_h"],
                  "gpu_h": basis["gpu_h"], "charge_basis": basis["charge_basis"], "basis": basis["basis"]}
        atomic_json(root / "preparation_cost.json", charge)
        charge_id = "center_preparation:" + digest({"parent_id": parent["registration_id"], "families": families,
                                                    "source_revision": source_revision(),
                                                    "scheduler_job": os.environ["SLURM_JOB_ID"]})
        adapter.ledger.charge_ph_auxiliary(charge_id=charge_id, gpu_h=charge["gpu_h"], cpu_core_h=charge["allocated_core_h"],
                                          receipt_sha256=file_sha256(root / "preparation_cost.json"),
                                          kind="center_preparation", basis=charge["charge_basis"])
        completed.check_returncode()
        retired = retire_unusable_plans(adapter, parent_keys={parent["origin_parent_key"]},
                                        actor="operator:qualify_proton_pilot")
        plans = [register_plan(adapter, parent_id=parent["registration_id"], prepared_root=root / "prepared", family=f)
                 for f in families]
        atomic_json(root / "preparation_acceptance.json", {"status": "passed", "parent_id": parent["registration_id"],
            "PH_admission": parent["admission"], "plans": plans, "job_id": os.environ["SLURM_JOB_ID"],
            "charge_id": charge_id, "retired_plans": [r["center_plan_id"] for r in retired],
            "L_observed_for_redesigns": False, "source_manifest_sha256": file_sha256(args.manifest)})
        return
    prepared = json.loads((root / "preparation_acceptance.json").read_text())
    run_family = spec.get("run_family", "H")
    selected_plan = next(p for p in prepared["plans"] if p["family"] == run_family)  # preregistered smoke identity
    from trex.proton.registry import load_parent
    parent = load_parent(adapter, prepared["parent_id"])
    candidate = ActionCandidate(f'proton_pilot_fixed_{run_family}_block', [], parent['local_ref']['local_id'], 'proton_pottsmpnn_redesign', {'max_outputs': 8, 'center_plan_id': selected_plan['center_plan_id'], 'resource_lease': {'max_worker_gpu_h': 180 / 3600, 'lease_expires_at': time.time() + 3000, 'verified_max_outputs': 8}})
    candidate = bind_candidate(adapter, candidate)
    archive.append(candidate)
    adapter.reserve_candidates([candidate], request_id="proton_pilot_fixed_paired_wave")
    archive.append(LaunchDecision("proton_pilot_launch", "proton_pilot", candidate.candidate_id, "selected", None, system_reason="Fixed paired qualification"))
    os.environ.update(TREX_REPO_ROOT=str(SOURCE), TREX_COMPLEXA_PYTHON=spec["backend_python"],
                      TREX_LEGACY_COMPLEXA_REPO=str(Path(spec["community_root"]).parent))
    from trex.campaign.runtime import RuntimePaths, WorkerSlot
    from trex import controller
    controller.TARGET_PDB_PATH = target_pdb; controller.TARGET_CHAIN_IDS = tuple(target_chains)
    controller.TARGET_RES_COUNT = len(config["target_profile"]["residue_mapping"])
    controller.RUN_SEED = 0
    paths = RuntimePaths.from_environment()
    pool = [WorkerSlot(0, "0")]; pending = [candidate.candidate_id]; attempts = []
    dispatch = partial(controller._dispatch_candidate_to_gpu, runtime_paths=paths)
    for index in range(18):
        adapter.queue_evaluations(pending)
        if not pending: break
        by_id = {c.candidate_id: c for c in archive.iter_records(ActionCandidate)}
        started = controller._dispatch_pending_to_free_slots(pool, pending, by_id, archive=archive, target=target,
            target_pdb=str(target_pdb), archive_root=archive.root, round_id=index+1, dispatch_fn=dispatch, dispatch_retries={})
        if started != 1: raise ValueError("Expected one paired/native/L dispatch")
        slot = pool[0]
        try: rc = slot.proc.wait(timeout=190)
        except subprocess.TimeoutExpired:
            slot.proc.kill(); slot.proc.wait(); raise
        elapsed = (time.time()-slot.launched_at)/3600
        controller._parse_and_archive_slot(slot, rc=rc, archive=archive, target=target, chain_seq_ref=[0], elapsed_gpu_h=elapsed)
        attempts.append({"candidate_id": slot.cand.candidate_id, "return_code": rc, "worker_gpu_h": elapsed})
        slot.free()
        if index == 0:
            archive = Archive(archive.root)
            adapter = TrancheController(archive, target=target, target_pdb=target_pdb, config=config)
    summary = adapter.ledger.summary(); batch = summary["batches"][candidate.candidate_id]
    total = sum(r.gpu_h for r in archive.iter_records(ResultRecord))
    if not batch["paired_canonical_evaluation_complete"] or batch["final_rows"] != 8 or abs(total-summary["spent_gpu_h"]) > 1e-8:
        raise ValueError("Incomplete paired bridge or cost mismatch: " + json.dumps(summary))
    atomic_json(root / "run_result.json", {"status": "passed_fixed_paired_boundaries", "job_id": os.environ["SLURM_JOB_ID"],
        "attempts": attempts, "ledger": summary, "wall_s": time.monotonic()-begun,
        "agentic_proton_pilot_qualified": False, "expansion_enabled": False, "parent_roots": 1,
        "scope_limit": f"one campaign-derived parent / one {run_family} block, not complete H/D/E pilot",
        "solver_profile": solver["profile_id"], "desired_direction": solver["desired_direction"],
        "source_manifest_sha256": file_sha256(args.manifest)})


if __name__ == "__main__":
    main()
