"""Independent raw-observation audit of a completed fixed native/tranche smoke."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trex.af2_observation import file_sha256, verify_observation
from trex.archive import Archive
from trex.identity import RecordRef, atomic_json, digest
from trex.schemas import ResultRecord, to_jsonable
from trex.output_identity import chain_sequences
from trex.af2_protocol import refilter_protocol
from trex.observation_binding import verify_completed_binding
from trex.backends.af2 import canonical_l_seed, frozen_campaign_seed
from trex.execution.tranches import drain_complete, resolved_obligation, evaluation_tranche_size


def audit_target_scope(spec, config, result):
    """Read the frozen target contract; no target-specific residue assumptions."""
    parent = Path(spec["input_pdb"])
    assert file_sha256(parent) == spec["input_sha256"], "Input changed"
    profile = config["target_profile"]
    chains = spec.get("target_chains", ["A"])
    assert profile["target_chains"] == chains
    sequences = chain_sequences(parent)
    selected = {c: sequences[c] for c in chains}
    count = sum(len(s) for s in selected.values())
    assert digest({c: list(s) for c, s in selected.items()}) == profile["sequence_sha256"]
    assert count == len(profile["residue_mapping"]) == spec["canonical_target_residues"]
    assert digest(profile["residue_mapping"]) == profile["mapping_sha256"]
    assert profile["residue_mapping"] == spec["target_residue_mapping"]
    assert profile["target_id"] == spec["target_id"]
    assert result["target_scope"] == profile["scope"] == spec["target_scope"]
    assert result["target_residues"] == count
    assert config["observation_profile"] == spec.get("observation_profile", "canonical_af2_target_aligned")
    assert evaluation_tranche_size(config) == evaluation_tranche_size(spec)
    return selected, count


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--scheduler-job-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.run_dir
    spec = json.loads((root / "manifest.json").read_text())
    result = json.loads((root / "run_result.json").read_text())
    assert result["status"] == "passed" and result["controller_reopened"]
    assert result["source_manifest_sha256"] == file_sha256(root / "manifest.json")
    for rel, sha in spec["source_hashes"].items():
        assert file_sha256(Path(spec["source_root"]) / rel) == sha, rel
    assert result["native_family"] == spec["native_family"]
    ledger = json.loads((root / "archive/sequence_tranches.json").read_text())
    batches = result["ledger"]["batches"]
    assert len(batches) == 1 and drain_complete(result["ledger"]["barrier"])
    batch = next(iter(batches.values()))
    assert batch["final_rows"] == spec["native_output_count"] and batch["pool_evaluation_complete"]
    assert batch["incomplete"] == 0 and result["ledger"]["reserved_gpu_h"] == 0
    records = list(Archive(root / "archive").iter_records(ResultRecord))
    config = json.loads((root / "archive/tranche_controller_config.json").read_text())
    bindings = {}
    by_ref = {digest(RecordRef(ledger["archive_id"], "result", r.result_id,
                             digest(to_jsonable(r))).to_dict()): r for r in records}
    for obs in ledger["obligations"].values():
        assert obs["status"] == "complete"
        row = by_ref[digest(obs["receipt_ref"])]
        assert row.bins["evaluation_key"] == obs["evaluation_key"]
        report_path = Path(row.artifacts["af2_report_path"])
        assert file_sha256(report_path) == row.artifacts["af2_report_sha256"]
        # Storage-v2 obligations reference their final row; resolve before binding.
        campaign_seed = frozen_campaign_seed(config)
        bindings[str(report_path.resolve())] = verify_completed_binding(resolved_obligation(ledger, obs),
            json.loads(report_path.read_text()), target_profile=config["target_profile"],
            evaluator_profile=config["evaluator_profile"],
            expected_seed=0 if campaign_seed is None else canonical_l_seed(obs["obligation_id"], campaign_seed))
    reports = list((root / "archive").rglob("af2_refilter_result.json"))
    assert len(reports) == batch["valid_canonical_evaluation_complete"] == len(ledger["obligations"])
    assert {str(path.resolve()) for path in reports} == set(bindings)
    checked = []
    target_sequences, target_length = audit_target_scope(spec, config, result)
    assert evaluation_tranche_size(ledger) == evaluation_tranche_size(config)
    for path in reports:
        report = json.loads(path.read_text())
        raw = verify_observation(report, path.parent)
        assert report["execution_input"]["seed"] == 0
        assert report["observation_profile"] == config["observation_profile"]
        assert report["scoring_protocol"] == refilter_protocol("af2_refold",
            model_names=["model_1_multimer_v3"], num_recycles=3, use_initial_guess=True)
        sequences = chain_sequences(Path(report["input_pdb"]))
        assert {c: sequences[c] for c in target_sequences} == target_sequences
        with np.load(report["metric_audit"]["confidence_file"], allow_pickle=False) as saved:
            assert int(saved["target_length"]) == target_length
        checked.append({"path": str(path), "sha256": file_sha256(path), "raw_metrics": raw,
                        "binding_verification": bindings[str(path.resolve())]})
    assert abs(sum(r.gpu_h for r in records) - result["ledger"]["spent_gpu_h"]) < 1e-8
    scheduler = subprocess.check_output(["sacct", "-j", args.scheduler_job_id,
        "--format=JobID,State,ElapsedRaw,AllocTRES", "-n", "-P"], text=True)
    # Slurm's numeric job ID and array display ID can differ. Resolve the ID
    # recorded by the worker, instead of trusting an operator-supplied label.
    recorded_job = subprocess.check_output(["sacct", "-j", result["job_id"],
        "--format=JobID", "-n", "-P"], text=True)
    recorded_allocations = {line.strip() for line in recorded_job.splitlines()
                            if line.strip() and "." not in line}
    assert args.scheduler_job_id in recorded_allocations, "Scheduler identity differs from worker receipt"
    from trex.execution.acceptance_scope import evidence
    atomic_json(args.output, {"status": "passed", "scope": "fixed native scale, exact receipt joins and raw canonical L; no production promotion",
        **evidence(root / "archive/tranche_controller_config.json", Path(spec["source_root"]),
                   ("af2_refold", "tranche_restart")),
        "job_id": os.environ.get("SLURM_JOB_ID"), "node": socket.gethostname(),
        "scheduler_job_id": args.scheduler_job_id, "scheduler_receipt": scheduler,
        "manifest_sha256": file_sha256(root / "manifest.json"),
        "result_sha256": file_sha256(root / "run_result.json"), "archive_id": ledger["archive_id"],
        "requested_outputs": spec["native_output_count"], "coverage": batch,
        "worker_GPU_h": result["total_worker_gpu_h"],
        "allocation_elapsed_GPU_h": result["allocation_elapsed_GPU_h"],
        "raw_reports": checked, "production_qualified": False, "experimental_endpoints": "unmeasured"})
    print(json.dumps({"status": "passed", "coverage": batch, "output": str(args.output)}))


if __name__ == "__main__":
    main()
