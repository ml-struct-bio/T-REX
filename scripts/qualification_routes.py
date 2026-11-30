"""Operator qualification routes; never infer completed scoring from a family name."""
from __future__ import annotations

import hashlib
import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path

from trex.archive import Archive
from trex.refilter_roles import CANONICAL_SCORE_CONVERSION
from trex.schemas import ActionCandidate, ResultRecord


def canonical_inputs(native, target_sequence, *, evaluation_config=None):
    """Parser order and unique sequences; the resolved quota never changes native work."""
    from trex.execution.tranches import evaluation_tranche_size
    from trex.methods.contracts import complex_identity
    quota = evaluation_tranche_size(evaluation_config)
    selected, seen = [], set()
    for row in native:
        protein = complex_identity(Path(row.artifacts["pdb_path"]), target_sequence)["binder_sequence"]
        if protein not in seen:
            selected.append(row)
            seen.add(protein)
        if len(selected) == quota:
            break
    return selected


def canonical_ready(row, protocol):
    metrics = row.metrics
    values = [metrics.get(k) for k in ("pLDDT", "iPAE", "binder_scRMSD")]
    return (
        row.exit_status == "ok"
        and row.bins.get("output_chain_identity") == "verified"
        and row.bins.get("scoring_protocol_status") == "verified"
        and row.bins.get("scoring_protocol_id") == protocol
        and row.bins.get("needs_canonical_score_conversion") != "1"
        and all(type(v) in (int, float) and math.isfinite(v) for v in values)
        and 0 <= values[0] <= 100 and 0 <= values[1] <= 1 and values[2] >= 0
    )


def complete_route(native, actions, run_stage, *, protocol):
    """Qualify one deterministically chosen lineage, not the best-scoring result.

    ``actions`` is refreshed after each stage because the production parser creates
    downstream jobs. Unverified native scores must go through canonical AF2 even
    when the generator itself uses AF2. No native score is relabeled here.
    """
    if not native:
        raise RuntimeError("Native stage produced no structures")
    parent = min(native, key=lambda row: row.result_id)
    if canonical_ready(parent, protocol):
        canonical = [parent]
        route = "verified_native"
    else:
        followups = [c for c in actions()
                     if c.method_family == "structure_refilter"
                     and c.parent_result_id == parent.result_id
                     and c.refilter_role == CANONICAL_SCORE_CONVERSION]
        if not followups:
            raise RuntimeError("Production parser did not queue canonical AF2 for selected native parent")
        canonical = run_stage(min(followups, key=lambda c: c.candidate_id), 2)
        if not canonical or any(parent.result_id not in row.parent_ids for row in canonical):
            raise RuntimeError("Canonical AF2 output has missing/wrong parent lineage")
        route = "canonical_followup"
    if not all(canonical_ready(row, protocol) for row in canonical):
        raise RuntimeError("Canonical AF2 metrics, protocol or chain identity are unverified")
    evaluated = min(canonical, key=lambda row: row.result_id)
    esm = [c for c in actions() if c.method_family == "esmfold2_full"
           and c.parent_result_id == evaluated.result_id]
    if not esm:
        raise RuntimeError("Required full ESMFold2 evaluation was not queued")
    independent = run_stage(min(esm, key=lambda c: c.candidate_id), 3)
    if not independent or any(
        row.method_family != "esmfold2_full"
        or row.exit_status != "ok"
        or evaluated.result_id not in row.parent_ids
        or row.bins.get("output_chain_identity") != "verified"
        or row.bins.get("scoring_protocol_status") != "verified"
        or row.bins.get("evaluation_status") != "completed"
        or {"pLDDT", "iPAE", "binder_scRMSD"} & row.metrics.keys()
        for row in independent
    ):
        raise RuntimeError("Independent evaluation has invalid lineage/status or leaks canonical scores")
    return canonical, independent, {
        "native_result_count": len(native), "selected_native_result_id": parent.result_id,
        "selection_rule": "smallest result_id, independent of quality metrics",
        "canonical_route": route, "qualified_lineages": 1,
        "all_native_outputs_evaluated": len(native) == 1,
    }


def restore_native(source, destination, expected):
    """Import a completed native-only qualification into a separate audit archive.

    Used after an explicit native-only run or qualification-harness failure,
    not to relaunch generators or mutate the source archive. The source run's
    GPU cost is retained and explicitly labeled.
    Source reports that are running, timed out, incomplete or already evaluated
    cannot be resumed this way.
    """
    source = Path(source).resolve()
    files = [source / "report.json", source / "archive/result_records.jsonl",
             source / "archive/action_candidates.jsonl"]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    prior = json.loads(files[0].read_text())
    if prior.get("status") not in {"failed", "native_passed"} or len(prior.get("stages", [])) != 1:
        raise ValueError("Resume requires a completed native-only qualification")
    if any(prior.get(key) != value for key, value in expected.items()):
        raise ValueError("Resume target/family/config identity differs")
    stage = prior["stages"][0]
    if (stage.get("returncode") != 0 or stage.get("timeout") is not False
            or stage.get("restart_replay_idempotent") is not True
            or not stage.get("result_ids")
            or not math.isclose(stage["worker_gpu_h"], stage["archived_gpu_h"], abs_tol=1e-8)):
        raise ValueError("Native worker/parser/accounting did not pass before resume")
    archive = Archive(source / "archive")
    results = list(archive.iter_records(ResultRecord))
    candidates = list(archive.iter_records(ActionCandidate))
    native = [row for row in results if row.result_id in stage["result_ids"]]
    if len(native) != len(set(stage["result_ids"])) or any(
        row.exit_status != "ok" or row.method_family != expected["family"]
        or row.target_id != expected["target_id"]
        or stage["candidate"] not in row.parent_ids
        or row.bins.get("output_chain_identity") != "verified"
        or not row.artifacts.get("pdb_path") for row in native
    ):
        raise ValueError("Native archive identity/records are incomplete")
    artifact_hashes = {row.artifacts["pdb_path"]:
                      hashlib.sha256(Path(row.artifacts["pdb_path"]).read_bytes()).hexdigest()
                      for row in native}
    if not any(c.candidate_id == stage["candidate"]
               and c.method_family == expected["family"]
               and c.config_delta == expected["config_delta"] for c in candidates):
        raise ValueError("Native launch identity differs")
    if any(hashlib.sha256(Path(p).read_bytes()).hexdigest() != digest for p, digest in hashes.items()):
        raise ValueError("Source archive changed while importing")
    for row in candidates + results:
        destination.append(row)
    return native, {**stage, "reused_from": str(source),
                    "cost_scope": "historical_native_cost_not_new_compute"}, {
        "source_directory": str(source), "source_files_sha256": hashes,
        "source_artifacts_sha256": artifact_hashes,
        "native_worker_reexecuted": False,
    }


def wait_worker(process, seconds):
    deadline = time.monotonic() + seconds
    while process.poll() is None and time.monotonic() < deadline:
        try:
            process.wait(timeout=min(20, max(.01, deadline - time.monotonic())))
        except subprocess.TimeoutExpired:
            print("qualification worker still running", flush=True)
    timed_out = process.poll() is None
    if timed_out:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=15)
    return process.returncode, timed_out
