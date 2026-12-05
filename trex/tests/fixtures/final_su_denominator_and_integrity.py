"""Fixtures and helpers that ``test_final_su_denominator_and_integrity.py`` shares with other test modules."""

import hashlib
import json
import stat
from types import SimpleNamespace
from trex.archive import Archive
from trex.evaluation_policy import ResolvedEvaluationPolicy, legacy_baseline, record_binding
from trex.execution import cutoff
from trex.identity import digest
from trex.schemas import ResultRecord


STRICT_BINS = {"observation_profile": "canonical_af2_binder_aligned", "evaluation_status": "complete", "canonical_primary": "true",
               "canonical_evaluation_class": "strict", "refilter_role": "canonical_score_conversion"}


STRICT_POLICY = ResolvedEvaluationPolicy(STRICT_BINS["observation_profile"], legacy_baseline())


STRICT_BINS = {**STRICT_BINS, **record_binding(STRICT_POLICY)}


def _record(rid="r1", *, canonical=True, artifacts=None):
    return ResultRecord(result_id=rid, parent_ids=[], target_id="T", method_family="structure_refilter",
                         metrics={"pLDDT": 95.0, "iPAE": 0.1, "binder_scRMSD": 1.0},
                          gpu_h=0.1, exit_status="ok",
                        artifacts=artifacts or {}, bins=dict(STRICT_BINS) if canonical else {})


def _run(tmp_path, *, profile="canonical_af2_binder_aligned"):
    """An allocation-cutoff run; ``_close_cutoff`` records its closed cutoff over the current inputs."""
    (tmp_path / "archive").mkdir()
    (tmp_path / "target_constraint.json").write_text(json.dumps(
        {"target_id": "T", "target_class": "protein", "chain_ids": ["A"], "hotspots": []}))
    if profile is not None:
        (tmp_path / "archive" / "tranche_controller_config.json").write_text(json.dumps({
            "observation_profile": profile, "completion_policy": cutoff.POLICY,
            "resolved_evaluation_policy": ResolvedEvaluationPolicy(profile, legacy_baseline()).document()}))
    return Archive(tmp_path / "archive")


def _close_cutoff(tmp_path):
    """A closed cutoff receipt over the run's current inputs (as ``cutoff.close`` writes it)."""
    receipt = {"schema": cutoff.SCHEMA, "status": "closed", "inputs": cutoff.inputs(tmp_path / "archive")}
    receipt["sha256"] = digest(receipt)
    (tmp_path / "archive" / cutoff.FILE).write_text(json.dumps(receipt))


def _cluster(results, *, only_result_ids, **_):
    return SimpleNamespace(status="ok" if only_result_ids else "no_structures", n_structures=len(only_result_ids),
                           cluster_by_result_id={rid: rid for rid in only_result_ids})


def _structure_run(tmp_path, *, coordinate="1.000"):
    archive = _run(tmp_path)
    path = tmp_path / "structure.pdb"
    path.write_text(f"ATOM      1  CA  ALA B   1    {coordinate:>8s}   0.000   0.000  1.00  0.00           C\nEND\n")
    row = _record(artifacts={"pdb_path": str(path),
                             "pdb_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    row.bins["binder_chain"] = "B"
    archive.append(row)
    return path


def _pin(tmp_path, binary):
    (tmp_path / "runtime_executables.json").write_text(json.dumps({"executables": {"foldseek_binary": {
        "status": "bound", "path": str(binary), "sha256": hashlib.sha256(binary.read_bytes()).hexdigest()}}}))


def _executable(path, body):
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path
