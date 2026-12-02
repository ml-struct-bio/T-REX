"""Read-only binding of an AF2 report to an exact completed ledger obligation.

Raw arrays and evaluator settings must also pass their independent validators.
This check grants neither portfolio eligibility nor biological success.
"""
from pathlib import Path

from .af2_observation import file_sha256
from .identity import af2_evaluation_key, pose_identity


def verify_completed_binding(obligation, report, *, target_profile, evaluator_profile, expected_seed=0):
    """``expected_seed``: the obligation's canonical L seed (0 unless its profile uses the hash rule)."""
    if obligation.get("status") != "complete":
        raise ValueError("Observation obligation is not complete")
    frozen = obligation["frozen_input"]
    chain_map = frozen["chain_map"]
    identities = {}
    for label, path_key, hash_key, identity_key in (
        ("input", "path", "file_sha256", "identity"),
        ("reference", "reference_path", "reference_sha256", "reference_identity"),
    ):
        path = Path(frozen[path_key])
        if file_sha256(path) != frozen[hash_key]:
            raise ValueError(f"Frozen {label} artifact changed")
        actual = pose_identity(path, target_chains=tuple(chain_map["target_chains"]),
                               binder_chain=chain_map["binder_chain"])
        if actual != frozen[identity_key]:
            raise ValueError(f"Frozen {label} pose identity mismatch")
        identities[label] = actual
    execution, audit = report["execution_input"], report["metric_audit"]
    if (execution["input_sha256"] != frozen["file_sha256"]
            or file_sha256(Path(report["input_pdb"])) != frozen["file_sha256"]):
        raise ValueError("Report belongs to a different admitted input")
    if audit["metric_reference_sha256"] != frozen["reference_sha256"]:
        raise ValueError("Report belongs to a different admitted metric reference")
    if (identities["input"]["molecule_key"] != obligation["molecule_key"]
            or identities["input"]["pose_sha256"] != frozen["pose_sha256"]):
        raise ValueError("Admitted molecule/pose identity mismatch")
    if type(execution["seed"]) is not int or execution["seed"] != expected_seed:
        raise ValueError("Canonical L requires its frozen evaluation seed")
    key = af2_evaluation_key(molecule=obligation["molecule_key"], target_profile=target_profile,
                             input_pose_sha256=frozen["pose_sha256"], audit=audit,
                             reference_pose_sha256=identities["reference"]["pose_sha256"],
                             evaluator=evaluator_profile, seed=execution["seed"],
                             evaluation_policy_sha256=execution.get('evaluation_policy_sha256'))
    if key != obligation["evaluation_key"]:
        raise ValueError("Recomputed evaluation key differs from the completed obligation")
    return {"schema": "trex.completed-observation-binding.v1", "evaluation_key": key,
        "input_sha256": frozen["file_sha256"], "reference_sha256": frozen["reference_sha256"],
        "input_pose_sha256": identities["input"]["pose_sha256"],
        "reference_pose_sha256": identities["reference"]["pose_sha256"],
        "seed": execution["seed"], "admission_verified": False}
