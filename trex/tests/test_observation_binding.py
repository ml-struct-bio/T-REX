import copy

import pytest

from trex.af2_observation import file_sha256
from trex.identity import digest, evaluation_key, pose_identity
from trex.observation_binding import verify_completed_binding
from trex.tests.fixtures.tranche_controller import write_pdb


@pytest.fixture
def fixture(tmp_path):
    path, reference = tmp_path / "child.pdb", tmp_path / "parent.pdb"
    write_pdb(path)
    write_pdb(reference, shift=1)
    identity = pose_identity(path, target_chains=("A",), binder_chain="B")
    parent = pose_identity(reference, target_chains=("A",), binder_chain="B")
    target = {k: digest(k) for k in ("sequence_sha256", "structure_sha256", "mapping_sha256")}
    target["scope"] = "fixture"
    evaluator = {k: digest(k) for k in ("revision_sha256", "weights_sha256", "settings_sha256")}
    report = {"input_pdb": str(path), "execution_input": {"seed": 0, "input_sha256": file_sha256(path)},
        "metric_audit": {"metric_reference_sha256": file_sha256(reference),
            "prepared_features_sha256": digest("features"), "prepared_msa_sha256": digest("msa"),
            "prepared_template_sha256": digest("template"), "reference_atom_map_sha256": digest("CA map")}}
    key = evaluation_key(molecule=identity["molecule_key"], target=target, evaluator=evaluator, seed=0,
        prepared_input={"pose_sha256": identity["pose_sha256"], "features_sha256": digest("features"),
            "msa_sha256": digest("msa"), "template_sha256": digest("template")},
        metric_reference={"pose_sha256": parent["pose_sha256"], "atom_map_sha256": digest("CA map")})
    obligation = {"status": "complete", "molecule_key": identity["molecule_key"], "evaluation_key": key,
        "frozen_input": {"path": str(path), "reference_path": str(reference),
            "file_sha256": file_sha256(path), "reference_sha256": file_sha256(reference),
            "identity": identity, "reference_identity": parent, "pose_sha256": identity["pose_sha256"],
            "chain_map": {"target_chains": ["A"], "binder_chain": "B"}}}
    return obligation, report, {"target_profile": target, "evaluator_profile": evaluator}


def test_distinct_child_input_and_parent_reference_are_preserved(fixture):
    obs, report, profiles = fixture
    before = copy.deepcopy((obs, report))
    receipt = verify_completed_binding(obs, report, **profiles)
    assert receipt["evaluation_key"] == obs["evaluation_key"]
    assert receipt["input_pose_sha256"] != receipt["reference_pose_sha256"]
    assert receipt["admission_verified"] is False
    assert (obs, report) == before


@pytest.mark.parametrize("damage", ["input", "reference", "features", "msa", "template", "reference_map", "key", "seed"])
def test_report_binding_rejects_wrong_pose_reference_or_preparation(fixture, damage):
    obs, report, profiles = fixture
    if damage == "input":
        report["execution_input"]["input_sha256"] = obs["frozen_input"]["reference_sha256"]
        report["input_pdb"] = obs["frozen_input"]["reference_path"]
    elif damage == "reference":
        report["metric_audit"]["metric_reference_sha256"] = obs["frozen_input"]["file_sha256"]
    elif damage in {"features", "msa", "template"}:
        report["metric_audit"]["prepared_" + damage + "_sha256"] = digest("other")
    elif damage == "reference_map":
        report["metric_audit"]["reference_atom_map_sha256"] = digest("other")
    elif damage == "key":
        obs["evaluation_key"] = digest("other")
    else:
        report["execution_input"]["seed"] = True
    with pytest.raises(ValueError):
        verify_completed_binding(obs, report, **profiles)


def test_changed_file_cannot_pass_by_updating_only_its_file_hash(fixture):
    from pathlib import Path
    obs, report, profiles = fixture
    frozen = obs["frozen_input"]
    path = Path(frozen["path"])
    write_pdb(path, shift=2)
    frozen["file_sha256"] = report["execution_input"]["input_sha256"] = file_sha256(path)
    with pytest.raises(ValueError, match="pose identity"):
        verify_completed_binding(obs, report, **profiles)
