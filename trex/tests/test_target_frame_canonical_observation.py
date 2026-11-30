import json
from pathlib import Path

import numpy as np
import pytest

from trex.af2_observation import file_sha256, recompute, save_observation, verify_observation, tree_fingerprint
from trex.success_criteria import AF2_PAE_NORM_MAX, canonical_metrics_valid, is_near_miss, is_strict_success


@pytest.mark.parametrize("axis,value", [
    ("pLDDT", float("inf")), ("pLDDT", 101), ("pLDDT", True),
    ("iPAE", -.1), ("iPAE", float("nan")), ("iPAE", 1.1),
    ("binder_scRMSD", -1), ("binder_scRMSD", float("-inf")),
])
def test_invalid_metrics_cannot_be_strict_or_near_miss(axis, value):
    metrics = dict(pLDDT=95., iPAE=.1, binder_scRMSD=.5)
    metrics[axis] = value
    assert not canonical_metrics_valid(metrics)
    assert not is_strict_success(metrics)
    assert not is_near_miss(metrics)


def test_normalized_pae_is_not_a_probability_and_rmsd_boundary_is_open():
    assert canonical_metrics_valid(dict(pLDDT=95., iPAE=AF2_PAE_NORM_MAX, binder_scRMSD=.5))
    assert not is_strict_success(dict(pLDDT=95., iPAE=.1, binder_scRMSD=1.5))
    assert is_strict_success(dict(pLDDT=90., iPAE=7/31, binder_scRMSD=1.4999))


from trex.tests.fixtures.target_frame_canonical_observation import (  # noqa: F401
    arrays,
    saved_observation,
    parse_saved,
)


def test_raw_recalculation_uses_binder_confidence_both_directions_and_target_frame():
    actual = recompute(arrays())
    assert actual == pytest.approx(dict(plddt=.9, i_pae=4/31, binder_scrmsd_ca=2))
    wrong = arrays()
    wrong["reference_CA"] = wrong["prediction_CA"].copy()
    assert recompute(wrong)["binder_scrmsd_ca"] < 1e-12
    # Demonstrates why the immutable reference must be a separately hashed input.
    assert tree_fingerprint(arrays()["reference_CA"]) != tree_fingerprint(wrong["reference_CA"])


@pytest.mark.parametrize("change", ["negative_pae", "nan", "mask", "shape", "degenerate"])
def test_incomplete_or_invalid_arrays_fail_closed(change):
    a = arrays()
    if change == "negative_pae": a["pae_A"][0, 3] = -1
    if change == "nan": a["plddt_0_1"][4] = np.nan
    if change == "mask": a["seq_mask"][4] = 0
    if change == "shape": a["pae_A"] = np.zeros((4, 4))
    if change == "degenerate": a["reference_CA"][:3] = 0
    with pytest.raises(ValueError): recompute(a)


def test_new_launch_freezes_seed_and_separate_reference(tmp_path, monkeypatch):
    from trex.backends.af2 import prepare_af2_refilter_launch
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", "canonical_af2_target_aligned")
    monkeypatch.setenv("TREX_AF2_PROTOCOL", "af2_refold")
    source, ref = tmp_path / "input.pdb", tmp_path / "ref.pdb"
    source.write_text("input")
    ref.write_text("frozen reference")
    launch = prepare_af2_refilter_launch(output_dir=tmp_path / "out", parent_pdb=source,
        metric_reference_pdb=ref, target_chain="A", binder_chain="B", gpu_id="0",
        python=Path("/usr/bin/python3"), community_root=tmp_path, af2_data_dir=tmp_path,
        trex_repo_root=tmp_path, candidate_id="different-every-time", campaign_seed=19, config_delta={})
    assert launch.argv[launch.argv.index("--seed")+1] == "0"
    assert launch.argv[launch.argv.index("--metric-reference-pdb")+1] == str(ref)
    expected = json.loads((tmp_path / "out/af2_expected_input.json").read_text())
    assert expected["input_sha256"] != expected["metric_reference_sha256"]


def test_complete_raw_observation_and_metric_tampering(tmp_path, saved_observation):
    rec = parse_saved(tmp_path, saved_observation)
    assert rec.bins["evaluation_status"] == "complete"
    assert rec.bins["canonical_evaluation_class"] == "valid_nonstrict"
    assert rec.metrics["iptm"] == .81
    assert {"scoring_input_sha256", "scoring_seed"}.isdisjoint(rec.bins)
    report_path = Path(rec.artifacts["af2_report_path"])
    assert file_sha256(report_path) == rec.artifacts["af2_report_sha256"]
    assert json.loads(report_path.read_text())["execution_input"] == saved_observation["execution_input"]
    saved_observation["metrics"]["binder_scrmsd_ca"] = .1
    rec = parse_saved(tmp_path, saved_observation)
    assert rec.bins["evaluation_status"] == "incomplete"
    assert not is_strict_success(rec.metrics)
    assert "Stored canonical metric mismatch" in rec.bins["failure_reason"]


def test_native_frame_audit_does_not_compare_a_second_fit(tmp_path, saved_observation):
    with np.load(saved_observation["metric_audit"]["confidence_file"]) as data:
        a = {name: data[name] for name in data.files}
    # Residual error in native alignment is distinct from a new target fit.
    # At poor binder displacements this can exceed 0.003 A without wrong data.
    pred = a["reference_CA"].copy()
    pred[:3, 0] += .01
    pred[3:, 0] += 10.
    a["prediction_CA"] = pred
    expected = recompute(a)
    native = {**expected, "binder_scrmsd_ca": 10.}
    assert abs(expected["binder_scrmsd_ca"] - native["binder_scrmsd_ca"]) > .003
    ref37 = np.zeros((5, 37, 3)); ref37[:, 1] = a["reference_CA"]
    pred37 = np.zeros((5, 37, 3)); pred37[:, 1] = pred
    mask = np.zeros((5, 37)); mask[:, 1] = 1
    kwargs = dict(aux=dict(plddt=a["plddt_0_1"], pae=a["pae_A"], atom_positions=pred37),
        inputs=dict(seq_mask=a["seq_mask"], batch=dict(all_atom_positions=ref37, all_atom_mask=mask)),
        target_length=3, input_pdb=Path(saved_observation["input_pdb"]),
        reference_pdb=Path(saved_observation["input_pdb"]), target_chains="A", binder_chain="B",
        out_dir=tmp_path, native_metrics=native, prediction_frame="native_target_aligned")
    audit = save_observation(**kwargs)
    assert audit["metrics"] == pytest.approx(expected)
    assert audit["native_metrics_recomputed"]["binder_scrmsd_ca"] == pytest.approx(10.)
    assert audit["tolerances"]["binder_scrmsd_ca"] == .003
    with pytest.raises(ValueError, match="verified target-aligned"):
        save_observation(**{**kwargs, "prediction_frame": "unknown"})
    with pytest.raises(ValueError, match="Native/raw metric disagreement"):
        save_observation(**{**kwargs, "native_metrics": {**native, "binder_scrmsd_ca": 9.}})
    assert (tmp_path / "af2_confidence.npz").exists()
    assert json.loads((tmp_path / "af2_observation_rejected.json").read_text())["status"] == "unqualified"


def test_native_metric_tamper_cannot_pass_reloaded_observation(tmp_path, saved_observation):
    saved_observation["native_metrics"]["binder_scrmsd_ca"] += 1
    with pytest.raises(ValueError, match="Native aligned RMSD mismatch"):
        verify_observation(saved_observation, tmp_path)


def test_reference_tamper_cannot_reassign_canonical_evidence(tmp_path, saved_observation):
    path = Path(saved_observation["input_pdb"])
    path.write_text(path.read_text().replace("   4.000", "   7.000"))
    rec = parse_saved(tmp_path, saved_observation)
    assert rec.bins["evaluation_status"] == "incomplete"
    assert rec.bins["canonical_evaluation_class"] == "unavailable"


def test_extra_seed_is_complete_advisory_never_primary_su(tmp_path, saved_observation):
    saved_observation["execution_input"]["seed"] = 1
    (tmp_path / "af2_expected_input.json").write_text(json.dumps(saved_observation["execution_input"]))
    rec = parse_saved(tmp_path, saved_observation)
    assert rec.bins["evaluation_status"] == "complete"
    assert rec.bins["af2_strict_basis"] == "advisory_refold"
    assert "binder_scRMSD" not in rec.metrics
    assert rec.bins["canonical_evaluation_class"] == "unavailable"


@pytest.mark.parametrize("reported,problem", [(.5, "Native ipTM mismatch"), (1.5, "Invalid native ipTM")])
def test_iptm_problem_never_voids_an_otherwise_valid_L(tmp_path, saved_observation, reported, problem):
    """ipTM is not a strict axis. A bad ipTM only makes ph_admission_status
    incomplete (and is recorded); the L stays complete on its validated strict axes."""
    saved_observation["metrics"]["iptm"] = reported
    with pytest.raises(ValueError, match=problem):        # ipTM consumers still fail closed
        verify_observation(saved_observation, tmp_path)
    problems = []
    axes = verify_observation(saved_observation, tmp_path, iptm_problems=problems)
    assert problems == [problem] and set(axes) == {"plddt", "i_pae", "binder_scrmsd_ca"}
    rec = parse_saved(tmp_path, saved_observation)
    assert rec.bins["evaluation_status"] == "complete" and rec.bins["canonical_evaluation_class"] == "valid_nonstrict"
    assert rec.bins["ph_admission_status"] == "incomplete"
    assert rec.bins["iptm_status"] == f"unavailable: {problem}"
    assert "iptm" not in rec.metrics and "failure_reason" not in rec.bins
    assert {"pLDDT", "iPAE", "binder_scRMSD"} <= set(rec.metrics)
    # Strict axes are still validated: a strict-axis tamper voids the L.
    saved_observation["metrics"]["binder_scrmsd_ca"] = .1
    rec = parse_saved(tmp_path, saved_observation)
    assert rec.bins["evaluation_status"] == "incomplete" and rec.bins["canonical_evaluation_class"] == "unavailable"


def test_valid_iptm_is_observed_without_a_problem_record(tmp_path, saved_observation):
    rec = parse_saved(tmp_path, saved_observation)
    assert rec.bins["ph_admission_status"] == "observed" and "iptm_status" not in rec.bins
