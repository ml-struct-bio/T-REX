"""Qualification/tolerance boundaries: evaluator seeds vs redesign effect, frozen tau."""
import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex.identity import RecordRef, digest, molecule_key
from trex.proton import calibration as cal
from trex.proton.profiles import FROZEN_SHA256
from trex.proton.retention import STRUCTURAL_FLOOR

from trex.tests.fixtures.proton_calibration import (  # noqa: F401
    LOW_PH_OFF_SHA,
    PROFILE,
    ORIGIN,
    CONTROL_SEQUENCE,
    archive_control,
    resolved,
    obs,
    control_obs,
    panel,
    receipt,
    write_receipt,
    ledger_with,
    file_ledger,
    freeze,
    status,
)


def receipt_for_archive(root, *, registration_path, group, origin, evaluator_sha, target_sha):
    """A complete calibration receipt whose lambda0 control resolves in a real archive."""
    native, batch, key = archive_control(root, registration_path=registration_path, group=group, origin=origin)
    arm = cal.resolve_control_arm(root, design_key=key, ledger_state={"batches": {"pb": batch}},
                                  archive_results=[native], origin=origin)
    identity = {"observation_profile": "canonical_af2_binder_aligned", "evaluator_profile_sha256": evaluator_sha,
                "target_profile_sha256": target_sha}

    def ob(seed, molecule, input_sha, **metrics):
        return {"seed": seed, "identity": {"input_sha256": input_sha, "molecule_key": molecule, **identity},
                "metrics": {"pLDDT": 85., "ipTM": .82, "scRMSD": 2., "iPAE": .3, **metrics},
                "ref": {"path": f"/{molecule}/{seed}", "sha256": digest([molecule, seed])}}
    parent = [ob(s, arm["parent_molecule_key"], arm["parent_input_sha256"]) for s in (0, 1, 2)]
    control = [ob(s, arm["molecule_key"], arm["input_sha256"], pLDDT=83.) for s in (0, 1, 2)]
    value = cal.calibration_receipt(sigma_eval=[cal.sigma_eval_entry("p", parent)],
        delta_redesign=[cal.delta_redesign_entry("p", parent, control, control_arm=arm)],
        observation_profile="canonical_af2_binder_aligned", evaluator_profile_sha256=evaluator_sha, target_profile_sha256=target_sha,
        solver_profile_sha256=LOW_PH_OFF_SHA, panel_manifest={"lambda_positive_included": False}, cost={})
    return value, native, batch


def test_sigma_eval_requires_exact_seed_panel_and_identical_input():
    entry = cal.sigma_eval_entry("p", [obs(0, pLDDT=84.), obs(1, pLDDT=85.), obs(2, pLDDT=87.)])
    assert entry["axes"]["pLDDT"]["values"] == [84., 85., 87.]
    assert entry["axes"]["pLDDT"]["sample_sd_ddof1"] == pytest.approx(statistics.stdev([84., 85., 87.]))
    assert entry["axes"]["pLDDT"]["mean"] == pytest.approx(256 / 3)
    with pytest.raises(ValueError, match="seeds"):
        cal.sigma_eval_entry("p", [obs(0), obs(1), obs(3)])
    with pytest.raises(ValueError, match="seeds"):
        cal.sigma_eval_entry("p", [obs(0), obs(1)])
    with pytest.raises(ValueError, match="differ beyond"):
        cal.sigma_eval_entry("p", [obs(0), obs(1), obs(2, pose="other_pose")])
    with pytest.raises(ValueError, match="finite"):
        cal.sigma_eval_entry("p", [obs(0, ipTM=None), obs(1), obs(2)])


def test_layers_are_separate_zero_sigma_is_uninformative_and_no_tau_is_derived(tmp_path):
    r = receipt(tmp_path)
    assert r["seed_variability_informative"] is False  # dropout-off: identical seeds
    assert r["tau"] is None and r["layers_summed"] is False
    d = r["Delta_redesign"][0]["axes"]["pLDDT"]
    assert d["parent_relative_seed0_delta"] == pytest.approx(-2.)
    assert d["per_seed_delta"] == {"0": -2., "1": -3., "2": -4.}
    assert r["parent_relative_reference"] == "canonical_L_evaluator_seed_0"
    assert cal.verify_receipt(r) == r
    tampered = {**r, "tau": {"pLDDT": 2., "ipTM": .05, "scRMSD": .5}}
    with pytest.raises(ValueError):
        cal.verify_receipt(tampered)
    with pytest.raises(ValueError, match="exclude lambda>0"):
        receipt(tmp_path, panel_manifest={"lambda_positive_included": True})
    assert r["Delta_redesign"][0]["control_arm_resolution"]["resolution"] == "archive_rows_v1"


def test_delta_redesign_requires_matched_lambda0_and_same_seed_set(tmp_path):
    parent = [obs(s) for s in (0, 1, 2)]
    control = [control_obs(s) for s in (0, 1, 2)]
    arm = resolved(tmp_path)
    with pytest.raises(ValueError, match="lambda0"):
        cal.delta_redesign_entry("x", parent, control, control_arm={**arm, "lambda": .3})
    with pytest.raises(ValueError, match="seed set"):
        cal.delta_redesign_entry("x", parent, control[:2], control_arm=arm)
    with pytest.raises(ValueError, match="parent molecule"):
        cal.delta_redesign_entry("x", parent, [obs(s, pose="l0") for s in (0, 1, 2)],
                                 control_arm={**arm, "molecule_key": digest("parent"), "input_sha256": digest("l0")})
    other = [dict(o, identity={**o["identity"], "evaluator_profile_sha256": digest("other")}) for o in control]
    with pytest.raises(ValueError, match="share the evaluator"):
        cal.delta_redesign_entry("x", parent, other, control_arm=arm)


def test_lambda0_control_is_resolved_from_archive_rows_never_self_declared(tmp_path):
    """Lambda, design key, molecule, input and parent come from archive rows."""
    parent = [obs(s) for s in (0, 1, 2)]
    control = [control_obs(s) for s in (0, 1, 2)]
    declared = {"lambda": 0, "comparison_group_id": digest("g"), "design_key": digest("k"), "solver_seed": 0}
    with pytest.raises(ValueError, match="resolved from archive rows"):
        cal.delta_redesign_entry("x", parent, control, control_arm=declared)
    arm = resolved(tmp_path / "ok")
    assert (arm["lambda"], arm["molecule_key"], arm["parent_molecule_key"]) == (
        0, molecule_key(CONTROL_SEQUENCE), digest("parent"))
    assert arm["input_sha256"] == digest("l0") and arm["parent_input_sha256"] == digest("pose")
    # Observations of another molecule/input than the archived control are refused.
    wrong = [obs(s, molecule="other", pose="l0") for s in (0, 1, 2)]
    with pytest.raises(ValueError, match="archive-resolved"):
        cal.delta_redesign_entry("x", parent, wrong, control_arm=arm)
    with pytest.raises(ValueError, match="archive-resolved"):
        cal.delta_redesign_entry("x", [obs(s, pose="other_pose") for s in (0, 1, 2)], control, control_arm=arm)
    # The archived row says lambda 0.3: never a lambda0 control, whatever the panel says.
    with pytest.raises(ValueError, match="not lambda0"):
        resolved(tmp_path / "l03", lam="0.3")
    # Receipt disagreeing with the row (another molecule) and a plan naming another parent.
    with pytest.raises(ValueError, match="disagrees"):
        resolved(tmp_path / "rc", receipt_changes={"molecule_key": digest("x")})
    with pytest.raises(ValueError, match="another parent"):
        resolved(tmp_path / "pp", plan_parent=digest("someone_else"))
    # A receipt without resolved controls is refused (no self-declared panels).
    with pytest.raises(ValueError, match="archive-resolved"):
        cal.calibration_receipt(sigma_eval=[cal.sigma_eval_entry("p", [obs(s) for s in (0, 1, 2)])],
            delta_redesign=[{"control_design_key": digest("k"), "axes": {}}], observation_profile="canonical_af2_binder_aligned",
            evaluator_profile_sha256=digest("eval"), target_profile_sha256=digest("target"),
            solver_profile_sha256=LOW_PH_OFF_SHA, panel_manifest={"lambda_positive_included": False}, cost={})


def test_prospective_freeze_enables_expansion_only_when_bound(tmp_path):
    assert not status(tmp_path)["expansion_enabled"] and status(tmp_path)["status"] == "tau_unfrozen"
    manifest = freeze(tmp_path)
    assert manifest["temporal_status"] == "prospective"
    assert (manifest["evaluator_profile_sha256"], manifest["target_profile_sha256"]) == (digest("eval"), digest("target"))
    frozen = status(tmp_path)
    assert frozen["expansion_enabled"] and frozen["tau"]["pLDDT"] == 3.
    assert frozen["seed_variability_informative"] is False
    with pytest.raises(ValueError, match="already frozen"):
        freeze(tmp_path)  # no post hoc retuning within a cohort
    other = status(tmp_path, observation_profile="canonical_af2_target_aligned")
    assert not other["expansion_enabled"] and other["status"] == "invalid_freeze_manifest"
    (tmp_path / "calibration.json").write_text(json.dumps({**receipt(tmp_path), "cost": {"gpu_h": 9}}))
    tampered = status(tmp_path)
    assert not tampered["expansion_enabled"] and "changed after freeze" in tampered["reasons"][0]


def test_tau_is_bound_to_archive_evaluator_target_floor_and_control_rows(tmp_path):
    """Evaluator/target digests bound at freeze and checked at status;
    one absolute floor; controls re-resolved against archive rows at freeze."""
    with pytest.raises(ValueError, match="another evaluator/target"):
        freeze(tmp_path / "a", evaluator_profile_sha256=digest("other_eval"))
    with pytest.raises(ValueError, match="absolute floor|Absolute floor"):
        freeze(tmp_path / "b", absolute_floor={**STRUCTURAL_FLOOR, "pLDDT_min": 70})
    root = tmp_path / "c"
    receipt_path = write_receipt(root)
    state, results = ledger_with(root, False)
    state["batches"]["pb"]["final_rows"][0]["frozen_input"]["file_sha256"] = digest("another_input")
    with pytest.raises(ValueError, match="resolution changed"):
        cal.freeze_tau(root, receipt_path=receipt_path, tau={"pLDDT": 3., "ipTM": .05, "scRMSD": .5},
                       rationale="lambda0 panel change plus absolute floors; explicit allowed deterioration",
                       reviewer="fixture", ledger=file_ledger(root, state), archive_results=results,
                       absolute_floor=dict(STRUCTURAL_FLOOR), origin=ORIGIN,
                       evaluator_profile_sha256=digest("eval"), target_profile_sha256=digest("target"))
    freeze(tmp_path / "d")
    assert status(tmp_path / "d")["expansion_enabled"]
    for key in ("evaluator_profile_sha256", "target_profile_sha256"):
        wrong = status(tmp_path / "d", **{key: digest("another")})
        assert not wrong["expansion_enabled"] and "evaluator/target" in wrong["reasons"][0]
    # A manifest frozen before the binding existed is not trusted for expansion.
    manifest_path = cal.tau_root(tmp_path / "d") / "freeze_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    legacy = {k: v for k, v in manifest.items() if k not in {"evaluator_profile_sha256", "target_profile_sha256",
                                                             "manifest_id"}}
    legacy["manifest_id"] = digest(legacy)
    manifest_path.write_text(json.dumps(legacy))
    unbound = status(tmp_path / "d")
    assert not unbound["expansion_enabled"] and "does not bind" in unbound["reasons"][0]


def test_freeze_after_lambda_positive_L_is_retrospective_and_disabled_by_default(tmp_path):
    from trex.proton.blinding import TauFreezeRefused
    # An operator freeze is refused once lambda>0 L was visible (here: no blinding).
    with pytest.raises(TauFreezeRefused, match="prospective tau is no longer possible"):
        freeze(tmp_path, seen=True)
    assert not (cal.tau_root(tmp_path) / "freeze_manifest.json").exists()
    manifest = freeze(tmp_path, seen=True, allow_retrospective=True)  # explicit library opt-in only
    assert manifest["temporal_status"] == "retrospective"
    assert manifest["exposures_at_freeze"][0]["reason"] == "lambda_positive_L_complete_without_blinding"
    retro = status(tmp_path)
    assert retro["temporal_derivation"]["temporal_status"] == "retrospective"
    assert not retro["expansion_enabled"]
    assert retro["status"] == "retrospective_tau_requires_future_cohort_validation"
    allowed = status(tmp_path, allow_retrospective=True)
    assert allowed["expansion_enabled"] and allowed["temporal_status"] == "retrospective"


def test_calibration_observation_schema_requires_every_field():
    """Low: a superset of the required keys is fine; any missing key is refused."""
    with pytest.raises(ValueError, match="needs seed"):
        cal._check_observation({"seed": 0, "identity": {}, "metrics": {}})
    cal._check_observation({**obs(0), "extra": 1})


@pytest.mark.parametrize("change", [{"tau": {"pLDDT": 1.}}, {"tau": {"pLDDT": -1., "ipTM": 0., "scRMSD": 0.}},
                                    {"rationale": "short"}, {"reviewer": ""}])
def test_tau_must_be_explicit_axis_specific_and_reviewed(tmp_path, change):
    with pytest.raises(ValueError):
        freeze(tmp_path, **change)


from trex.tests.fixtures.target_frame_canonical_observation import saved_observation  # noqa: E402,F401


def test_verified_af2_receipts_feed_sigma_eval_and_reject_protocol_or_byte_drift(tmp_path, saved_observation):
    from trex.af2_observation import file_sha256
    provenance = {"weights": {"model_1": {"sha256": digest("w")}}, "runner_files": {"r": digest("r")},
                  "source_files": {"s": digest("s")}}
    evaluator = {"revision_sha256": digest({"source_files": provenance["source_files"],
                                            "runner_files": provenance["runner_files"]}),
                 "weights_sha256": digest({"model_1": digest("w")}),
                 "settings_sha256": digest(saved_observation["scoring_protocol"])}
    paths = []
    for seed in (0, 1, 2):
        report = json.loads(json.dumps(saved_observation))
        report["execution_input"]["seed"] = seed
        report["evaluator_provenance"] = provenance
        path = tmp_path / f"seed{seed}.json"
        path.write_text(json.dumps(report))
        paths.append(path)
    load = lambda p, **kw: cal.load_af2_observation(p, file_sha256(p), molecule_key=digest("m"),  # noqa: E731
        evaluator_profile=kw.get("evaluator", evaluator), target_profile_sha256=digest("target"),
        observation_profile="canonical_af2_target_aligned")
    entry = cal.sigma_eval_entry("fixture", [load(p) for p in paths])
    assert entry["seeds"] == [0, 1, 2] and entry["axes"]["ipTM"]["values"] == [.81, .81, .81]
    assert entry["axes"]["pLDDT"]["sample_sd_ddof1"] == 0
    with pytest.raises(ValueError, match="another evaluator"):
        load(paths[0], evaluator={**evaluator, "weights_sha256": digest("other")})
    with pytest.raises(ValueError, match="changed"):
        cal.load_af2_observation(paths[0], digest("stale"), molecule_key=digest("m"), evaluator_profile=evaluator,
                                 target_profile_sha256=digest("target"), observation_profile="canonical_af2_target_aligned")


@pytest.mark.parametrize("profile", ["canonical_af2_binder_aligned", "canonical_af2_target_aligned"])
def test_calibration_repeat_identity_matches_the_campaign_evaluator_on_every_profile(tmp_path, monkeypatch, profile):
    """Binder-aligned profiles bind their strict-metric contract into the frozen evaluator
    identity (``tranche_controller.evaluator_profile``); the calibration loader must use the same
    function, or no tau calibration receipt can ever be built under canonical_af2_binder_aligned."""
    import trex.af2_observation as af2_observation
    from trex.af2_observation import file_sha256
    from trex.af2_protocol import refilter_protocol
    from trex.execution.tranche_controller import evaluator_profile
    monkeypatch.setattr(af2_observation, "verify_observation",
                        lambda report, directory, **kw: {"plddt": .9, "i_pae": .2, "binder_scrmsd_ca": 1.})
    h = digest("x")
    report = {"evaluator_provenance": {"source_files": {"s": h}, "runner_files": {"r": h},
                                       "weights": {"model_1_multimer_v3": {"sha256": h}}},
              "scoring_protocol": refilter_protocol("af2_refold", model_names=["model_1_multimer_v3"],
                                                    num_recycles=3, use_initial_guess=True),
              "observation_profile": profile,
              "execution_input": {"input_sha256": h, "binder_chain": "D", "target_chain": "A,B,C", "seed": 1},
              "metric_audit": {"metric_reference_sha256": h}, "metrics": {"iptm": .8}}
    path = tmp_path / "seed1.json"
    path.write_text(json.dumps(report))
    frozen = evaluator_profile(report)  # what the campaign's adapter.evaluator holds
    loaded = cal.load_af2_observation(path, file_sha256(path), molecule_key=h, evaluator_profile=frozen,
                                      target_profile_sha256=h, observation_profile=profile)
    assert loaded["seed"] == 1 and loaded["identity"]["evaluator_profile_sha256"] == digest(frozen)
    with pytest.raises(ValueError, match="another evaluator"):
        cal.load_af2_observation(path, file_sha256(path), molecule_key=h,
                                 evaluator_profile={**frozen, "settings_sha256": digest("other")},
                                 target_profile_sha256=h, observation_profile=profile)
