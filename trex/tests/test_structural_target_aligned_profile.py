"""The explicit structural evaluator ``canonical_af2_structural_target_aligned``.

Strict binder scRMSD is the binder CA RMSD after superposing the target CA atoms.
The structural campaign default and the existing profiles keep their behaviour.
"""
import numpy as np
import pytest

from trex.campaign_profiles import (CANONICAL_OBSERVATION_PROFILES, STRUCTURAL_BINDER_PROFILE,
                                    STRUCTURAL_GOAL_PROFILE, STRUCTURAL_PROFILES, STRUCTURAL_TARGET_PROFILE,
                                    implemented_rmsd_definition, observation_for_goal, rmsd_definition)
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa: F401

NEW = STRUCTURAL_TARGET_PROFILE


def test_profile_is_registered_but_not_the_default(monkeypatch):
    assert NEW == "canonical_af2_structural_target_aligned"
    assert NEW in CANONICAL_OBSERVATION_PROFILES and STRUCTURAL_PROFILES == {STRUCTURAL_BINDER_PROFILE, NEW}
    monkeypatch.delenv("TREX_CANONICAL_OBSERVATION_PROFILE", raising=False)
    assert observation_for_goal(STRUCTURAL_GOAL_PROFILE) == STRUCTURAL_BINDER_PROFILE
    assert observation_for_goal(STRUCTURAL_GOAL_PROFILE, NEW) == NEW
    assert observation_for_goal(STRUCTURAL_GOAL_PROFILE, STRUCTURAL_BINDER_PROFILE) == STRUCTURAL_BINDER_PROFILE
    with pytest.raises(ValueError):
        observation_for_goal("target_frame_campaign", NEW)
    with pytest.raises(ValueError):
        observation_for_goal(STRUCTURAL_GOAL_PROFILE, "canonical_af2_target_aligned")
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", NEW)
    assert observation_for_goal(STRUCTURAL_GOAL_PROFILE) == NEW


def test_new_profile_metric_definition_is_target_aligned():
    assert implemented_rmsd_definition(NEW) == rmsd_definition(NEW) == "target_aligned_binder_CA_RMSD_A"
    assert rmsd_definition(STRUCTURAL_BINDER_PROFILE) == "binder_cofold_self_aligned_CA_RMSD_A"
    assert rmsd_definition("canonical_af2_target_aligned") == "target_aligned_binder_CA_RMSD_A"


def test_recompute_superposes_the_target_for_the_new_profile():
    from trex.tests.fixtures.af2_observation_target_frame_rmsd import _arrays
    from trex.af2_observation import recompute
    rng = np.random.default_rng(3)
    reference = rng.normal(size=(17, 3))
    prediction = reference.copy()
    prediction[8:] += [0., 4., 0.]  # binder moved rigidly relative to the target
    arrays = _arrays(reference, prediction, 8)
    new = recompute(arrays, NEW)
    assert new["binder_scrmsd_ca"] == pytest.approx(4.)
    assert new == recompute(arrays, "canonical_af2_target_aligned")
    assert recompute(arrays, STRUCTURAL_BINDER_PROFILE)["binder_scrmsd_ca"] == pytest.approx(0., abs=1e-8)
    # A rigid motion of the whole complex keeps the target-superposed value.
    theta = .7
    rotation = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    moved = _arrays(reference, prediction @ rotation.T + [5., -2., 1.], 8)
    assert recompute(moved, NEW)["binder_scrmsd_ca"] == pytest.approx(4.)


def test_policy_document_binds_the_new_profile_and_definition():
    from trex.evaluation_policy import baseline, from_document, resolve
    policy = resolve(NEW)
    document = policy.document()
    assert document["observation_profile"] == NEW
    assert document["rmsd_definition"] == "target_aligned_binder_CA_RMSD_A"
    assert from_document(document) == policy
    assert dict(baseline().rmsd_definitions)[NEW] == "target_aligned_binder_CA_RMSD_A"
    # Existing profiles keep their documents byte for byte.
    assert resolve(STRUCTURAL_BINDER_PROFILE).document()["sha256"] == \
        "d640e8bb6c1d33dd9d1ff05070d66ef40dd844f40116745fb524ab68da494d2b"


def test_evaluator_identity_binds_the_structural_metric_contract():
    from trex.observations.evaluation import evaluator_profile
    report = {"evaluator_provenance": {"source_files": {"a": "1"}, "runner_files": {"b": "2"},
                                       "weights": {"w": {"sha256": "3"}}},
              "scoring_protocol": {"id": "af2_refold"}}
    identities = {p: evaluator_profile({**report, "observation_profile": p})
                  for p in (NEW, STRUCTURAL_BINDER_PROFILE, "canonical_af2_target_aligned")}
    assert len({i["settings_sha256"] for i in identities.values()}) == 3
    assert len({i["revision_sha256"] for i in identities.values()}) == 1


def test_observations_scoped_to_the_structural_evaluator_run_under_the_new_profile():
    from trex.campaign_profiles import observation_axes_profile, observation_scope_matches
    assert observation_scope_matches(STRUCTURAL_BINDER_PROFILE, NEW)
    assert observation_scope_matches(STRUCTURAL_BINDER_PROFILE, STRUCTURAL_BINDER_PROFILE)
    assert not observation_scope_matches(STRUCTURAL_BINDER_PROFILE, "canonical_af2_target_aligned")
    assert not observation_scope_matches("canonical_af2_target_aligned", NEW)
    assert observation_axes_profile(STRUCTURAL_BINDER_PROFILE, NEW) == NEW
    assert observation_axes_profile(STRUCTURAL_BINDER_PROFILE, STRUCTURAL_BINDER_PROFILE) == STRUCTURAL_BINDER_PROFILE


def test_structural_success_hierarchy_and_prompt_name_the_bound_profile(target_campaign, monkeypatch):
    from trex import campaign_contract
    from trex.evaluation_policy import resolve
    target_campaign(goals=[])
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", NEW)
    policy = resolve(NEW)
    spec = campaign_contract.specification(policy=policy)
    assert spec["success_hierarchy"]["observation_profile"] == NEW
    assert spec["success_hierarchy"]["rmsd_definition"] == "target_aligned_binder_CA_RMSD_A"
    context = {"evaluation_state": {"evaluation_tranche_size": 8}, "resolved_evaluation_policy": policy.document()}
    text = campaign_contract.system_prompt("planner", campaign_context=context)
    assert f"Canonical evaluation: {NEW}." in text
    assert "after superposing the target CA atoms" in text and "binder-aligned" not in text
    from trex.decision_context import progress_legend
    assert progress_legend(STRUCTURAL_GOAL_PROFILE, observation_profile=NEW)["axes"]["binder_scRMSD"][
        "definition"] == "target_aligned_binder_CA_RMSD_A"
    assert progress_legend(STRUCTURAL_GOAL_PROFILE)["axes"]["binder_scRMSD"][
        "definition"] == "binder_cofold_self_aligned_CA_RMSD_A"
