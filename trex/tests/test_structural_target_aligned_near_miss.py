"""Near miss under ``canonical_af2_structural_target_aligned``.

At most one axis may lie beyond its near-pass margin, and that deficit is at most 10
margins; the other profiles keep their packaged multiplier of 1.
"""
from copy import deepcopy

import pytest

from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE, STRUCTURAL_TARGET_PROFILE as NEW
from trex.evaluation_policy import (StructuralBaseline, baseline, from_document, record_binding, record_policy,
                                    records_policy, resolve)
from trex.success_criteria import is_near_miss

POLICY = resolve(NEW).values


def test_only_the_new_profile_resolves_the_ten_margin_multiplier():
    assert POLICY.near_miss_max_hard_fail_margin_multiplier == 10.
    assert baseline().near_miss_max_hard_fail_margin_multiplier == 1.
    for profile in (STRUCTURAL_BINDER_PROFILE, "canonical_af2_target_aligned"):
        assert resolve(profile).values == baseline()
        assert resolve(profile).document()["near_miss_max_hard_fail_margin_multiplier"] == 1.
    assert resolve(NEW).document()["near_miss_max_hard_fail_margin_multiplier"] == 10.
    # Custom strict thresholds keep the profile multiplier.
    assert resolve(NEW, {"pLDDT": 92.}).values.near_miss_max_hard_fail_margin_multiplier == 10.


def test_one_axis_failing_others_passing_is_a_near_miss():
    assert is_near_miss({"pLDDT": 92.0, "iPAE": 0.35, "binder_scRMSD": 1.0}, policy=POLICY)
    assert not is_near_miss({"pLDDT": 92.0, "iPAE": 0.35, "binder_scRMSD": 1.0}, policy=baseline())


def test_catastrophic_single_axis_failure_is_not_a_near_miss():
    assert not is_near_miss({"pLDDT": 92.0, "iPAE": 0.18, "binder_scRMSD": 45.0}, policy=POLICY)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_axes_are_not_near_misses(bad):
    assert not is_near_miss({"pLDDT": 92.0, "iPAE": 0.18, "binder_scRMSD": bad}, policy=POLICY)


def test_two_failing_axes_are_not_a_near_miss():
    assert not is_near_miss({"pLDDT": 60.0, "iPAE": 0.40, "binder_scRMSD": 1.0}, policy=POLICY)


def test_strict_success_is_not_a_near_miss():
    assert not is_near_miss({"pLDDT": 92.0, "iPAE": 0.18, "binder_scRMSD": 1.0}, policy=POLICY)


def test_near_miss_requires_all_three_axes():
    assert not is_near_miss({"pLDDT": 89.0}, policy=POLICY)
    assert not is_near_miss({"pLDDT": 92.0, "iPAE": 0.35}, policy=POLICY)


def test_ten_margin_boundary_and_exact_strict_cutoff():
    # The deficit is compared in margins: 2.9 A / 0.3 A < 10 stays a near miss, 3.3 A does not.
    assert is_near_miss({"pLDDT": 92.0, "iPAE": 0.18, "binder_scRMSD": 4.4}, policy=POLICY)
    assert not is_near_miss({"pLDDT": 92.0, "iPAE": 0.18, "binder_scRMSD": 4.8}, policy=POLICY)
    assert is_near_miss({"pLDDT": 45.0, "iPAE": 0.18, "binder_scRMSD": 1.0}, policy=POLICY)  # 9 margins
    assert not is_near_miss({"pLDDT": 35.0, "iPAE": 0.18, "binder_scRMSD": 1.0}, policy=POLICY)  # 11 margins
    # Exact equality at the exclusive RMSD cutoff is nonstrict with zero deficit.
    assert is_near_miss({"pLDDT": 92.0, "iPAE": 0.18, "binder_scRMSD": 1.5}, policy=POLICY)


def test_recorded_rows_keep_their_bound_multiplier():
    policy = resolve(NEW)
    row = {"bins": record_binding(policy), "metrics": {"pLDDT": 50., "iPAE": 6 / 31, "binder_scRMSD": 1.2}}
    assert record_policy(row) == policy.values
    assert is_near_miss(row["metrics"], policy=record_policy(row))
    document = policy.document()
    assert from_document(deepcopy(document)) == policy
    damaged = deepcopy(document)
    damaged["near_miss_max_hard_fail_margin_multiplier"] = 1.
    with pytest.raises(ValueError, match="Frozen evaluation policy"):
        from_document(damaged)
    binder = {"bins": record_binding(resolve(STRUCTURAL_BINDER_PROFILE)), "metrics": dict(row["metrics"])}
    assert not is_near_miss(binder["metrics"], policy=record_policy(binder))
    with pytest.raises(ValueError, match="different evaluation policies"):
        records_policy([row, binder])


def test_baseline_multiplier_table_names_known_profiles_only():
    from importlib.resources import files
    from trex.configuration_yaml import load_yaml
    data = load_yaml(files("trex").joinpath("data/config/evaluation/structural_baseline.yaml").read_bytes())
    assert data["near_miss_max_hard_fail_margin_multiplier_by_profile"] == {NEW: 10.0}
    data["near_miss_max_hard_fail_margin_multiplier_by_profile"] = {"unknown_profile": 10.}
    with pytest.raises(ValueError, match="unknown observation profiles"):
        StructuralBaseline.parse(data)
    data["near_miss_max_hard_fail_margin_multiplier_by_profile"] = {NEW: 0.}
    with pytest.raises(ValueError):
        StructuralBaseline.parse(data)
