"""Protect strict boundaries and prevent progress summaries from inventing success."""
from copy import deepcopy

import pytest

from trex.structural_progress import progress


@pytest.fixture(autouse=True)
def declared_target_frame_observation_profile(target_frame_profile):
    """Use the evaluator profile already declared by this module's canonical rows (and its campaign goal)."""


from trex.tests.fixtures.structural_progress import canonical  # noqa: F401


def test_sufficiency_caps_gaps_without_losing_measurements():
    adequate = canonical()
    stronger = canonical(p=99., i=.01, r=.1)
    for row in (adequate, stronger):
        before = deepcopy(row)
        result = progress(row)
        assert result["structural_strict_hit"] is True
        assert not result["beyond_threshold_bonus"] and result["combined_reward"] is None
        assert all(axis["gap_to_boundary"] == 0 for axis in result["axes"].values())
        assert all(axis["meets_target"] for axis in result["axes"].values())
        assert {key: axis["value"] for key, axis in result["axes"].items()} == row["metrics"]
        assert row == before


def test_vector_retains_different_failures_and_exclusive_rmsd_boundary():
    failed = progress(canonical(p=87., i=.3, r=1.5, classification="valid_nonstrict"))
    assert failed["structural_strict_hit"] is False
    assert failed["axes"]["pLDDT"]["gap_to_boundary"] == 3
    assert failed["axes"]["iPAE"]["gap_to_boundary"] == pytest.approx(.3-7/31)
    rmsd = failed["axes"]["binder_scRMSD"]
    assert rmsd["gap_to_boundary"] == 0 and not rmsd["meets_target"]
    assert rmsd["exclusive_boundary_unmet"]
    # A strict label cannot hide the open boundary, even with all other axes passing.
    # Typed and visible for this row only, never strict evidence.
    conflict = progress(canonical(r=1.5))
    assert conflict["status"] == "label_value_conflict" and "class conflicts" in conflict["reason"]
    assert (conflict["canonical_evaluation_class"], conflict["raw_values_class"]) == ("strict", "valid_nonstrict")
    assert conflict["structural_strict_hit"] is None and conflict["axes"] == {}


@pytest.mark.parametrize("bins", [
    {"observation_profile": "native_af2"}, {"evaluation_status": "incomplete"},
    {"canonical_primary": "false"}, {"canonical_primary": False}, {"canonical_primary": None},
])
def test_native_advisory_and_incomplete_are_not_promoted(bins):
    row = canonical()
    row["bins"].update(bins)
    result = progress(row)
    assert result["structural_strict_hit"] is None and result["axes"] == {}


@pytest.mark.parametrize("metric,value", [
    ("pLDDT", float("nan")), ("iPAE", 7.), ("binder_scRMSD", float("inf")),
    ("iPAE", None), ("pLDDT", True),
])
def test_invalid_complete_metrics_fail_closed(metric, value):
    row = canonical()
    row["metrics"][metric] = value
    result = progress(row)
    assert result["status"] == "invalid_complete_metrics" and "invalid structural metrics" in result["reason"]
    assert result["structural_strict_hit"] is None and result["axes"] == {}


def test_ph_label_cannot_mint_strict_or_experimental_success():
    row = canonical(p=85., i=.4, r=2., classification="valid_nonstrict")
    row["bins"]["PH_tier"] = "PH-P1"
    row["metrics"]["iptm"] = .85
    result = progress(row)
    assert result["structural_strict_hit"] is False
    assert "experimental_success" not in result and "ph_admission" not in result
