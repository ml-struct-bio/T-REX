"""Structural success and capped, per-axis gaps; never a portfolio reward.

The values describe canonical observations. PH-P1 admission and later evidence
stages are separate verified contracts; this function cannot grant either one.
"""
from __future__ import annotations

from .success_criteria import STRICT_SUCCESS, canonical_metrics_valid, is_strict_success
from .evaluation_policy import record_policy, thresholds

PROFILE = "structural_progress"


def _complete_canonical_primary(bins) -> bool:
    import os
    from .af2_protocol import selected_observation_profile
    from .campaign_profiles import (STRUCTURAL_PROFILES, CANONICAL_OBSERVATION_PROFILES,
                                    unconfigured_observation_profile)
    # A reader without a configured profile (a tool reading an archive) takes the row's own
    # recorded structural profile; a row that records none takes the profile of archives that
    # record none, never the newer structural default.
    recorded = bins.get("observation_profile")
    selected = (selected_observation_profile() if os.environ.get("TREX_CANONICAL_OBSERVATION_PROFILE")
                else recorded if recorded in STRUCTURAL_PROFILES else unconfigured_observation_profile())
    if (selected in STRUCTURAL_PROFILES
            and bins.get("observation_profile") != selected):
        return False
    return (bins.get("observation_profile") in CANONICAL_OBSERVATION_PROFILES and bins.get("evaluation_status") == "complete"
            and bins.get("canonical_primary") in {True, "true"})


def label_conflict(bins, metrics):
    """``label_value_conflict`` / ``invalid_complete_metrics`` for a complete canonical primary L, else None.

    A completed canonical label that disagrees with its raw values (or whose raw values are
    invalid) is resolved before acting on it; meeting the numeric boundary does not promote it.
    """
    bins, metrics = bins or {}, metrics or {}
    if not _complete_canonical_primary(bins):
        return None
    if not canonical_metrics_valid(metrics):
        return "invalid_complete_metrics"
    expected_class = "strict" if is_strict_success(metrics, policy=record_policy({'bins': bins})) else "valid_nonstrict"
    return None if bins.get("canonical_evaluation_class") == expected_class else "label_value_conflict"


def progress(row):
    bins, metrics = row.get("bins", {}), row.get("metrics", {})
    out = {"profile": PROFILE, "structural_strict_hit": None, "status": "unavailable",
           "axes": {}, "beyond_threshold_bonus": False, "combined_reward": None}
    if not _complete_canonical_primary(bins):
        out["reason"] = "Requires a complete canonical primary L; native/advisory metrics are separate."
        return out
    # A completed canonical label that disagrees with its raw values is
    # resolved before action. Fail closed for THIS row only, typed and visible: it is
    # neither strict nor valid_nonstrict evidence, and the rest of the tick proceeds.
    conflict = label_conflict(bins, metrics)
    if conflict == "invalid_complete_metrics":
        out.update(status="invalid_complete_metrics",
                   reason="Complete canonical L has invalid structural metrics; held until resolved.")
        return out
    policy = record_policy(row)
    strict = is_strict_success(metrics, policy=policy)
    expected_class = "strict" if strict else "valid_nonstrict"
    if conflict == "label_value_conflict":
        out.update(status="label_value_conflict", canonical_evaluation_class=bins.get("canonical_evaluation_class"), raw_values_class=expected_class,
                   reason="Canonical L class conflicts with raw metrics; held until resolved.")
        return out
    for name, (threshold, direction) in thresholds(policy).items():
        value = metrics[name]
        passed = (value >= threshold if direction == "increase" else
                  value < threshold if name == "binder_scRMSD" else value <= threshold)
        gap = max(0., threshold-value if direction == "increase" else value-threshold)
        out["axes"][name] = {"value": value, "threshold": threshold, "direction_until_sufficient": direction,
            "unit": "0-100" if name == "pLDDT" else "PAE/31A" if name == "iPAE" else "angstrom",
            "meets_target": passed, "gap_to_boundary": gap,
            "exclusive_boundary_unmet": name == "binder_scRMSD" and value == threshold}
    out.update(status=expected_class, structural_strict_hit=strict,
        next_structural_question="preserve_sufficiency_and_address_unmet_campaign_evidence" if strict else
                                "reduce_axis_deficits_or_consider_supported_exploration")
    from .campaign_profiles import STRUCTURAL_PROFILES
    if bins.get("observation_profile") in STRUCTURAL_PROFILES:
        out["next_structural_question"] = "inspect_separate_axis_and_pose_evidence; strict_zero_does_not_block_exploration"
        out["biological_calibration"] = "unqualified_computational_milestone"
    return out
