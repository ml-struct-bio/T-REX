"""Receipt-based PH admission; strict accounting and PH tiering are distinct.

The pure classifier consumes verified observations from the registry. It never
accepts an LLM's claimed tier, treats missing evidence as failure, or calibrates
the AF2 thresholds to RF3.

Tiers on the campaign's frozen L:
PH-P0 strict + eligibility; PH-P1 pLDDT>=80, ipTM>=0.80, RMSD<2.5;
PH-P2 pLDDT>=80, ipTM>=0.70, RMSD<3.5 + enabled qualified R support; else PH-P3.
The RMSD axis is the profile's strict RMSD; ipTM is the aggregate target-vs-binder score. iPAE is recorded
but is never a pH-parent gate: it only enters through the strict class.
"""
from __future__ import annotations

import math

from ..campaign_profiles import CANONICAL_OBSERVATION_PROFILES, rmsd_definition
from ..identity import digest

GEOMETRY_STATUSES = {"reviewed", "clear", "blocked", "review_required", "unknown"}
# One source of truth: campaign_profiles.rmsd_definition;
# this module follows it and never restates it.
RMSD_AXES = {profile: rmsd_definition(profile) for profile in sorted(CANONICAL_OBSERVATION_PROFILES)}
# The reasons that make a parent ``ineligible``: its tier (classify_parent), the frozen
# admission policy (geometry_admission.apply_policy) and the MPNN-descendant rule (registry).
INELIGIBLE_TIER = "no_eligible_tier_PH_P2_requires_enabled_qualified_support"
STRICT_PARENT_POLICY = "exploratory_policy_requires_canonical_strict_parent"
MPNN_STRICT_PARENT = "mpnn_descendant_requires_canonical_strict"
DECISIVE_INELIGIBLE_REASONS = (INELIGIBLE_TIER, STRICT_PARENT_POLICY, MPNN_STRICT_PARENT)


def decisive_first(reasons) -> list:
    """An ineligible parent's decisive tier/policy reasons first, then the others;
    each part keeps the classifier's order (tier, admission policy, lineage rule)."""
    return sorted(reasons, key=lambda reason: reason not in DECISIVE_INELIGIBLE_REASONS)


def _finite(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def classify_parent(*, metrics: dict | None, common: dict, qualification: dict,
                    ph_p2_enabled: bool = False, full_ecd_observation: dict | None = None,
                    observation_profile: str | None = None, unresolved: tuple[str, ...] = (), policy=None,
                    require_geometry: bool = True) -> dict:
    """``unresolved`` names evidence that is neither confirmed nor cleared (e.g. a
    target-chain representation difference). Like unresolved geometry, it holds a
    numerically tiered parent at ``review_required``; it is never a confirmed
    ``blocked`` failure and never upgrades PH-P3. ``require_geometry=False`` is
    the prepared campaign contract, not a measured geometry status; callers then
    omit that observation from ``common`` while retaining the input checks."""
    required = {"campaign_denovo", "sequence_mapping_valid", "target_unchanged",
                "complete_L", "same_L_profile", "files_verified"}
    if not isinstance(unresolved, (tuple, list)) or any(not isinstance(r, str) or not r for r in unresolved):
        raise ValueError("Unresolved admission evidence must be named reasons")
    if type(require_geometry) is not bool:
        raise ValueError("Geometry review requirement must be explicit boolean")
    if set(common) != required | {"known_control"} | ({"geometry_status"} if require_geometry else set()):
        raise ValueError("Incomplete PH common eligibility schema")
    if any(type(common[k]) is not bool for k in required | {"known_control"}):
        raise ValueError("Common eligibility requires explicit booleans")
    if type(ph_p2_enabled) is not bool:
        raise ValueError("PH-P2 enable must be explicit")
    if observation_profile is not None and observation_profile not in RMSD_AXES:
        raise ValueError("Unknown PH-tier observation profile")
    geometry = common.get("geometry_status")
    if require_geometry and geometry not in GEOMETRY_STATUSES:
        raise ValueError("Unknown full-target geometry status")
    out = {"schema": "trex.ph-admission.v1", "tier": None, "status": "incomplete",
           "reasons": [], "raw_L": metrics, "common": common,
           "qualification": qualification, "PH_P2_enabled": ph_p2_enabled,
           "full_ecd_observation": full_ecd_observation,
           "experimental_pH_selectivity": "unmeasured"}
    if observation_profile is not None:
        out.update(observation_profile=observation_profile, rmsd_axis=RMSD_AXES[observation_profile],
                   iptm_scope="aggregate_target_vs_binder", iPAE_role="recorded_not_a_PH_parent_gate")
    from ..evaluation_policy import baseline, thresholds
    if policy is not None and policy != baseline():
        out['strict_thresholds'] = {name: value[0] for name, value in thresholds(policy).items()}
    reasons = out["reasons"]
    if common["known_control"] or not common["campaign_denovo"]:
        out["status"] = "blocked"
        reasons.append("known_control_or_non_campaign_lineage")
    elif not common["sequence_mapping_valid"] or not common["target_unchanged"]:
        out["status"] = "blocked"
        reasons.append("confirmed_mapping_or_target_identity_failure")
    elif not all(common[k] for k in required):
        reasons.extend(sorted(k for k in required if not common[k]))
    elif not metrics or any(metrics.get(k) is None for k in ("pLDDT", "ipTM", "scRMSD")):
        reasons.append("missing_L_axis_including_ipTM")
    else:
        for key, value in metrics.items():
            if key not in {"pLDDT", "ipTM", "scRMSD", "iPAE"} or value is None:
                continue
            if not _finite(value):
                raise ValueError("Nonfinite/malformed L metric")
        p, ip, rmsd, pae = (metrics.get(k) for k in ("pLDDT", "ipTM", "scRMSD", "iPAE"))
        if not (0 <= p <= 100 and 0 <= ip <= 1 and rmsd >= 0
                and (pae is None or 0 <= pae <= 31.75 / 31 + 1e-6)):
            raise ValueError("L metric unit/range mismatch")
        # Strict needs iPAE; a missing iPAE leaves only the strict class unknown.
        from ..success_criteria import STRICT_SUCCESS, passes_strict_thresholds
        from ..evaluation_policy import thresholds
        strict_thresholds = thresholds(policy)
        strict = None if pae is None else passes_strict_thresholds(pLDDT=p, iPAE=pae, binder_scRMSD=rmsd, policy=policy)
        p1 = p >= 80 and ip >= .8 and rmsd < 2.5
        obs = full_ecd_observation or {}
        r_support = obs.get("qualified") is True and obs.get("category") == "support"
        p2 = ph_p2_enabled and r_support and p >= 80 and ip >= .7 and rmsd < 3.5
        if (strict is None and not p1 and p >= strict_thresholds["pLDDT"][0]
                and rmsd < strict_thresholds["binder_scRMSD"][0]):
            # Could be strict (PH-P0) once iPAE is known; never guess the tier.
            reasons.append("strict_class_unresolved_iPAE_missing")
            out["admission_id"] = digest(out)
            return out
        out["tier"] = "PH-P0" if strict else "PH-P1" if p1 else "PH-P2" if p2 else "PH-P3"
        if strict is None:
            out["strict_class"] = "unresolved_iPAE_missing"
        out["status"] = "admissible" if out["tier"] != "PH-P3" else "ineligible"
        if out["tier"] == "PH-P1" and qualification.get("status") not in {
                "qualified", "provisionally_qualified_for_bounded_pilot"}:
            out["status"] = "incomplete"
            reasons.append("PH_P1_protocol_qualification_missing")
        if out["tier"] != "PH-P3" and unresolved:
            out["status"] = "review_required"
            reasons.extend(unresolved)
        if out["tier"] == "PH-P3":
            reasons.append(INELIGIBLE_TIER)
    out["admission_id"] = digest(out)
    return out
