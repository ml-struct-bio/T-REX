"""Numerical retention diagnostics; calibration and expansion authority are separate.

iPAE is recorded and compared when present but never gates a pH parent,
retention or expansion. Parent-relative deltas use the
canonical seed-0 L of parent and child (the frozen evaluator seed).
"""
from __future__ import annotations

import math

from ..identity import require_digest

AXES = ("pLDDT", "ipTM", "scRMSD", "iPAE")
GATED_AXES = ("pLDDT", "ipTM", "scRMSD")
STRUCTURAL_FLOOR = {"pLDDT_min": 80, "ipTM_min": .7, "scRMSD_A_upper_exclusive": 3.5}


def _finite(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _metrics(value):
    if value is not None and not isinstance(value, dict):
        raise ValueError("L metrics must be a mapping")
    if value is None or any(value.get(k) is None for k in GATED_AXES):
        return None
    if not all(_finite(value[k]) for k in AXES if value.get(k) is not None):
        raise ValueError("Malformed/nonfinite L metrics")
    pae = value.get("iPAE")
    if not (0 <= value["pLDDT"] <= 100 and 0 <= value["ipTM"] <= 1
            and value["scRMSD"] >= 0 and (pae is None or 0 <= pae <= 31.75 / 31 + 1e-6)):
        raise ValueError("L metric units/ranges differ from the canonical profile")
    return {k: value.get(k) for k in AXES}


def _delta(child, parent):
    return {k: (None if child[k] is None or parent[k] is None else child[k] - parent[k]) for k in AXES}


def structural_retention(parent_L, child_L, *, tau=None):
    """Report absolute floors and parent-relative changes without granting a lease.

    Supplying tolerances tests numbers only: the caller still needs a separately
    verified, profile-bound calibration receipt and reviewed geometry. Missing tau
    remains unresolved even if both observations pass the same L class.
    """
    parent, child = _metrics(parent_L), _metrics(child_L)
    if tau is not None and (set(tau) != set(GATED_AXES)
                           or any(not _finite(v) or v < 0 for v in tau.values())):
        raise ValueError("Explicit finite nonnegative per-axis tolerances required")
    result = {"status": "incomplete", "parent_relative_delta": None,
              "absolute_floor": None, "relative_retention": None,
              "tau": dict(tau) if tau is not None else None,
              "parent_relative_reference": "canonical_L_evaluator_seed_0",
              "iPAE_role": "recorded_not_gating",
              "calibration_receipt_verified": False, "expansion_authorized": False}
    if parent is None or child is None:
        return result
    delta = _delta(child, parent)
    # One source of truth for the absolute floor (expansion condition 1); the tau freeze manifest
    # must record exactly these values (calibration.freeze_tau/tau_status).
    floor = {"pLDDT": child["pLDDT"] >= STRUCTURAL_FLOOR["pLDDT_min"],
             "ipTM": child["ipTM"] >= STRUCTURAL_FLOOR["ipTM_min"],
             "scRMSD": child["scRMSD"] < STRUCTURAL_FLOOR["scRMSD_A_upper_exclusive"]}
    relative = (None if tau is None else {
        "pLDDT": delta["pLDDT"] >= -tau["pLDDT"],
        "ipTM": delta["ipTM"] >= -tau["ipTM"],
        "scRMSD": delta["scRMSD"] <= tau["scRMSD"]})
    result.update(parent_relative_delta=delta, absolute_floor=floor, relative_retention=relative,
                  status=("absolute_floor_failed" if not all(floor.values()) else
                          "tau_unfrozen" if relative is None else
                          "relative_deterioration" if not all(relative.values()) else "numerical_pass"))
    return result


def matched_contrast(arm, baseline):
    """Same-group/same-solver-seed lambda0 comparison; no pH phenotype score."""
    if (arm["comparison_group_id"] != baseline["comparison_group_id"]
            or arm["solver_seed"] != baseline["solver_seed"] or baseline["lambda"] != 0):
        raise ValueError("Comparison requires matched group and lambda0 solver seed")
    require_digest(arm["comparison_group_id"])
    child, control = _metrics(arm.get("canonical_evaluation_metrics")), _metrics(baseline.get("canonical_evaluation_metrics"))
    out = {"status": "incomplete", "baseline_design_key": baseline["design_key"],
           "canonical_evaluation_delta": None, "energy_delta": None, "same_canonical_molecule": None,
           "experimental_pH_selectivity": "unmeasured"}
    if child is not None and control is not None:
        out["canonical_evaluation_delta"] = _delta(child, control)
    a, b = arm.get("scores"), baseline.get("scores")
    if a is not None and b is not None:
        if not all(_finite(s.get(k)) for s in (a, b) for k in ("H_stab", "selective_energy")):
            raise ValueError("Malformed paired energies")
        out["energy_delta"] = {k: a[k] - b[k] for k in ("H_stab", "selective_energy")}
    if arm.get("molecule_key") and baseline.get("molecule_key"):
        out["same_canonical_molecule"] = arm["molecule_key"] == baseline["molecule_key"]
    if out["canonical_evaluation_delta"] is not None and out["energy_delta"] is not None and out["same_canonical_molecule"] is not None:
        out["status"] = "complete_comparison"
    return out


def within_group_pareto(group_id, entries):
    """Exact epsilon-zero hypothesis front and canonical-molecule grouping.

    All three axes are minimized. A molecule with multiple token hypotheses is
    listed once, preserving every hypothesis instead of inventing an aggregate
    protein score. This is not a pH-slot or expansion eligibility classifier.
    """
    require_digest(group_id)
    seen, values, molecules = set(), {}, {}
    for item in entries:
        if item["comparison_group_id"] != group_id:
            raise ValueError("Cross-group raw Potts comparison is forbidden")
        key, molecule = require_digest(item["design_key"]), require_digest(item["molecule_key"])
        if key in seen:
            raise ValueError("Duplicate hypothesis identity")
        seen.add(key)
        count = item["canonical_edit_count"]
        if type(count) is not int or count < 0:
            raise ValueError("Canonical edit count must be a nonnegative integer")
        score = (item["scores"]["H_stab"], item["scores"]["selective_energy"], count)
        if not all(_finite(v) for v in score):
            raise ValueError("Nonfinite Pareto axis")
        values[key] = score
        molecules.setdefault(molecule, []).append(key)
    front = sorted(k for k, point in values.items() if not any(
        all(a <= b for a, b in zip(other, point)) and any(a < b for a, b in zip(other, point))
        for j, other in values.items() if j != k))
    return {"comparison_group_id": group_id, "epsilon": 0,
            "axes_minimized": ["H_stab", "selective_energy", "canonical_edit_count"],
            "nondominated_hypotheses": front,
            "molecules": [{"molecule_key": k, "hypotheses": sorted(v),
                           "nondominated_hypotheses": sorted(set(v) & set(front))}
                          for k, v in sorted(molecules.items())],
            "distinct_molecules": len(molecules), "expansion_authorized": False}


CHILD_GEOMETRY = {"clear", "blocked", "review_required", "unresolved"}


def expansion_eligibility(*, arm: dict, parent_L: dict | None, parent_molecule_key: str | None,
                          tau_status: dict, child_geometry: str | None, contrast: dict | None,
                          pareto_nondominated: bool | None) -> dict:
    """All four conditions jointly, plus within-group Pareto (eps=0).

    1. complete L, pLDDT>=80, RMSD<3.5, ipTM>=0.70 (absolute floor);
    2. only when ``child_geometry`` is given: unresolved geometry -> review;
    3. parent-relative change within the *frozen* tau (seed-0 canonical L);
    4. interpretable matched lambda0 comparison and not a canonical duplicate.
    ``child_geometry=None`` omits the geometry review requirement; it is not a
    clear observation. Passing grants no lease: reservation and an explicit proposal still apply.
    """
    if child_geometry is not None and child_geometry not in CHILD_GEOMETRY:
        raise ValueError("Unknown child geometry status")
    reasons = []
    out = {"schema": "trex.proton-expansion-eligibility.v1", "design_key": arm.get("design_key"),
           "conditions": {}, "eligible": False, "status": "incomplete", "reasons": reasons,
           "tau_status": tau_status.get("status"), "expansion_enabled": bool(tau_status.get("expansion_enabled")),
           "experimental_pH_selectivity": "unmeasured", "lease_granted": False}
    if arm.get("lambda") == 0:
        out.update(status="matched_control_not_expansion_candidate")
        return out
    tau = tau_status.get("tau") if tau_status.get("expansion_enabled") else None
    retention = structural_retention(parent_L, arm.get("canonical_evaluation_metrics"), tau=tau)
    complete = retention["absolute_floor"] is not None
    c1 = complete and all(retention["absolute_floor"].values())
    c3 = retention["relative_retention"] is not None and all(retention["relative_retention"].values())
    duplicate = (contrast is None or contrast.get("same_canonical_molecule") is not False
                 or arm.get("molecule_key") is None or arm.get("molecule_key") == parent_molecule_key
                 or arm.get("canonical_primary") is False)
    c4 = bool(contrast and contrast.get("status") == "complete_comparison") and not duplicate
    out["conditions"] = {"1_absolute_floor": c1 if complete else None,
                         **({"2_child_geometry": child_geometry} if child_geometry is not None else {}),
                         "3_frozen_tau_relative": c3 if tau is not None and complete else None,
                         "4_matched_lambda0_not_duplicate": c4, "within_group_pareto": pareto_nondominated}
    out["retention"] = retention
    if not complete:
        reasons.append("incomplete_child_or_parent_L")
    elif not c1:
        reasons.append("absolute_floor_failed")
    if child_geometry == "blocked":
        reasons.append("new_confirmed_full_target_geometry_failure")
    elif child_geometry is not None and child_geometry != "clear":
        reasons.append("child_geometry_unresolved_requires_review")
    if not tau_status.get("expansion_enabled"):
        reasons.append("tau_unfrozen_or_not_expansion_enabled")
    elif complete and not c3:
        reasons.append("relative_deterioration_beyond_frozen_tau")
    if not (contrast and contrast.get("status") == "complete_comparison"):
        reasons.append("matched_lambda0_comparison_incomplete")
    elif duplicate:
        reasons.append("canonical_duplicate_of_parent_or_lambda0")
    if pareto_nondominated is not True:
        reasons.append("not_on_within_group_pareto_front" if pareto_nondominated is False
                       else "within_group_pareto_unavailable")
    out["eligible"] = not reasons
    out["status"] = ("eligible" if not reasons else
                     "blocked" if child_geometry == "blocked" else
                     "incomplete" if not complete or "matched_lambda0_comparison_incomplete" in reasons else
                     "review_required" if reasons == ["child_geometry_unresolved_requires_review"] else
                     "not_eligible")
    return out
