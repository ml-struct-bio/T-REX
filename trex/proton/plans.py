"""Torch-free center placement, plan layout and normalization diagnostics.

The process-isolated runner calls these with native tables; tests call them
with synthetic directed Potts fixtures. Single-center target-frame plans
keep their exact dict layout so a reconstructed plan stays byte-identical.
"""
from __future__ import annotations

from .contracts import family_centers, family_stage, paired_arms
from .profiles import profile_digest, is_official, is_default_acidic_on, tokens

SPREAD_FLOOR = 1e-6          # pinned upstream _block_zscales/_zscale floor
EMPTY_SPREAD = 1.0           # pinned upstream value for an empty distribution
MIXED_PLACEMENT_RULE = "upstream_center_types_distinct_best_ranked_in_family_order"


def scan_sites(model, assignment, candidates, binder_positions, *, context_position_of, free,
               target_idx: int, comparison_idx: int) -> list[dict]:
    """Rank every free interface site once against the frozen original assignment.

    ``placement_gap = E_i(target) - E_i(comparison)`` evaluated with all other
    positions fixed (upstream ``_ranked_candidates``; lower first). The same
    formula serves both directions because target/comparison come from the
    frozen profile. ``context_position_of`` maps native res_id -> context index.
    """
    scanned = []
    for site in candidates:
        p = context_position_of(site["native_res_id"])
        if not free(p):
            continue
        conditional = sum(model.conditional_parts(assignment, int(p), binder_positions).values())
        scanned.append({**site, "context_position": int(p),
                        "placement_gap": float(conditional[target_idx] - conditional[comparison_idx])})
    return scanned


def choose_sites(scans: list[list[dict]]) -> list[dict]:
    """One site per center family, lowest gap then canonical binder position.

    Mixed plans follow upstream ``center_types`` semantics: families in plan
    order, each taking its best-ranked site not already used (distinct positions).
    """
    used, chosen = set(), []
    for scanned in scans:
        ranked = sorted(scanned, key=lambda s: (s["placement_gap"], s["binder_position"]))
        site = next((s for s in ranked if s["binder_position"] not in used), None)
        if site is None:
            raise ValueError("no_distinct_free_interface_center")
        used.add(site["binder_position"])
        chosen.append(site)
    return chosen


def plan_sites(plan: dict) -> list[dict]:
    return [plan["chosen_site"]] if "chosen_site" in plan else list(plan["chosen_sites"])


def center_map(plan: dict) -> dict[int, str]:
    """Zero-based binder position -> canonical family letter for every pinned center."""
    letters = family_centers(plan["family"])
    sites = plan_sites(plan)
    if len(sites) != len(letters):
        raise ValueError("Plan center count differs from its family")
    out = {}
    for site, letter in zip(sites, letters):
        if site["binder_position"] in out:
            raise ValueError("Mixed plan centers must occupy distinct positions")
        out[site["binder_position"]] = letter
    return out


# The non-center mask excludes only the v6 unknown token and the
# HIS-A/ASP-A/GLU-A states, so protonated (acid-state) tokens stay
# allowed at non-center positions. A lambda>0 arm can therefore lower the selective
# gap through acid-state neighbour tokens, a minority state at the pH 7.4 ON state of
# a neutral-ON/acidic-OFF campaign. Reported per arm; never a gate or a score.
ACID_STATE_TOKENS = ("HIS-P", "ASP-P", "GLU-P")
NONCENTER_ACID_SCHEMA = "trex.proton-noncenter-acid-state-tokens.v1"


def noncenter_acid_state_tokens(token_sequence, *, center_binder_positions, designable_binder_positions,
                                pinned_tokens=None, desired_direction=None) -> dict:
    """Acid-state (protonated) tokens at non-center binder positions of one arm.

    ``token_sequence`` is the arm's binder token sequence (receipt
    ``token_sequence``, zero-based binder positions). ``pinned_tokens`` is the
    pinned starting state of the same positions when known (then each position
    records whether the solver introduced it). Diagnostic only.
    """
    if not isinstance(token_sequence, (list, tuple)) or not all(isinstance(t, str) for t in token_sequence):
        raise ValueError("Arm token sequence must be a list of token names")
    if pinned_tokens is not None and len(pinned_tokens) != len(token_sequence):
        raise ValueError("Pinned token sequence length differs from the arm token sequence")
    centers = {int(p) for p in center_binder_positions}
    designable = {int(p) for p in designable_binder_positions}
    positions = []
    for index, token in enumerate(token_sequence):
        if index in centers or token not in ACID_STATE_TOKENS:
            continue
        positions.append({"binder_position": index, "token": token, "designable": index in designable,
                          "introduced_by_solver": None if pinned_tokens is None else pinned_tokens[index] != token})
    relation = {"low_pH_OFF": "acid-state tokens are the OFF-state (comparison) protonation states of this campaign",
                "low_pH_ON": "acid-state tokens are the ON-state (target) protonation states of this campaign"}
    return {"schema": NONCENTER_ACID_SCHEMA, "tokens_considered": list(ACID_STATE_TOKENS),
            "count": len(positions), "designable_count": sum(p["designable"] for p in positions),
            "introduced_count": (None if pinned_tokens is None
                                 else sum(bool(p["introduced_by_solver"]) for p in positions)),
            "positions": positions, "direction_relation": relation.get(desired_direction),
            "role": "diagnostic_not_a_gate_or_score",
            "interpretation": ("Non-center binder positions holding protonated His/Asp/Glu tokens in the solver output; "
                               "the frozen mask allows them. A selective-gap change can come from them as well "
                               "as from the pinned center.")}


def spread_status(value: float, varies: bool) -> str:
    if not varies:
        return "uninformative_empty_distribution_unit_scale"
    if value <= SPREAD_FLOOR:
        return "uninformative_floored"
    return "informative"


def normalization_diagnostics(scales, *, selective_rows_vary: bool, stability_rows_vary: bool) -> dict:
    """A zero/floored spread is not a large standardized effect."""
    sd_h, sd_sel = float(scales[0]), float(scales[1])
    stability = spread_status(sd_h, stability_rows_vary)
    selective = spread_status(sd_sel, selective_rows_vary)
    return {"schema": "trex.proton-normalization-diagnostics.v1",
            "sdH": sd_h, "sdSel": sd_sel, "floor": SPREAD_FLOOR, "empty_spread": EMPTY_SPREAD,
            "stability_axis": stability, "selective_axis": selective,
            "stability_axis_informative": stability == "informative",
            "selective_axis_informative": selective == "informative",
            "interpretation": "Standardized deltas on an uninformative axis are unit artefacts, not effects."}


def legacy_spread_flags(normalization: dict) -> dict:
    """A plan without a diagnostics receipt: report only what the values prove."""
    def status(value):
        if value <= SPREAD_FLOOR:
            return "uninformative_floored"
        if value == EMPTY_SPREAD:
            return "unverified_possible_empty_distribution"
        return "unverified_nonfloored"
    return {"schema": "trex.proton-normalization-diagnostics.v1", "source": "derived_from_values_legacy_plan",
            "stability_axis": status(normalization["sdH"]), "selective_axis": status(normalization["sdSel"]),
            "stability_axis_informative": None if normalization["sdH"] > SPREAD_FLOOR else False,
            "selective_axis_informative": None if normalization["sdSel"] > SPREAD_FLOOR else False}


def build_plan(profile: dict, *, family: str, context: dict, potts_table_hash: str, scans: list[list[dict]],
               sites: list[dict], pins: list[dict], designable_context: list[int], designable_binder: list[int],
               cap: int, allowed: list[int], pinned_assignment: list[int], normalization: dict,
               criteria_template: dict, target_chains, encoding_context: dict | None = None) -> dict:
    specs = tokens(profile, family)
    if len(specs) != len(sites) or len(scans) != len(sites):
        raise ValueError("Center plan family/site mismatch")
    if family_stage(family) == "A":
        group = {"schema": "trex.proton-center-plan.v1", "protocol_id": profile["protocol_id"],
                 "context_hash": context["encoded_context_id"], "potts_table_hash": potts_table_hash,
                 "family": family, "placement_scan": scans[0], "chosen_site": sites[0],
                 "desired_direction": profile["desired_direction"], "experimental_pH_selectivity": "unmeasured",
                 "mechanism_hypothesis": profile["mechanism_hypothesis"],
                 "center_tokens": {"target": specs[0]["target"], "alternative": specs[0]["comparison"]},
                 "pins": pins, "designable_context_positions": designable_context,
                 "designable_binder_positions": designable_binder,
                 "canonical_edit_cap": cap, "allowed_token_indices": allowed,
                 "pinned_assignment": pinned_assignment, "normalization": normalization,
                 "criteria_template": criteria_template, "arms": paired_arms()}
        if is_default_acidic_on(profile) and len(tuple(target_chains)) == 1:
            return _with_encoding(group, encoding_context)  # single-center target-frame layout
    else:
        group = {"schema": "trex.proton-center-plan.v1", "protocol_id": profile["protocol_id"],
                 "context_hash": context["encoded_context_id"], "potts_table_hash": potts_table_hash,
                 "family": family, "placement_scan": {s["family"]: scan for s, scan in zip(specs, scans)},
                 "chosen_sites": sites, "placement_rule": MIXED_PLACEMENT_RULE,
                 "desired_direction": profile["desired_direction"], "experimental_pH_selectivity": "unmeasured",
                 "mechanism_hypothesis": profile["mechanism_hypothesis"],
                 "center_tokens": specs, "pins": pins, "designable_context_positions": designable_context,
                 "designable_binder_positions": designable_binder,
                 "canonical_edit_cap": cap, "allowed_token_indices": allowed,
                 "pinned_assignment": pinned_assignment, "normalization": normalization,
                 "criteria_template": criteria_template, "arms": paired_arms()}
    group.update(stage=family_stage(family), solver_profile_id=profile["profile_id"],
                 solver_profile_sha256=profile_digest(profile),
                 target_chains=list(target_chains))
    if is_official(profile):
        group.pop("arms")  # Output conditions belong to each independent execution request.
        group["solver_profile_payload"] = profile
        group["placement_scan"] = [{"center_ordinal": i, "family": s["family"], "candidates": scan}
                                   for i, (s, scan) in enumerate(zip(specs, scans))]
    return _with_encoding(group, encoding_context)


def _with_encoding(group: dict, encoding_context: dict | None) -> dict:
    """A versioned non-default encoding context is part of the plan (and so of its
    comparison_group_id); it never shares a group with a design-pose-encoded plan. A design-pose
    plan has no encoding field."""
    if encoding_context and encoding_context.get("profile_id", "design_pose_v1") != "design_pose_v1":
        group["encoding_context"] = {k: encoding_context[k] for k in
                                     ("profile_id", "decision", "encoding_pose_sha256", "design_pose_sha256",
                                      "metric_reference_sha256", "child_input_basis")}
    return group
