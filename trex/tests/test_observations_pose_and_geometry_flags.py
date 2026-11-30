"""Failure boundaries on synthetic structures: package hashes, R pose labels, geometry flags.

CPU only; synthetic C3 homotrimers, no predictor.
"""
import json

import numpy as np
import pytest

from trex.observations import r_pose
from trex.observations.geometry import hotspot_ordinals, structure_flags
from trex.observations.structure import StructureMappingError
from trex.observations import protocols
from trex.tests.fixtures import observation_structures as fx

from trex.tests.fixtures.observations_pose_and_geometry_flags import (  # noqa: F401
    CHAINS,
    human_design,
)


# ------------------------------------------------------------------ R pose diagnostics

def sequences():
    return {**{c: fx.TARGET_SEQUENCE for c in CHAINS}, "binder": fx.BINDER_SEQUENCE}


def diagnostics(reference, prediction, **kwargs):
    return r_pose.sample_diagnostics(prediction=prediction, reference=reference, campaign=list(CHAINS),
                                     prediction_binder="D", reference_map={c: c for c in CHAINS}, reference_binder="D",
                                     sequences=sequences(), **kwargs)


PROFILE = protocols.r_pose_profile("r_pose_heuristic_cr050_dockq023_v1")


def test_r_pose_relocated_no_contacts_and_same_region(tmp_path):
    reference = human_design(tmp_path)
    far = fx.write_pdb(tmp_path / "far.pdb", {**fx.trimer(), "D": fx.binder(radius=40.)})
    value = diagnostics(reference, far)
    assert value["predicted_contact_count"] == 0 and value["contact_recovery"] is None
    assert value["design_agreement_DockQ"] is None and r_pose.label(value, PROFILE) == "no_contacts"
    # Binder on the outer face of one protomer, away from every design-interface residue.
    relocated = fx.write_pdb(tmp_path / "outer.pdb", {**fx.trimer(), "D": fx.binder(angle=120., radius=9.5, z0=42.)})
    value = diagnostics(reference, relocated)
    assert value["predicted_contact_count"] > 0 and value["shared_interface_target_residues"] == 0
    assert r_pose.label(value, PROFILE) == "relocated"
    shifted = fx.write_pdb(tmp_path / "shift.pdb", {**fx.trimer(), "D": fx.binder(z0=1.9 + 7.6)})
    value = diagnostics(reference, shifted)
    assert value["shared_interface_target_residues"] > 0
    assert r_pose.label(value, PROFILE) == "same_region_pose_disagreement"


def test_r_pose_label_threshold_boundaries():
    base = {"mapping_status": "complete", "predicted_contact_count": 5, "shared_interface_target_residues": 3,
            "binder_plddt": 80.}
    at = {**base, "contact_recovery": .5, "design_agreement_DockQ": .23}
    assert r_pose.label(at, PROFILE) == "design_consistent"  # >= is inclusive by profile definition
    below = {**base, "contact_recovery": .4999, "design_agreement_DockQ": .9}
    assert r_pose.label(below, PROFILE) == "same_region_pose_disagreement"
    assert r_pose.label({**below, "shared_interface_target_residues": 0}, PROFILE) == "relocated"
    assert r_pose.label({**at, "binder_plddt": 10.}, PROFILE) == "design_consistent"  # profile has no pLDDT floor
    strict = {**PROFILE, "binder_plddt_min": 70.}
    assert r_pose.label({**at, "binder_plddt": 69.9}, strict) == "low_binder_confidence"
    assert r_pose.label({"mapping_status": "invalid"}, PROFILE) == "invalid/mapping_incomplete"


def test_r_pose_mapping_errors_are_typed(tmp_path):
    reference = human_design(tmp_path)
    missing = fx.write_pdb(tmp_path / "missing.pdb", {"A": fx.trimer()["A"], "B": fx.trimer()["B"], "D": fx.binder()})
    with pytest.raises(StructureMappingError):
        diagnostics(reference, missing)
    other = fx.write_pdb(tmp_path / "other.pdb", {**fx.trimer(), "D": fx.binder("GGGGGGGG")})
    with pytest.raises(StructureMappingError, match="Binder"):
        diagnostics(reference, other)


def test_r_confidence_units_and_token_partition(tmp_path):
    reference = human_design(tmp_path)
    n = 3 * len(fx.TARGET_SEQUENCE) + len(fx.BINDER_SEQUENCE)
    good = {"plddt_fraction": np.full(n, .8), "pae": np.full((n, n), 5.), "iptm": .7, "ptm": .6}
    value = diagnostics(reference, reference, confidence=good)
    assert value["binder_plddt"] == pytest.approx(80.) and value["design_interface_contact_pae_A"] == pytest.approx(5.)
    # The global 4-chain ipTM is kept under an explicit name; no pair matrix -> unavailable.
    assert value["native_iptm_all_chains"] == .7 and "native_iptm" not in value
    assert value["binder_target_pair_iptm"] is None
    assert value["binder_target_pair_iptm_status"] == "unavailable_pair_chains_iptm_not_saved"
    with pytest.raises(StructureMappingError, match="fractions"):
        diagnostics(reference, reference, confidence={**good, "plddt_fraction": np.full(n, 80.)})
    with pytest.raises(StructureMappingError, match="token order"):
        diagnostics(reference, reference, confidence={**good, "pae": np.full((n - 1, n - 1), 5.)})


def test_r_aggregate_categories_need_qualified_profile_and_all_samples():
    ok = {"mapping_status": "complete", "label": "design_consistent"}
    assert r_pose.aggregate([ok] * 5, 5, PROFILE, qualified=True)["pose_support"] == "design_consistent"
    unqualified = r_pose.aggregate([ok] * 5, 5, PROFILE, qualified=False)
    assert unqualified["pose_support"] == "inconclusive_or_unavailable" and unqualified["samples_consistent"]
    assert unqualified["inconclusive_reason"] == "r_pose_profile_unqualified"
    raw = r_pose.aggregate([{"mapping_status": "complete", "label": None}] * 5, 5, None, qualified=False)
    assert raw["pose_support"] == "inconclusive_or_unavailable" and raw["raw_label"] is None
    missing = r_pose.aggregate([ok] * 4, 5, PROFILE, qualified=True)
    assert missing["pose_support"] == "inconclusive_or_unavailable" and missing["inconclusive_reason"] == "missing_or_invalid_samples"
    conflict = r_pose.aggregate([ok] * 4 + [{"mapping_status": "complete", "label": "relocated"}], 5, PROFILE, qualified=True)
    assert conflict["pose_support"] == "inconclusive_or_unavailable" and not conflict["samples_consistent"]
    disagree = [{"mapping_status": "complete", "label": "relocated"}] * 3 + [{"mapping_status": "complete", "label": "no_contacts"}] * 2
    value = r_pose.aggregate(disagree, 5, PROFILE, qualified=True)
    assert value["pose_support"] == "pose_disagreement" and not value["samples_consistent"]
    invalid = r_pose.aggregate([{"mapping_status": "invalid", "label": "invalid/mapping_incomplete"}] * 5, 5, PROFILE,
                               qualified=True)
    assert invalid["pose_support"] == "inconclusive_or_unavailable"  # invalid is never biological disagreement


# ------------------------------------------------------------------ geometry flags

def test_geometry_flags_per_protomer_cleft_overlap_and_missing_region(tmp_path):
    design = human_design(tmp_path)
    target = fx.write_pdb(tmp_path / "target.pdb", fx.trimer())
    definition = protocols.geometry_definition()
    spots = hotspot_ordinals(target, ["A3", "C3"], CHAINS)
    common = dict(chain_map={c: c for c in CHAINS}, binder_chain="D", campaign_chains=CHAINS,
                  target_sequences={c: fx.TARGET_SEQUENCE for c in CHAINS}, hotspots=spots, definition=definition)
    flags = structure_flags(design, **common)
    assert flags["protomers_contacted"] == ["A", "C"] and flags["configured_cleft_engaged"]
    assert flags["occupied_cleft_index"] == 0 and flags["per_protomer"]["B"]["contact_target_residues"] == 0
    assert set(flags["missing_N_terminal_region"]) == set(CHAINS)
    image = fx.write_pdb(tmp_path / "image.pdb", {**fx.trimer(), "D": fx.binder(angle=60.)})
    moved = structure_flags(image, **common)
    assert not moved["configured_cleft_engaged"] and moved["occupied_cleft_index"] != 0
    clash = fx.write_pdb(tmp_path / "clash.pdb", {**fx.trimer(), "D": fx.binder(radius=5.6, angle=2.)})
    value = structure_flags(clash, **common)
    assert value["trimer_overlap_totals"]["heavy_atom_pairs_below_2.0A"] > 0
    with pytest.raises(StructureMappingError, match="absent"):
        hotspot_ordinals(target, ["A99"], CHAINS)
    with pytest.raises(StructureMappingError, match="missing or changed"):
        structure_flags(design, **{**common, "target_sequences": {c: "A" * 14 for c in CHAINS}})


def test_geometry_rule_profile_is_opt_in_and_versioned():
    from trex.observations.geometry import _rule_status
    rules = protocols.geometry_rule_profile("c3_homotrimer_geometry_rules_v1")
    assert rules["status"] == "opt_in_unqualified"
    clean = {"configured_cleft_engaged": True, "missing_region_min_distance_A": 30.,
             "trimer_overlap_totals": {"heavy_atom_pairs_below_2.0A": 0}}
    flags = {"frozen_design_input": clean, "canonical_L_prediction": clean}
    assert _rule_status(flags, rules)[0] == "clear"
    severe = {**clean, "trimer_overlap_totals": {"heavy_atom_pairs_below_2.0A": 10}}
    assert _rule_status({**flags, "frozen_design_input": severe}, rules)[0] == "clear"
    assert _rule_status({**flags, "canonical_L_prediction": {**clean, "missing_region_min_distance_A": 19.}}, rules)[0] == "clear"
    with pytest.raises(ValueError):
        protocols.geometry_rule_profile("unversioned_rules")
