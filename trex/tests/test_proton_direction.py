"""Direction semantics: neutral-ON/acidic-OFF vs acidic-ON.

Synthetic directed Potts fixtures only; no checkpoint, torch or GPU.
"""
import copy

import numpy as np
import pytest

from trex.identity import digest
from trex.proton import profiles
from trex.proton.contracts import DEP_MAP, criteria_values, paired_arms
from trex.proton.plans import build_plan, center_map, choose_sites, scan_sites
from trex.proton.scores import Center, DirectedPotts

TOKENS = ["ALA", "HIS-P", "HIS-S", "ASP-P", "ASP-D", "GLU-P", "GLU-D"]
T2I = {t: i for i, t in enumerate(TOKENS)}


def test_frozen_profiles_and_acidic_on_byte_identity():
    acidic_on = profiles.profile(profiles.ACIDIC_ON_PROFILE_ID)
    assert acidic_on["criteria"] == criteria_values()  # the acidic-ON criteria are unchanged
    assert acidic_on["criteria"]["dep_map"] == DEP_MAP
    assert {k: v["target"] for k, v in acidic_on["family_tokens"].items()} == {"H": "HIS-P", "D": "ASP-P", "E": "GLU-P"}
    assert acidic_on["desired_direction"] == "low_pH_ON"
    assert digest(acidic_on) == profiles.FROZEN_SHA256[profiles.ACIDIC_ON_PROFILE_ID]
    acidic_off = profiles.profile(profiles.STRUCTURAL_OFF_PROFILE_ID)
    assert acidic_off["desired_direction"] == "low_pH_OFF"
    assert acidic_off["criteria"]["dep_map"] == {"HIS-S": ["HIS-P"], "ASP-D": ["ASP-P"], "GLU-D": ["GLU-P"]}
    assert {k: (v["target"], v["comparison"]) for k, v in acidic_off["family_tokens"].items()} == {
        "H": ("HIS-S", ["HIS-P"]), "D": ("ASP-D", ["ASP-P"]), "E": ("GLU-D", ["GLU-P"])}
    # Only target/comparison/direction and their documentation differ from acidic-ON.
    keys = set(acidic_off["criteria"]) | set(acidic_on["criteria"])
    changed = {k for k in keys if acidic_off["criteria"].get(k) != acidic_on["criteria"].get(k)}
    assert changed == {"dep_map", "center_protonation_types"}
    assert digest(acidic_off) == profiles.FROZEN_SHA256[profiles.STRUCTURAL_OFF_PROFILE_ID]
    assert profiles.FROZEN_SHA256[profiles.STRUCTURAL_OFF_PROFILE_ID] != profiles.FROZEN_SHA256[profiles.ACIDIC_ON_PROFILE_ID]


def test_profile_drift_fails_closed(monkeypatch):
    def drifted():
        value = profiles._structural(False)
        value["family_tokens"]["H"] = {"target": "HIS-P", "comparison": ["HIS-S"]}
        return value
    monkeypatch.setitem(profiles._BUILDERS, profiles.STRUCTURAL_OFF_PROFILE_ID, drifted)
    with pytest.raises(ValueError, match="drifted"):
        profiles.profile(profiles.STRUCTURAL_OFF_PROFILE_ID)


def test_campaign_profile_cannot_cross_directions():
    off_sha = profiles.FROZEN_SHA256[profiles.STRUCTURAL_OFF_PROFILE_ID]
    assert profiles.campaign_profile("canonical_af2_target_aligned", {})["profile_id"] == profiles.ACIDIC_ON_PROFILE_ID
    with pytest.raises(ValueError, match="another campaign"):
        profiles.campaign_profile("canonical_af2_target_aligned", {"solver_profile_sha256": off_sha})
    with pytest.raises(ValueError, match="Unknown or ambiguous"):
        profiles.campaign_profile("canonical_af2_target_aligned", {"solver_profile_sha256": digest("other")})


def potts(seed=0, length=4):
    rng = np.random.default_rng(seed)
    edges = np.array([(0, 1), (1, 0), (2, 0), (0, 3), (3, 2), (1, 3)])
    return DirectedPotts(rng.normal(size=(length, len(TOKENS))), edges,
                         rng.normal(size=(len(edges), len(TOKENS), len(TOKENS))))


@pytest.mark.parametrize("letter", ["H", "D", "E"])
def test_selective_energy_sign_reverses_with_target_comparison(letter):
    """Eq.5 is E(target) - E(comparison); the acidic-OFF assignment is the reverse pair."""
    model = potts()
    acidic_on = profiles.tokens(profiles.profile(profiles.ACIDIC_ON_PROFILE_ID), letter)[0]
    acidic_off = profiles.tokens(profiles.profile(profiles.STRUCTURAL_OFF_PROFILE_ID), letter)[0]
    assert (acidic_off["target"], acidic_off["comparison"]) == (acidic_on["comparison"][0], [acidic_on["target"]])
    s = np.array([0, 0, 0, 0])
    s_e, s_t = s.copy(), s.copy()
    s_e[0], s_t[0] = T2I[acidic_on["target"]], T2I[acidic_off["target"]]
    sel_e = model.selective(s_e, [Center(0, T2I[acidic_on["target"]], (T2I[acidic_on["comparison"][0]],))], [0, 1])
    sel_t = model.selective(s_t, [Center(0, T2I[acidic_off["target"]], (T2I[acidic_off["comparison"][0]],))], [0, 1])
    assert sel_t["selective_energy"] == pytest.approx(-sel_e["selective_energy"])
    # The acidic-OFF selective energy is exactly the neutral-minus-acidic Hamiltonian gap
    # with the comparison state substituted at the fixed-context center.
    alt = s_t.copy(); alt[0] = T2I[acidic_off["comparison"][0]]
    assert sel_t["selective_energy"] == pytest.approx(model.hamiltonian(s_t) - model.hamiltonian(alt))
    with pytest.raises(ValueError, match="not pinned"):
        model.selective(s_e, [Center(0, T2I[acidic_off["target"]], (T2I[acidic_off["comparison"][0]],))], [0, 1])


def candidates(n):
    return [{"binder_position": i, "native_res_id": i + 1} for i in range(n)]


def test_placement_scan_ranks_by_target_minus_comparison_for_each_direction():
    model = potts(3)
    s = np.zeros(4, dtype=int)
    def scan(profile_id):
        spec = profiles.tokens(profiles.profile(profile_id), "H")[0]
        return scan_sites(model, s, candidates(2), [0, 1], context_position_of=lambda r: r - 1,
                          free=lambda p: True, target_idx=T2I[spec["target"]],
                          comparison_idx=T2I[spec["comparison"][0]])
    acidic_on, acidic_off = scan(profiles.ACIDIC_ON_PROFILE_ID), scan(profiles.STRUCTURAL_OFF_PROFILE_ID)
    for e, t in zip(acidic_on, acidic_off):
        assert t["placement_gap"] == pytest.approx(-e["placement_gap"])
        parts = sum(model.conditional_parts(s, e["context_position"], [0, 1]).values())
        assert e["placement_gap"] == pytest.approx(parts[T2I["HIS-P"]] - parts[T2I["HIS-S"]])
    chosen_e, chosen_t = choose_sites([acidic_on])[0], choose_sites([acidic_off])[0]
    assert chosen_e["binder_position"] != chosen_t["binder_position"]  # opposite preferences
    assert chosen_t is min(acidic_off, key=lambda x: (x["placement_gap"], x["binder_position"]))


def test_ties_break_by_canonical_position_and_mixed_centers_are_distinct():
    scans = [[{"binder_position": 3, "placement_gap": -1.}, {"binder_position": 1, "placement_gap": -1.}],
             [{"binder_position": 1, "placement_gap": -5.}, {"binder_position": 2, "placement_gap": 0.}]]
    first, second = choose_sites(scans)
    assert first["binder_position"] == 1  # tie -> lower canonical position
    assert second["binder_position"] == 2  # best site already used -> next distinct site
    with pytest.raises(ValueError, match="distinct"):
        choose_sites([[{"binder_position": 1, "placement_gap": 0.}], [{"binder_position": 1, "placement_gap": 0.}]])


def plan_inputs(family, profile_id, chains=("A",)):
    sites = [{"binder_position": i, "native_res_id": i + 1, "context_position": 10 + i, "placement_gap": -1.}
             for i in range(len(family.split("+")))]
    return dict(profile=profiles.profile(profile_id), family=family, context={"encoded_context_id": digest("ctx")},
                potts_table_hash=digest("tables"), scans=[[s] for s in sites], sites=sites,
                pins=[{"position": 10}], designable_context=[12, 13], designable_binder=[2, 3], cap=20,
                allowed=[0, 1, 2], pinned_assignment=[0] * 4, normalization={"sdH": 1., "sdSel": 1.},
                criteria_template={"x": 1}, target_chains=chains)


HISTORICAL_KEYS = {"schema", "protocol_id", "context_hash", "potts_table_hash", "family", "placement_scan",
                   "chosen_site", "desired_direction", "experimental_pH_selectivity", "mechanism_hypothesis",
                   "center_tokens", "pins", "designable_context_positions", "designable_binder_positions",
                   "canonical_edit_cap", "allowed_token_indices", "pinned_assignment", "normalization",
                   "criteria_template", "arms"}


def test_acidic_on_single_center_plan_layout_is_historical_and_acidic_off_is_profile_bound():
    acidic_on = build_plan(**plan_inputs("H", profiles.ACIDIC_ON_PROFILE_ID))
    assert set(acidic_on) == HISTORICAL_KEYS
    assert acidic_on["protocol_id"] == "proton_v6_paired_block_v1"
    assert acidic_on["center_tokens"] == {"target": "HIS-P", "alternative": DEP_MAP["HIS-P"]}
    assert acidic_on["mechanism_hypothesis"] == "protonated_center_preference_in_fixed_complex_context"
    assert acidic_on["arms"] == paired_arms()
    assert profiles.plan_profile(acidic_on)["profile_id"] == profiles.ACIDIC_ON_PROFILE_ID
    acidic_off = build_plan(**plan_inputs("D", profiles.STRUCTURAL_OFF_PROFILE_ID, ("A", "B", "C")))
    assert acidic_off["solver_profile_sha256"] == profiles.FROZEN_SHA256[profiles.STRUCTURAL_OFF_PROFILE_ID]
    assert acidic_off["center_tokens"] == {"target": "ASP-D", "alternative": ["ASP-P"]}
    assert acidic_off["desired_direction"] == "low_pH_OFF" and acidic_off["target_chains"] == ["A", "B", "C"]
    assert profiles.plan_profile(acidic_off)["profile_id"] == profiles.STRUCTURAL_OFF_PROFILE_ID
    # A plan cannot claim acidic-OFF while carrying the acidic-ON tokens or direction.
    for tamper in ({"center_tokens": acidic_on["center_tokens"] | {"target": "ASP-P", "alternative": ["ASP-D"]}},
                   {"desired_direction": "low_pH_ON"}):
        with pytest.raises(ValueError):
            profiles.plan_profile({**acidic_off, **tamper})
    with pytest.raises(ValueError, match="direction"):
        profiles.plan_profile({**acidic_on, "desired_direction": "low_pH_OFF"})


def test_mixed_plan_centers_tokens_and_canonical_family_round_trip():
    acidic_off = build_plan(**plan_inputs("H+E", profiles.STRUCTURAL_OFF_PROFILE_ID, ("A", "B", "C")))
    assert acidic_off["stage"] == "B" and len(acidic_off["chosen_sites"]) == 2
    assert [c["target"] for c in acidic_off["center_tokens"]] == ["HIS-S", "GLU-D"]
    assert center_map(acidic_off) == {0: "H", 1: "E"}  # canonical letters are state independent
    assert profiles.plan_profile(acidic_off)["profile_id"] == profiles.STRUCTURAL_OFF_PROFILE_ID
    duplicate = copy.deepcopy(acidic_off)
    duplicate["chosen_sites"][1]["binder_position"] = 0
    with pytest.raises(ValueError, match="distinct"):
        center_map(duplicate)


def test_runner_request_fields_keep_acidic_on_shape_and_bind_acidic_off_profile():
    acidic_on = profiles.profile(profiles.ACIDIC_ON_PROFILE_ID)
    acidic_off = profiles.profile(profiles.STRUCTURAL_OFF_PROFILE_ID)
    assert profiles.request_fields(acidic_on, ["A"]) == {"target_chain": "A"}
    fields = profiles.request_fields(acidic_off, ["A", "B", "C"])
    assert fields["target_chains"] == ["A", "B", "C"] and fields["solver_profile"] == profiles.STRUCTURAL_OFF_PROFILE_ID
    value, chains = profiles.request_profile({"binder_chain": "D", **fields})
    assert value["profile_id"] == profiles.STRUCTURAL_OFF_PROFILE_ID and chains == ("A", "B", "C")
    assert profiles.request_profile({"binder_chain": "B", "target_chain": "A"})[0]["profile_id"] == profiles.ACIDIC_ON_PROFILE_ID
    with pytest.raises(ValueError, match="must name"):
        profiles.request_profile({"binder_chain": "D", "target_chains": ["A", "B", "C"]})
    with pytest.raises(ValueError, match="exactly one"):
        profiles.request_profile({"binder_chain": "D", "target_chain": "A", **fields})
    with pytest.raises(ValueError, match="distinct"):
        profiles.request_profile({"binder_chain": "A", **fields})
    with pytest.raises(ValueError, match="mismatch"):
        profiles.request_profile({"binder_chain": "D", **fields, "solver_profile": profiles.ACIDIC_ON_PROFILE_ID})


def test_controller_guard_requires_matching_profile():
    with pytest.raises(ValueError, match="explicit mapping"):
        profiles.require_controller_profile("canonical_af2_target_aligned", None)
    assert profiles.require_controller_profile("canonical_af2_target_aligned", {"limits": {}})["profile_id"] == profiles.ACIDIC_ON_PROFILE_ID
