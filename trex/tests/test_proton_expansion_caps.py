"""§9.2 expansion gate, Stage A/B caps and the pilot-level budget receipt."""
import time

import pytest

from trex.identity import digest
from trex.proton.budget import pilot_level_budget_receipt, stage_admission
from trex.proton.contracts import arm_key, paired_arms
from trex.proton.registry import stage_cap_check
from trex.proton.retention import expansion_eligibility, structural_retention
from trex.tests.fixtures.proton_admission import ph_ledger

FROZEN = {"status": "frozen", "expansion_enabled": True, "tau": {"pLDDT": 2., "ipTM": .05, "scRMSD": .5}}
UNFROZEN = {"status": "tau_unfrozen", "expansion_enabled": False, "tau": None}
PARENT = {"pLDDT": 86., "ipTM": .84, "scRMSD": 2., "iPAE": .3}


def arm(**changes):
    value = {"design_key": digest("arm"), "lambda": .4, "molecule_key": digest("child"),
             "canonical_primary": True, "canonical_evaluation_metrics": {"pLDDT": 85., "ipTM": .83, "scRMSD": 2.2, "iPAE": None}}
    value.update(changes)
    return value


CONTRAST = {"status": "complete_comparison", "same_canonical_molecule": False}


def gate(a=None, **kw):
    values = dict(arm=a or arm(), parent_L=PARENT, parent_molecule_key=digest("parent"), tau_status=FROZEN,
                  child_geometry="clear", contrast=CONTRAST, pareto_nondominated=True)
    values.update(kw)
    return expansion_eligibility(**values)


def test_all_four_conditions_and_pareto_grant_eligibility_but_no_lease():
    out = gate()
    assert out["eligible"] and out["status"] == "eligible" and not out["lease_granted"]
    assert out["retention"]["iPAE_role"] == "recorded_not_gating"  # missing child iPAE is not a gate


@pytest.mark.parametrize("change,status,reason", [
    ({"tau_status": UNFROZEN}, "not_eligible", "tau_unfrozen_or_not_expansion_enabled"),
    ({"child_geometry": "blocked"}, "blocked", "new_confirmed_full_target_geometry_failure"),
    ({"child_geometry": "unresolved"}, "review_required", "child_geometry_unresolved_requires_review"),
    ({"pareto_nondominated": False}, "not_eligible", "not_on_within_group_pareto_front"),
    ({"contrast": {"status": "incomplete", "same_canonical_molecule": None}}, "incomplete",
     "matched_lambda0_comparison_incomplete"),
    ({"contrast": {"status": "complete_comparison", "same_canonical_molecule": True}}, "not_eligible",
     "canonical_duplicate_of_parent_or_lambda0"),
])
def test_each_condition_blocks_expansion(change, status, reason):
    out = gate(**change)
    assert not out["eligible"] and out["status"] == status and reason in out["reasons"]


def test_nonstrict_to_nonstrict_collapse_and_floor_and_lambda0():
    # Same nonstrict class, absolute floor passes, but deterioration exceeds frozen tau.
    collapsed = gate(arm(canonical_evaluation_metrics={"pLDDT": 80.5, "ipTM": .71, "scRMSD": 3.4, "iPAE": .9}))
    assert "relative_deterioration_beyond_frozen_tau" in collapsed["reasons"] and not collapsed["eligible"]
    floor = gate(arm(canonical_evaluation_metrics={"pLDDT": 79., "ipTM": .9, "scRMSD": 1., "iPAE": .1}))
    assert "absolute_floor_failed" in floor["reasons"]
    assert gate(arm(canonical_evaluation_metrics=None))["status"] == "incomplete"
    assert gate(arm(**{"lambda": 0}))["status"] == "matched_control_not_expansion_candidate"
    assert gate(arm(molecule_key=digest("parent")))["reasons"] == ["canonical_duplicate_of_parent_or_lambda0"]
    # Observing a deterioration at lambda0 never widens tau automatically.
    assert structural_retention(PARENT, {**PARENT, "pLDDT": 83.}, tau=FROZEN["tau"])["status"] == "relative_deterioration"


def plans(parents, families=("H", "D", "E")):
    return [{"origin_parent_key": f"p{i}", "family": f, "stage": "A"} for i in range(parents) for f in families]


def test_plan_registration_has_no_parent_family_or_output_quota():
    registered = plans(4)
    assert stage_cap_check(registered[:-1], parent_key="p3", family="E")["allowed"]
    fifth = stage_cap_check(registered, parent_key="p4", family="H")
    assert fifth["allowed"] and fifth["reasons"] == []
    again = stage_cap_check(plans(1, ("H",)), parent_key="p0", family="H")
    assert again["allowed"]
    assert stage_cap_check(plans(2), parent_key="p2", family="H")["allowed"]  # fewer parents is fine


def test_mixed_plans_need_no_prior_stage_or_cumulative_output_cap():
    assert stage_cap_check(plans(1), parent_key="p9", family="H+D")["allowed"]
    full = plans(4) + [{"origin_parent_key": f"p{i}", "family": f, "stage": "B"}
                       for i in range(4) for f in ("H+D", "H+E", "D+E")]
    assert len(full) * 8 == 192
    assert stage_cap_check(full, parent_key="p0", family="H+D")["allowed"]
    assert stage_cap_check(full[:-1], parent_key="p3", family="D+E")["allowed"]


def test_stage_admission_counts_ledger_blocks_conservatively(tmp_path):
    ledger = ph_ledger(tmp_path)
    launches = []
    for i in range(4):
        group = digest(f"g{i}")
        contract = {"comparison_group_id": group, "design_keys": [arm_key(group, a) for a in paired_arms()],
                    "cpu_cap_core_h": .04, "stage": "A", "family": "H", "origin_parent_key": f"p{i}"}
        launches.append({"candidate_id": f"c{i}", "native_cap_gpu_h": .01,
                         "lease_expires_at": time.time() + 600, "paired_contract": contract})
    ledger.reserve_wave(request_id="wave", launches=launches)
    state = ledger.read()
    assert stage_admission(state, {"origin_parent_key": "p4", "family": "H"})["allowed"]
    assert stage_admission(state, {"origin_parent_key": "p0", "family": "D"})["allowed"]
    assert not stage_admission(state, {"comparison_group_id": "x"})["allowed"]


def test_pilot_level_receipt_formula_reduces_blocks_not_arms(tmp_path):
    ledger = ph_ledger(tmp_path)  # pH 1 GPU-h of 10 (10%), L cap .01 GPU-h, 2 attempts
    r = pilot_level_budget_receipt(ledger.read(), parents=2, native_gpu_cap_h_per_block=.05,
                                   native_cpu_cap_core_h_per_block=.2, calibration_gpu_h=.1, R_gpu_h=.05)
    assert r["planned_blocks"] == 6 and r["parent_shortfall"] == 2 and r["distinct_L_keys_upper_bound"] == 48
    assert r["mandatory_L_commitment_gpu_h"] == pytest.approx(48 * .01 * 2)
    assert r["required_gpu_h"] == pytest.approx(6 * (.05 + .16) + .15)
    assert r["ph_fraction_within_contract"] and r["arms_dropped"] == 0
    assert r["admissible_blocks"] == 4 and r["blocks_reduced_by"] == 2 and not r["admission_possible"]
    ok = pilot_level_budget_receipt(ledger.read(), parents=1, native_gpu_cap_h_per_block=.05,
                                    native_cpu_cap_core_h_per_block=.2)
    assert ok["admission_possible"] and ok["admissible_blocks"] == ok["planned_blocks"] == 3
    capped = pilot_level_budget_receipt(ledger.read(), parents=9, native_gpu_cap_h_per_block=.001,
                                        native_cpu_cap_core_h_per_block=.001)
    assert capped["parents_planned"] == 4 and capped["planned_blocks"] == 12  # <= 96 outputs


def test_pilot_level_receipt_rejects_reservation_above_ten_percent(tmp_path):
    from trex.tests.fixtures.sequence_tranches import make_ledger
    state = make_ledger(tmp_path).read()
    # Pure receipt input: a pH reservation of 20% of the worker GPU budget.
    state.update(ph_limits={"gpu_h": 2., "cpu_core_h": 8., "total_cpu_core_h": 16., "max_gpu_fraction": .2},
                 ph_L_cpu_threads=4)
    r = pilot_level_budget_receipt(state, parents=1, native_gpu_cap_h_per_block=.01,
                                   native_cpu_cap_core_h_per_block=.01)
    assert not r["ph_fraction_within_contract"] and r["admissible_blocks"] == 0 and not r["admission_possible"]
