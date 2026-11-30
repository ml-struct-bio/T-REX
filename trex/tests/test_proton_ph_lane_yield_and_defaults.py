"""pH lane: yield to core, blinding/calibration defaults, His-first centers and ineligible reasons.

CPU-only fixtures; no GPU, predictor or LLM.
"""
import sys
import time
from pathlib import Path

import pytest

from trex.af2_observation import file_sha256

from trex.execution.tranches import ReservationRejected, TrancheLedger, _budget_view, _check_budget, _ph_usage
from trex.identity import digest
from trex.tests.fixtures.campaign_control import campaign  # noqa: F401 - pytest fixture
from trex.tests.fixtures.proton_admission import paired_launch, ph_ledger
from trex.tests.fixtures.sequence_tranches import reserve
from trex.tests.fixtures.tranche_controller import bridge  # noqa: F401 - pytest fixture


# ------------------------------------------------------------------ yield_to_core

def _accounting(ledger):
    """The commitment invariant holds and the ledger's own totals agree with it."""
    state = ledger.read()
    _check_budget(state)
    summary = ledger.summary()
    return state, summary


def test_core_work_refused_only_by_the_unused_ph_reservation_takes_it(tmp_path):
    """Total 10, pH 1 (unused). A 9.5 native + 16 x 2 x .01 L core launch (9.82) is refused while the
    unused pH GPU-h is protected and fits once it is returned: the reservation yields."""
    ledger = ph_ledger(tmp_path)
    reserve(ledger, "core", native_cap_gpu_h=9.5)
    state, summary = _accounting(ledger)
    release = state["ph_reservation_release"]
    assert release["reason"] == "yield_to_core" and release["request_id"] == "ph_release:yield_to_core"
    assert release["released_unused_gpu_h"] == pytest.approx(1.) and release["committed_or_spent_gpu_h"] == 0
    evidence = release["yield_to_core"]
    assert release["evidence_sha256"] == digest(evidence)
    assert evidence["transaction"] == "reserve_wave" and "ceiling" in evidence["refusal"]
    assert evidence["protected_ph_gpu_h"] == pytest.approx(1.)
    assert evidence["real_without_protected_gpu_h"] == pytest.approx(9.82)
    assert "core" in state["batches"]
    assert summary["reserved_gpu_h"] == pytest.approx(9.82) and _budget_view(state)["real"] == pytest.approx(9.82)
    assert summary["ph_reservation_release"]["reason"] == "yield_to_core"


def test_yields_once_and_later_refusals_are_ordinary(tmp_path):
    ledger = ph_ledger(tmp_path)
    reserve(ledger, "core", native_cap_gpu_h=9.5)
    first = ledger.read()["ph_reservation_release"]
    with pytest.raises(ReservationRejected, match="ceiling"):
        reserve(ledger, "more", native_cap_gpu_h=.01)  # .01 + .32 > the .18 left
    assert ledger.read()["ph_reservation_release"] == first


def test_no_yield_while_the_ceiling_is_not_binding(tmp_path):
    ledger = ph_ledger(tmp_path)
    reserve(ledger, "core", native_cap_gpu_h=8.)  # 8.32 + 1 protected <= 10
    state, _ = _accounting(ledger)
    assert state.get("ph_reservation_release") is None and _budget_view(state)["protected"] == pytest.approx(1.)


def test_no_yield_when_the_work_does_not_fit_even_without_the_reservation(tmp_path):
    ledger = ph_ledger(tmp_path)
    before = ledger.read()
    with pytest.raises(ReservationRejected, match="ceiling"):
        reserve(ledger, "core", native_cap_gpu_h=9.9)  # 10.22 > 10 with or without the pH reservation
    assert ledger.read() == before


def test_ph_work_never_takes_the_reservation_back_through_the_yield(tmp_path):
    """A wave that adds pH-lane commitment is refused, even when its core member alone
    would fit after a return: a paired block is never admitted in the transaction that returns it."""
    ledger = ph_ledger(tmp_path)
    before = ledger.read()
    group = digest("mixed")
    from trex.proton.contracts import arm_key, paired_arms
    contract = {"comparison_group_id": group, "design_keys": [arm_key(group, a) for a in paired_arms()],
                "cpu_cap_core_h": .4, "stage": "A", "family": "H", "origin_parent_key": digest(["parent", "x"])}
    launches = [{"candidate_id": "core", "native_cap_gpu_h": 9.4, "lease_expires_at": time.time() + 600},
                {"candidate_id": "ph", "native_cap_gpu_h": .1, "lease_expires_at": time.time() + 600,
                 "paired_contract": contract}]
    with pytest.raises(ReservationRejected, match="ceiling"):
        ledger.reserve_wave(request_id="mixed", launches=launches)
    assert ledger.read() == before


def test_committed_ph_work_keeps_its_accounting_and_no_paired_block_starts_after(tmp_path):
    """An in-flight paired block stays committed (usage unchanged); only the unused part returns.
    Afterwards no new paired block and no pH preparation are admitted."""
    ledger = ph_ledger(tmp_path)
    paired_launch(ledger, "pilot")
    usage = _ph_usage(ledger.read())
    assert usage["gpu_h"] == pytest.approx(.1 + 8 * 2 * .01)
    reserve(ledger, "core", native_cap_gpu_h=9.)  # 9.32 + .26 pH + .74 protected > 10; fits without .74
    state, summary = _accounting(ledger)
    release = state["ph_reservation_release"]
    assert release["reason"] == "yield_to_core"
    assert release["released_unused_gpu_h"] == pytest.approx(1. - usage["gpu_h"])
    assert release["committed_or_spent_gpu_h"] == pytest.approx(usage["gpu_h"])
    assert _ph_usage(state) == usage and summary["ph_spent_plus_committed"] == usage
    assert state["batches"]["pilot"]["dispatch_state"] == "reserved"  # committed: it still drains
    assert _budget_view(state)["real"] == pytest.approx(usage["gpu_h"] + 9.32)
    with pytest.raises(ValueError, match="pH reservation already returned \\(yield_to_core\\)"):
        paired_launch(ledger, "late")
    with pytest.raises(ValueError, match="pH reservation already returned"):
        ledger.reserve_ph_auxiliary(charge_id="center_preparation:x", kind="center_preparation", job_id="x",
                                    gpu_h=0., cpu_core_h=.1, receipt_sha256=digest("x"), basis="fixture")
    assert "late" not in ledger.read()["batches"]


def test_supervisor_launch_refused_only_by_the_reservation_commits(campaign, monkeypatch):
    """The structural per-launch check (control_actions, campaign decision rules): the launch commits with the yield
    instead of a resource_ceiling rejection; a smaller launch earlier never triggers it."""
    from trex import decision_rule_profiles
    from trex.execution.control_actions import apply_actions
    from trex.tests.fixtures.campaign_control import action, built, launch
    monkeypatch.setattr(decision_rule_profiles, "a5x_decision_rules", lambda: True)
    adapter, evidence = campaign
    adapter.ledger.configure_ph({"gpu_h": .5, "cpu_core_h": 8., "total_cpu_core_h": 16., "max_gpu_fraction": .1},
                                L_cpu_threads=4)
    view = _budget_view(adapter.ledger.read())
    _, candidate = built(evidence)
    budget = adapter.ledger.read()["total_gpu_h"] - view["real"] + .25  # needs half the unused pH reservation
    result = apply_actions(adapter, evidence.task_context, [action(evidence, candidate, budget=budget)],
                           [candidate], decision_id="yield", selected_launches=[launch(candidate)])
    assert list(result) == [candidate.candidate_id] and not result.rejected
    state = adapter.ledger.read()
    assert state["ph_reservation_release"]["reason"] == "yield_to_core"
    assert state["ph_reservation_release"]["yield_to_core"]["transaction"] == "scientific_decision"
    _check_budget(state)


# ------------------------------------------------------------------ blinding/calibration default

def _controller(tmp_path, monkeypatch, proton=None):
    from trex.tests.fixtures.proton_lane_failure_boundaries import build_trimer
    controller, _, _ = build_trimer(tmp_path, monkeypatch, proton=proton)
    return controller


@pytest.mark.parametrize("proton, blinded, calibrated", [
    ({}, False, False),
    ({"prospective_tau_blinding": True}, True, False),
    ({"tau_calibration": {"enabled": True}}, False, True),
    ({"prospective_tau_blinding": True, "tau_calibration": {"enabled": True}}, True, True)])
def test_a_new_modern_run_records_each_setting_off_unless_enabled(tmp_path, monkeypatch, proton, blinded,
                                                                     calibrated):
    """The structural profile does not turn blinding on, and calibration does not follow blinding;
    the controller records exactly what the campaign config enables."""
    from trex.proton import blinding
    from trex.proton.tau_calibration import panel_commitment_rule
    state = _controller(tmp_path, monkeypatch, proton).ledger.read()
    recorded = state["ph_tau_blinding"]["policy"]
    assert recorded["enabled"] is blinded and recorded["calibration_panel"]["enabled"] is calibrated
    assert recorded["source"] == ("config" if "prospective_tau_blinding" in proton else "default_off")
    assert recorded["defaults"] == blinding.DEFAULTS
    assert blinding.status_of(state) == ("blinded_pending_tau_freeze" if blinded else "disabled_by_policy")
    assert (panel_commitment_rule(state) is not None) is calibrated






def test_default_off_withholds_nothing_from_views(tmp_path, monkeypatch):
    """With the default (no blinding) no lambda>0 L is withheld: ``blinding.view`` and the context
    show the values, so no state hides them without a path back."""
    from trex.proton import blinding
    from trex.tests.fixtures import proton_prospective_tau_end_to_end as e2e
    c = e2e.Campaign(tmp_path, monkeypatch, proton_extra={})
    e2e.run_block(c, e2e.admit_parent(c))
    state = c.controller.ledger.read()
    current = blinding.view(state)
    assert blinding.status_of(state) == "disabled_by_policy" and not current["active"]
    assert current["obligations"] == set() and current["observations"] == set()
    assert current["totals"]["L_complete"] == 6  # the six lambda>0 arms completed and are visible
    assert blinding.context_view(state)["lambda_positive_results"]["values_withheld"] is False
    with pytest.raises(blinding.TauFreezeRefused, match="not active"):
        blinding.forfeit(c.controller.ledger, reason="nothing is withheld here at all", operator="op")


# ------------------------------------------------------------------ His-first centers

def test_his_first_key_orders_his_centers_first_and_keeps_every_family():
    from trex.proton.contracts import STAGE_A_FAMILIES, STAGE_B_FAMILIES, his_first
    families = ["D+E", "E", "H+E", "D", "H", "H+D"]
    assert sorted(families, key=his_first) == ["H", "H+D", "H+E", "D", "E", "D+E"]
    assert sorted(STAGE_A_FAMILIES + STAGE_B_FAMILIES, key=his_first)[-1] == "D+E"  # nothing dropped
    assert his_first("X") > his_first("D+E")  # an unknown family sorts last, never raises


def test_the_offered_center_plans_list_his_first(tmp_path, monkeypatch):
    """The registry lists plans by center_plan_id (a digest); the lane offered to the LLM (context
    proton_plans, the center_plan_id enum and the plan index) lists the His plan first."""
    from trex.execution import campaign_runtime
    from trex.proton import registry as reg
    from trex.tests.fixtures.proton_auto_admission import prepared
    from trex.tests.fixtures.proton_lane_failure_boundaries import admit_parents, build_trimer
    controller, target, binder = build_trimer(tmp_path, monkeypatch)
    [entry] = admit_parents(controller, target, binder, tmp_path, ["d0"])
    parent = reg.load_parent(controller, entry["registration_id"])
    for family in ("E", "D", "H"):
        reg.register_plan(controller, parent_id=parent["registration_id"], family=family,
                          prepared_root=prepared(controller, parent, tmp_path, family))
    controller.config["proton"].update(python=sys.executable, python_sha256=file_sha256(Path(sys.executable)))
    registry_order = [p["family"] for p in reg.registry_view(controller)["plans"]]
    assert sorted(registry_order) == ["D", "E", "H"] and registry_order[0] != "H"  # the fixture's digest order
    monkeypatch.setattr(campaign_runtime, "_root_map", lambda adapter: (None, "fixture"))
    lane = campaign_runtime.proton_lane(controller, controller.ledger.read())
    assert [p["family"] for p in lane["plans"]] == ["H", "D", "E"]
    assert {p["center_plan_id"] for p in lane["plans"]} == {p["center_plan_id"]
                                                             for p in reg.registry_view(controller)["plans"]}


# ------------------------------------------------------------------ ineligible reasons

def _ineligible_under_policy():
    """An archived rejection row for display-order checks, not a current admission-policy result."""
    from trex.proton.admission import STRICT_PARENT_POLICY
    return {'tier':'PH-P1', 'status':'ineligible', 'reasons':[
        'PH_P1_protocol_qualification_missing', 'full_target_geometry_not_resolved', STRICT_PARENT_POLICY]}


def test_the_decisive_tier_or_policy_reason_leads_an_ineligible_parent():
    from trex.proton.admission import INELIGIBLE_TIER, STRICT_PARENT_POLICY, decisive_first
    ruled = _ineligible_under_policy()
    assert ruled["tier"] == "PH-P1" and ruled["status"] == "ineligible"
    assert ruled["reasons"] == ["PH_P1_protocol_qualification_missing", "full_target_geometry_not_resolved",
                                STRICT_PARENT_POLICY]
    assert decisive_first(ruled["reasons"]) == [STRICT_PARENT_POLICY, "PH_P1_protocol_qualification_missing",
                                                "full_target_geometry_not_resolved"]
    # Several decisive reasons keep the classifier's order (tier, then policy); the rest follow.
    assert decisive_first(["detail", STRICT_PARENT_POLICY, INELIGIBLE_TIER]) == [STRICT_PARENT_POLICY,
                                                                                  INELIGIBLE_TIER, "detail"]


def test_an_ineligible_row_transmits_two_reasons_decisive_first(campaign, monkeypatch):
    from trex.tests.fixtures.selected_goals import unavailable_proton
    unavailable_proton(monkeypatch, campaign[0])
    """PH6a showed only the count on ineligible rows. The projected row now orders its reasons with the
    decisive one first (internal reasons[:4]) and the prompt row carries the first two; the full list
    stays in the admission receipt (parent_supply.admission_detail_ref) with reasons_total."""
    from trex.decision_context import prompt_view
    from trex.execution import campaign_runtime as runtime
    from trex.proton.admission import STRICT_PARENT_POLICY
    adapter, evidence = campaign
    adapter.config["proton"] = {"limits": {"gpu_h": 1.}, "L_cpu_threads": 4}
    target = runtime.project(adapter, evidence)["input_rows"][0]["ref"]
    ruled = _ineligible_under_policy()
    details = ["target_chain_multiset_representation_mismatch_unresolved"]
    real = runtime.proton_lane

    def lane(adapter, state, *, root_map=None):
        out = real(adapter, state, root_map=root_map)
        out["admission_receipt"] = {"snapshot_id": "d_b4", "entries": [
            {"canonical_evaluation_ref": target, "status": ruled["status"], "tier": ruled["tier"], "geometry": {"status": "unknown"},
             "admission": ruled, "details": details}]}
        return out
    monkeypatch.setattr(runtime, "proton_lane", lane)
    context = runtime.project(adapter, evidence)
    row = next(r for r in context["input_rows"] if r["ref"] == target)
    assert row["ph_admission"]["reasons"] == [STRICT_PARENT_POLICY, *ruled["reasons"][:2], *details]
    assert row["ph_admission"]["reasons_total"] == 4
    assert context["parent_supply"]["admission_detail_ref"]["local_id"] == "ph_admission:d_b4"
    shown = next(r for r in prompt_view(context)["input_rows"] if r["ref"] == target)
    assert shown["ph_admission"]["status"] == "ineligible"
    assert shown["ph_admission"]["reasons"] == [STRICT_PARENT_POLICY, "PH_P1_protocol_qualification_missing"]
    assert shown["ph_admission"]["reasons_total"] == 4


def test_other_statuses_keep_their_reason_order():
    from trex.decision_context import compact_row
    row = {"ref": {"archive_id": "a", "kind": "result", "local_id": "r", "row_sha256": digest("r")},
           "ph_admission": {"tier": "PH-P1", "status": "review_required", "geometry_review_status": "unknown",
                            "reasons": ["full_target_geometry_not_resolved", "x", "y"], "reasons_total": 3}}
    assert compact_row(row, "fixture")["ph_admission"]["reasons"] == ["full_target_geometry_not_resolved", "x"]
