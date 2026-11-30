from trex.decision_rule_profiles import a5x_decision_rules
from trex.tests.fixtures.archive_views import append_all
import copy
import time

import pytest

from trex.identity import digest
from trex.proton.admission import classify_parent
from trex.proton.contracts import paired_arms, arm_key
from trex.tests.fixtures.sequence_tranches import make_ledger, reserve, row, drain


from trex.tests.fixtures.proton_admission import COMMON, METRICS, QUAL, ph_ledger, paired_launch  # noqa: F401


def classify(metrics=None, common=None, **kw):
    return classify_parent(metrics=metrics or METRICS, common=common or COMMON, qualification=QUAL, **kw)


def test_parent_common_eligibility_never_overridden_by_strict():
    strict = {"pLDDT": 95., "ipTM": .5, "scRMSD": 1., "iPAE": .1}
    assert classify(strict)["tier"] == "PH-P0"  # ipTM is not a fourth strict axis
    for c in ({**COMMON, "known_control": True},
              {**COMMON, "target_unchanged": False}):
        assert classify(strict, c)["status"] == "blocked"
    assert classify(strict, {**COMMON, "geometry_status": "unknown"})["status"] == "admissible"
    assert classify({**strict, "ipTM": None})["status"] == "incomplete"
    assert classify({**METRICS, "iPAE": 1.01})["tier"] == "PH-P1"  # normalized PAE not probability


def test_parent_ph_p2_requires_explicit_enable_and_qualified_R():
    m = {**METRICS, "ipTM": .75, "scRMSD": 3.}
    assert classify(m)["tier"] == "PH-P3"
    assert classify(m, ph_p2_enabled=True)["tier"] == "PH-P3"
    support = {"qualified": True, "category": "support"}
    assert classify(m, full_ecd_observation=support)["tier"] == "PH-P3"
    assert classify(m, ph_p2_enabled=True, full_ecd_observation=support)["tier"] == "PH-P2"
    assert classify(m, ph_p2_enabled=True, full_ecd_observation={**support, "qualified": False})["tier"] == "PH-P3"
    for key in METRICS:
        with pytest.raises(ValueError, match="Nonfinite"):
            classify({**METRICS, key: float("nan")})
    with pytest.raises(ValueError, match="range"):
        classify({**METRICS, "pLDDT": 101})


def test_same_protein_different_pose_in_paired_block_measured_without_primary_replacement(tmp_path):
    ledger = ph_ledger(tmp_path)
    reserve(ledger, "core", native_max_outputs=1)
    core = row(ledger, 0)
    ledger.offer("core", rows=[core]); ledger.charge_generation("core", cumulative_gpu_h=.02, final=True, full_launch_evaluation=a5x_decision_rules())
    drain(ledger)
    original_primary = ledger.read()["claims"][core["molecule_key"]]
    c = paired_launch(ledger)
    # Eight hypotheses, two exact requests, one primary already measured in core.
    rows = [{**row(ledger, 0, ordinal=i, local_id=f"ph{i}", pose="alternative" if i % 2 else None),
             "design_key": key} for i, key in enumerate(c["design_keys"])]
    ledger.offer("ph", rows=rows)
    ledger.charge_generation("ph", cumulative_gpu_h=.03, cumulative_cpu_core_h=.12, final=True, full_launch_evaluation=a5x_decision_rules())
    state = ledger.read()
    assert len(state["obligations"]) == 2
    assert state["claims"][core["molecule_key"]] == original_primary
    extra = next(o for k, o in state["obligations"].items() if k != original_primary)
    assert extra["canonical_primary"] is False and extra["cost_lane"] == "ph"
    drain(ledger)
    summary = ledger.summary()
    assert summary["batches"]["ph"]["paired_canonical_evaluation_complete"]
    assert summary["batches"]["ph"]["unique_sequences"] == 1
    assert summary["ph_spent_plus_committed"]["gpu_h"] == pytest.approx(.035)
    assert summary["spent_gpu_h"] == pytest.approx(.06)


def test_paired_block_cannot_be_cut_or_repeated_and_missing_arms_not_hidden(tmp_path):
    ledger = ph_ledger(tmp_path)
    c = paired_launch(ledger)
    ledger.offer("ph", rows=[{**row(ledger, 0), "design_key": c["design_keys"][0]}])
    before = ledger.read()
    with pytest.raises(ValueError, match="multiple final"):
        ledger.offer("ph", rows=[{**row(ledger, 1), "design_key": c["design_keys"][0]}])
    assert ledger.read() == before
    ledger.charge_generation("ph", cumulative_gpu_h=.01, cumulative_cpu_core_h=.04, final=True, full_launch_evaluation=a5x_decision_rules())
    drain(ledger)
    assert len(ledger.summary()["batches"]["ph"]["paired_missing_design_keys"]) == 7
    assert not ledger.summary()["batches"]["ph"]["paired_canonical_evaluation_complete"]
    with pytest.raises(ValueError, match="no tranche tail"):
        ledger.evaluate_more("ph", request_id="bad-more")
    with pytest.raises(ValueError, match="already reserved"):
        paired_launch(ledger, name="duplicate", group=c["comparison_group_id"])


def test_paired_budget_atomic_rollback_auxiliary_cost_and_overrun(tmp_path):
    ledger = ph_ledger(tmp_path, lease_overrun_policy="operator_acknowledgement")
    before = ledger.read()
    with pytest.raises(ValueError, match="pH commitment"):
        paired_launch(ledger, native_cap_gpu_h=.9)  # .9 + 8*.01*2 > 1
    assert before == ledger.read()
    # A 9.5 core reservation would take the unused pH allocation (yield_to_core: it fits
    # once that is returned); 9.9 + .32 L does not fit either way, so the allocation stays protected.
    with pytest.raises(ValueError, match="ceiling"):
        reserve(ledger, "core", native_cap_gpu_h=9.9)
    c = paired_launch(ledger)
    ledger.charge_generation("ph", cumulative_gpu_h=.01, cumulative_cpu_core_h=.5, final=True, full_launch_evaluation=a5x_decision_rules())
    # Per-lease overrun state (no global latch); it blocks new generation until acknowledged.
    assert ledger.read()["resource_violation"] is None
    assert ledger.read()["lease_overruns"]["native_cpu:ph"]["reason"] == "Native CPU lease overrun: ph"
    assert "Native CPU lease overrun: ph" in ledger.barrier()["resource_violation"]
    assert ledger.summary()["ph_spent_plus_committed"]["cpu_core_h"] == .5
    ledger.charge_ph_auxiliary(charge_id="prep", gpu_h=.02, cpu_core_h=.1, receipt_sha256=digest("receipt"))
    ledger.charge_ph_auxiliary(charge_id="prep", gpu_h=.02, cpu_core_h=.1, receipt_sha256=digest("receipt"))
    assert ledger.summary()["spent_gpu_h"] == pytest.approx(.03)


def test_three_paired_blocks_all_24_distinct_endpoints_not_tranche_16(tmp_path):
    ledger = ph_ledger(tmp_path)
    for f in range(3):
        c = paired_launch(ledger, name=f"group{f}")
        ledger.offer(f"group{f}", rows=[{**row(ledger, f * 8 + i), "design_key": key}
                                      for i, key in enumerate(c["design_keys"])])
        ledger.charge_generation(f"group{f}", cumulative_gpu_h=.02, cumulative_cpu_core_h=.08, final=True, full_launch_evaluation=a5x_decision_rules())
        drain(ledger)
    assert len(ledger.read()["obligations"]) == 24
    assert all(b["paired_canonical_evaluation_complete"] for b in ledger.summary()["batches"].values())


def test_pilot_reservation_uses_attempt_caps_not_latency_forecast(tmp_path):
    from trex.proton.budget import pilot_budget_receipt
    ledger = ph_ledger(tmp_path)
    r = pilot_budget_receipt(ledger.read(), blocks=3, native_gpu_cap_h=.1, native_cpu_cap_core_h=.4)
    assert r["max_terminal_outputs"] == 24
    assert r["mandatory_L_commitment_gpu_h"] == pytest.approx(.48)
    assert r["admission_possible"] and not r["budget_grant"]
    r = pilot_budget_receipt(ledger.read(), blocks=4, native_gpu_cap_h=.1, native_cpu_cap_core_h=.4)
    assert not r["admission_possible"]  # whole groups reduced, no missing arms


@pytest.mark.parametrize("inadmissible", [False, True])
def test_extension_parser_preserves_duplicate_arms_reference_and_zero_estimated_cost(tmp_path, inadmissible):
    import json
    from pathlib import Path
    from trex.tests.fixtures.proton_contracts import output_fixture
    from trex.proton.adapter import parse_output, backend
    from trex.output_parsers import ParserContext
    from trex.af2_observation import file_sha256
    from trex.backend_extensions import validate_backend_adapter
    from types import SimpleNamespace
    if inadmissible:
        from trex.tests.fixtures.proton_multichain import trimer_outputs
        root, folder, _ = trimer_outputs(tmp_path, over_cap=True)
        paths = sorted(folder.glob("*/receipt.json"))
    else:
        root, paths = output_fixture(tmp_path)
    request = json.loads((root / "request.json").read_text())
    registration = tmp_path / "registered.json"
    registration.write_text(json.dumps({"admission": {"status": "admissible"},
        "frozen_parent": {"sha256": request["parent_sha256"]}, "origin_parent_key": digest("parent"), "root_ref": {"fixture": True}}))
    request.update(mode="paired_qualification", parent_registration=str(registration),
                   parent_registration_sha256=file_sha256(registration))
    (root / "request.json").write_text(json.dumps(request))
    for i, path in enumerate(paths):
        r = json.loads(path.read_text()); r["final_emission_ordinal"] = i
        path.write_text(json.dumps(r))
    ctx = SimpleNamespace(candidate_id="paired", parent_ids=["paired", "parent"], target_id="target",
        runtime_bucket_id="fixture", parent_pdb_path=request["parent_pdb"], tick_id="test")
    rows = parse_output(root, ctx)
    validate_backend_adapter(backend())
    assert len(rows) == len({r.result_id for r in rows}) == 8
    assert {r.bins["binder_sequence"] for r in rows} == ({"HDG"} if inadmissible else {"HA"})
    assert all(not {"sequence", "seq", "binder_sequence"} & r.artifacts.keys() for r in rows)
    assert all(file_sha256(Path(r.artifacts["proton_receipt"])) == r.artifacts["proton_receipt_sha256"] for r in rows)
    from trex.archive import Archive
    archive = Archive(root / "archive")
    append_all(archive, rows)
    assert list(Archive(archive.root).iter_records(type(rows[0]))) == rows
    assert all(r.gpu_h == 0 and not r.metrics and not hasattr(r, "panel_ready") for r in rows)
    if inadmissible:
        assert all(r.bins["proton_arm_status"] == "inadmissible" for r in rows)
        assert all(not {"pdb_path", "cif_path"} & r.artifacts.keys() for r in rows)
    else:
        assert all(r.artifacts["metric_reference_pdb"] == request["parent_pdb"] for r in rows)
    request["mode"] = "qualification_only"; (root / "request.json").write_text(json.dumps(request))
    with pytest.raises(ValueError, match="control smoke"):
        parse_output(root, ctx)


def test_ipae_is_recorded_but_never_a_ph_parent_gate():
    a = classify({**METRICS, "iPAE": None})
    assert a["tier"] == "PH-P1" and a["status"] == "admissible"
    assert a["strict_class"] == "unresolved_iPAE_missing"
    # Could be strict once iPAE is known: the tier is not guessed.
    maybe_strict = classify({"pLDDT": 95., "ipTM": .5, "scRMSD": 1., "iPAE": None})
    assert maybe_strict["tier"] is None and maybe_strict["status"] == "incomplete"
    assert "strict_class_unresolved_iPAE_missing" in maybe_strict["reasons"]
    with pytest.raises(ValueError, match="Nonfinite"):
        classify({**METRICS, "iPAE": float("nan")})


def test_unresolved_geometry_only_holds_numeric_tiers_and_clear_is_reviewed():
    weak = {"pLDDT": 70., "ipTM": .5, "scRMSD": 5., "iPAE": .5}
    a = classify(weak, {**COMMON, "geometry_status": "review_required"})
    assert a["tier"] == "PH-P3" and a["status"] == "ineligible"
    assert classify(METRICS, {**COMMON, "geometry_status": "clear"})["status"] == "admissible"
    held = classify(METRICS, {**COMMON, "geometry_status": "review_required"})
    assert held["status"] == "admissible" and held["tier"] == "PH-P1"


@pytest.mark.parametrize("profile,axis", [("canonical_af2_binder_aligned", "binder_cofold_self_aligned_CA_RMSD_A"),
                                          ("canonical_af2_target_aligned", "target_aligned_binder_CA_RMSD_A")])
def test_tier_records_profile_rmsd_axis_with_same_thresholds(profile, axis):
    a = classify(METRICS, observation_profile=profile)
    assert a["rmsd_axis"] == axis and a["iptm_scope"] == "aggregate_target_vs_binder"
    assert a["tier"] == "PH-P1"
    assert classify({**METRICS, "scRMSD": 2.5}, observation_profile=profile)["tier"] == "PH-P3"
    with pytest.raises(ValueError, match="observation profile"):
        classify(METRICS, observation_profile="mouse_L_v1")
