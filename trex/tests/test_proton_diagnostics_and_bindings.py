"""Failure boundaries of pH-lane diagnostics, comparator reports, export isolation, solver-profile binding, single sources and blinding wiring."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex.af2_observation import file_sha256
from trex.identity import digest, molecule_key


# ------------------------------------------------------------------ acid-state diagnostic

def test_noncenter_acid_state_tokens_excludes_centers_and_reports_introduction():
    from trex.proton.plans import noncenter_acid_state_tokens
    value = noncenter_acid_state_tokens(["HIS-S", "HIS-P", "ASP-P", "GLU-D", "GLU-P", "HIS-P"],
                                        center_binder_positions=[0, 5], designable_binder_positions=[1, 2],
                                        pinned_tokens=["HIS-S", "HIS-S", "ASP-P", "GLU-D", "GLU-P", "HIS-P"],
                                        desired_direction="low_pH_OFF")
    assert [(p["binder_position"], p["token"]) for p in value["positions"]] == [(1, "HIS-P"), (2, "ASP-P"), (4, "GLU-P")]
    assert (value["count"], value["designable_count"], value["introduced_count"]) == (3, 2, 1)
    assert "OFF-state" in value["direction_relation"] and value["role"] == "diagnostic_not_a_gate_or_score"
    unknown = noncenter_acid_state_tokens(["HIS-P"], center_binder_positions=[], designable_binder_positions=[])
    assert unknown["introduced_count"] is None and unknown["positions"][0]["introduced_by_solver"] is None
    with pytest.raises(ValueError):
        noncenter_acid_state_tokens(["HIS-P"], center_binder_positions=[], designable_binder_positions=[],
                                    pinned_tokens=["HIS-P", "ALA"])


def test_paired_evidence_recomputes_the_receipt_diagnostic_and_reports_disagreement():
    from trex.execution.proton_evidence import _acid_state
    plan = {"chosen_site": {"binder_position": 0}, "family": "H", "designable_binder_positions": [2],
            "desired_direction": "low_pH_OFF"}
    native = {"token_sequence": ["HIS-S", "ALA", "GLU-P"]}
    assert _acid_state(native, plan, None)["count"] == 1
    assert _acid_state({}, plan, None) == {"status": "unavailable_no_token_sequence_in_receipt"}
    recorded = {**native, "noncenter_acid_state_tokens": {"positions": [{"binder_position": 1, "token": "HIS-P"}]}}
    value = _acid_state(recorded, plan, None)  # a diagnostic never makes the group unavailable
    assert value["status"] == "inconsistent_with_receipt_token_sequence" and value["count"] == 1


# ------------------------------------------------------------------ comparator report

# ------------------------------------------------------------------ per-group isolation

# ------------------------------------------------------------------ PH-P2 reads R_full

def r_record(tmp_path, *, molecule, input_ref, category="support", qualified=True, status="complete", name="r"):
    from trex.observations import protocols
    profile_id = "r_pose_heuristic_cr050_dockq023_v1"
    profile = protocols.r_pose_profile(profile_id)
    qualification = tmp_path / f"{name}_policy.json"
    qualification.write_text(json.dumps({"schema": "trex.r-pose-policy-qualification.v1", "r_pose_policy_id": profile_id,
                                         "profile_sha256": digest(profile),
                                         "status": "qualified" if qualified else "unqualified"}))
    receipt = tmp_path / f"{name}_receipt.json"
    receipt.write_text(json.dumps({"aggregate": {"category": category}, "pose_support": "design_consistent",
                                   "r_pose_policy_id": profile_id if qualified else None}))
    return {"kind": "complex_prediction", "protocol_id": "esmfold2_complex_prediction", "molecule_key": molecule, "input_ref": input_ref,
            "status": status, "receipt": {"path": str(receipt), "sha256": file_sha256(receipt)},
            "reserved_gpu_h": 0., "attempts": [], "barrier_contract": "advisory_non_blocking",
            "frozen_input": {"r_pose_policy": {"profile_id": profile_id, "qualification": {
                "path": str(qualification), "sha256": file_sha256(qualification)}}}}


def test_optional_r_and_legacy_ph_p2_flag_do_not_override_the_configured_parent_floor(tmp_path, monkeypatch):
    from trex.proton.registry import CampaignView, campaign_parent_entries
    from trex.tests.fixtures.proton_auto_admission import add_design, build, complete_L, review
    controller, target, binder = build(tmp_path, monkeypatch)
    add_design(controller, target, binder, tmp_path, "d0")
    _, obs = complete_L(controller, tmp_path, {"pLDDT": 82., "iPAE": .4, "binder_scRMSD": 3.0, "iptm": .72}, "d0")
    review(controller, tmp_path, obs["frozen_input"]["file_sha256"], "clear")
    record = r_record(tmp_path, molecule=obs["molecule_key"], input_ref=obs["source_ref"])
    controller.ledger._mutate("fixture_r", {}, lambda s: s.setdefault("advisory_observations", {}).update(r1=record))
    for enabled in (False, True):
        controller.config["proton"]["ph_p2_enabled"] = enabled
        [entry] = campaign_parent_entries(CampaignView.from_adapter(controller))
        assert entry["tier"] == "PH-P3" and entry["status"] == "ineligible"
        assert entry["admission"]["full_ecd_observation"] is None
        assert set(entry["admission"]["reasons"]) == {
            "parent_plddt_below_min", "parent_ipae_above_max", "parent_binder_ca_rmsd_not_below_max"}
    controller.config["proton"]["parent_criteria"] = {
        "plddt_min": 80., "ipae_max_A": 13., "binder_ca_rmsd_max_A": 3.5}
    controller.ledger._mutate("remove_optional_r", {}, lambda s: s["advisory_observations"].clear())
    [entry] = campaign_parent_entries(CampaignView.from_adapter(controller))
    assert entry["tier"] == "PH-configured" and entry["status"] == "admissible"
    assert entry["admission"]["canonical_strict"] is False
    assert entry["admission"]["full_ecd_observation"] is None


# ------------------------------------------------------------------ solver profile binding

def test_profile_bound_proton_receipt_must_bind_the_frozen_solver_profile(tmp_path):
    from trex.execution import campaign_runtime as runtime
    from trex.proton.profiles import ACIDIC_ON_PROFILE_ID, FROZEN_SHA256, STRUCTURAL_OFF_PROFILE_ID
    runtime_file = tmp_path / "runtime.bin"
    runtime_file.write_text("runtime")
    plugin = SimpleNamespace(availability="available", runtime_bucket_id="fixture", default_operator_id="proton",
                             default_lane_id="ph_paired_pilot", default_cost_class="diagnostic")

    def adapter(profile, solver):
        return SimpleNamespace(target_profile={"t": 1}, evaluator={"e": 1}, observation_profile=profile,
                               config={"mode": "campaign_production", "proton": {"solver_profile_sha256": solver}})

    def receipt(name, named):
        path = tmp_path / f"{name}.json"
        body = {"schema": "trex.method-qualification.v1", "method_family": runtime.PROTON_FAMILY,
                "target_profile_sha256": digest({"t": 1}), "evaluator_profile_sha256": digest({"e": 1}),
                "runtime_files": {str(runtime_file): file_sha256(runtime_file)}, "status": "qualified",
                "scope": "fixture", "native_parameters": {}, "output_bound_semantics": {}, "control_support": None}
        if named is not None:
            body["solver_profile_sha256"] = named
        path.write_text(json.dumps(body))
        return {"qualification_receipt": str(path), "qualification_sha256": file_sha256(path)}
    bound_profile = adapter("canonical_af2_binder_aligned", FROZEN_SHA256[STRUCTURAL_OFF_PROFILE_ID])
    unbound = runtime._proton_capability(bound_profile, {runtime.PROTON_FAMILY: plugin}, receipt("profile_unbound", None))
    assert unbound["unavailable_class"] == "configuration" and not unbound["executable"]
    assert unbound["unavailable_reason"].startswith("qualification_receipt_lacks_solver_profile_sha256")
    bound = runtime._proton_capability(bound_profile, {runtime.PROTON_FAMILY: plugin},
                                       receipt("profile_bound", FROZEN_SHA256[STRUCTURAL_OFF_PROFILE_ID]))
    assert bound["executable"]
    target_frame = adapter("canonical_af2_target_aligned", None)  # historical target-frame receipts carry no solver-profile binding
    assert runtime._proton_capability(target_frame, {runtime.PROTON_FAMILY: plugin}, receipt("target_frame", None))["executable"]
    assert FROZEN_SHA256[ACIDIC_ON_PROFILE_ID]


# ------------------------------------------------------------------ single sources

def test_one_generator_list_one_strict_predicate_one_preparation_charge_basis():
    from trex.campaign_profiles import CAMPAIGN_DE_NOVO_GENERATORS
    from trex.methods.resolve import CAMPAIGN_ALLOWLISTS
    from trex.proton import registry
    from trex.proton.preparation import charge_basis
    from trex.success_criteria import passes_strict_thresholds, is_strict_success
    assert registry.GENERATORS is CAMPAIGN_DE_NOVO_GENERATORS
    assert "rfd4_proteina" in registry.GENERATORS
    assert "boltzgen" not in CAMPAIGN_DE_NOVO_GENERATORS
    for allowlist in CAMPAIGN_ALLOWLISTS.values():
        assert CAMPAIGN_DE_NOVO_GENERATORS - {"rfd4_proteina"} <= allowlist
    assert not CAMPAIGN_DE_NOVO_GENERATORS & {"proteinmpnn_redesign", "proton_pottsmpnn_redesign",
                                              "structure_refilter", "esmfold2_full"}
    # The strict boundary (scRMSD exactly 1.5 is not strict) holds in every caller.
    from trex.proton.admission import classify_parent
    assert not passes_strict_thresholds(pLDDT=90., iPAE=7 / 31, binder_scRMSD=1.5)
    assert is_strict_success({"pLDDT": 90., "iPAE": 7 / 31, "binder_scRMSD": 1.4})
    common = {"campaign_denovo": True, "known_control": False, "sequence_mapping_valid": True, "target_unchanged": True,
              "complete_L": True, "same_L_profile": True, "files_verified": True, "geometry_status": "clear"}
    at_edge = classify_parent(metrics={"pLDDT": 90., "ipTM": .5, "scRMSD": 1.5, "iPAE": 7 / 31}, common=common,
                              qualification={})
    assert at_edge["tier"] == "PH-P3"
    # One preparation charge rule for the service and the operator script: CPU core-hours
    # outside the worker pool, 0 worker GPU-h.
    charge = charge_basis(360., 4)
    assert (charge["gpu_h"], charge["cpu_core_h"]) == pytest.approx((0., .4))
    assert charge["charge_basis"] == "cpu_core_h_outside_worker_pool"
    legacy = charge_basis(360., 4, basis="gpu_worker_wall_interval_legacy")  # reservations recorded on the legacy GPU wall basis
    assert (legacy["gpu_h"], legacy["cpu_core_h"]) == pytest.approx((.1, .4))
    script = (Path(__file__).resolve().parents[2] / "scripts" / "qualify_proton_pilot.py").read_text()
    assert "charge_basis(elapsed, 4)" in script and 'gpu_h=charge["gpu_h"]' in script
    with pytest.raises(ValueError):
        charge_basis(-1., 4)
    with pytest.raises(ValueError):
        charge_basis(1., 4, basis="other")


# ------------------------------------------------------------------ Stage B preparation

def test_mixed_center_preparation_has_no_prior_stage_or_tau_prerequisite(tmp_path, monkeypatch):
    from trex.execution import proton_evidence
    from trex.proton import preparation
    from trex.proton.registry import register_plan
    from trex.tests.fixtures.proton_auto_admission import admitted, build, add_design, complete_L, prepared, STRICT
    assert preparation.stage_b_mode({})["enabled"] is False  # no native runtime configured
    for obsolete in ("disabled", "llm", "controller_after_tau_freeze"):
        assert preparation.stage_b_mode({"proton": {"stage_b_preparation": obsolete}})["mode"] == "independent"
    controller, target, binder = build(tmp_path, monkeypatch)
    add_design(controller, target, binder, tmp_path, "d0")
    _, obs = complete_L(controller, tmp_path, STRICT, "d0")
    controller, parent = admitted((controller, target, binder, obs), tmp_path)
    def no_historical_gate(*args, **kwargs):
        pytest.fail("Independent preparation must not consult paired outcomes or tau")
    monkeypatch.setattr(proton_evidence, "_tau", no_historical_gate)
    monkeypatch.setattr(proton_evidence, "paired_evidence", no_historical_gate)
    first = preparation._select(controller, [], controller.ledger.read(), "rev")
    assert first["parent"]["origin_parent_key"] == parent["origin_parent_key"]
    assert set(first["families"]) == {"H", "D", "E", "H+D", "H+E", "D+E"}
    register_plan(controller, parent_id=parent["registration_id"], family="H",
                  prepared_root=prepared(controller, parent, tmp_path, "H"))
    chosen = preparation._select(controller, [], controller.ledger.read(), "rev")
    assert chosen["parent"]["origin_parent_key"] == parent["origin_parent_key"]
    assert set(chosen["families"]) == {"D", "E", "H+D", "H+E", "D+E"}


# ------------------------------------------------------------------ blinding wiring

def test_withheld_rows_never_reach_the_snapshot(campaign, monkeypatch):
    from dataclasses import replace
    from trex.execution import campaign_runtime as runtime
    from trex.proton import blinding
    adapter, evidence = campaign
    rows = [r["ref"]["local_id"] for r in evidence.task_context["input_rows"]]
    hidden = rows[0]
    monkeypatch.setattr(blinding, "withheld", lambda current, record: record.result_id == hidden)
    context = runtime.project(adapter, replace(evidence, task_context={}), slots=1)
    assert hidden not in [r["ref"]["local_id"] for r in context["input_rows"]]
    assert all(ref["local_id"] != hidden for ref in context["detail_refs"])


def test_blinding_counts_and_diagnostic_reach_both_roles_without_values(campaign):
    """Prompt surface: completion counts, withheld markers and the acid-state summary
    reach Planner and Supervisor identically; blinded arms carry no L values."""
    from dataclasses import replace
    from trex import planner, supervisor
    from trex.execution.campaign_runtime import ph_tau_view
    from trex.tests.fixtures.proton_tau_blinding import block_state, complete_all, configured
    from trex.tests.fixtures.proton_lane_integration import wp_d_group
    _, evidence = campaign
    ledger = configured()
    ledger._mutate("complete", {}, complete_all)
    group = wp_d_group()
    diagnostic = {"count": 1, "designable_count": 1, "introduced_count": 1,
                  "positions": [{"binder_position": 2, "token": "GLU-P", "designable": True,
                                 "introduced_by_solver": True}]}
    for arm in group["arms"]:
        arm["noncenter_acid_state_tokens"] = diagnostic
        if arm["lambda"] > 0:
            arm.update(canonical_evaluation_blinded=True, canonical_evaluation_metrics=None, canonical_evaluation_status="complete")
    group["blinding"] = {"status": "blinded_pending_tau_freeze", "lambda_positive_values_withheld": True,
                         "arms_withheld": 6}
    group["noncenter_acid_state_tokens"] = {"by_arm": [{"lambda": 0.3, "solver_seed": 0, "count": 1}]}
    context = dict(evidence.task_context)
    context["paired_proton_groups"] = [group]
    context["ph_tau"] = ph_tau_view(None, ledger.read(), [group])
    context["context_sha256"] = digest({k: v for k, v in context.items() if k != "context_sha256"})
    current = replace(evidence, task_context=context)
    views = [json.loads(planner.build_user_prompt(current, [], []))["task_context"],
             json.loads(supervisor.build_user_prompt(current, [], []))["task_context"]]
    assert views[0] == views[1]
    tau = views[0]["ph_tau"]
    assert tau["blinding_status"] == "blinded_pending_tau_freeze" and tau["lambda_positive_results"]["values_withheld"]
    assert tau["lambda_positive_results"]["totals"]["L_complete"] == 6 and "tau-freeze" in tau["operator_action"]
    [shown] = views[0]["paired_proton_groups"]["items"]
    assert shown["blinding"]["arms_withheld"] == 6 and shown["noncenter_acid_state_tokens"]["by_arm"]
    blinded = [a for a in shown["arms"] if a.get("canonical_evaluation_blinded")]
    assert len(blinded) == 6 and all(a["canonical_evaluation_metrics"] is None for a in blinded)
    assert all(a["noncenter_acid_state_tokens"] == diagnostic for a in shown["arms"])
    assert block_state()  # fixture reuse sanity


def test_calibration_repeats_are_charged_to_the_ph_lane_and_dispatched_first():
    from trex.execution.tranche_controller import TrancheController
    from trex.execution.tranches import _ph_usage
    from trex.proton.tau_calibration import ph_calibration_usage
    state = {"ph_limits": {"gpu_h": 1.}, "ph_L_cpu_threads": 4, "batches": {}, "rounds": {}, "obligations": {},
             "advisory_observations": {
                 "a": {"kind": "ph_calibration_L", "cost_lane": "ph", "reserved_gpu_h": .2,
                       "attempts": [{"charged_gpu_h": .05}]},
                 "b": {"kind": 'mouse_refold', "cost_lane": "core", "reserved_gpu_h": 9., "attempts": []}}}
    # Calibration share (reporting helper) and the ledger's pH usage count the repeat exactly once.
    assert ph_calibration_usage(state) == pytest.approx({"gpu_h": .25, "cpu_core_h": 1.})
    assert _ph_usage(state) == pytest.approx({"gpu_h": .25, "cpu_core_h": 1.})
    fake = SimpleNamespace(ledger=SimpleNamespace(_read_view=lambda: {"batches": {}}))
    calibration = SimpleNamespace(config_delta={"observation_id": "x", "kind": "ph_calibration_L"})
    mouse = SimpleNamespace(config_delta={"observation_id": "y", "kind": 'mouse_refold'})
    key = TrancheController.dispatch_order(fake, {"c": calibration, "m": mouse})
    assert key("c") == 0 and key("m") == 2


def test_af2_observation_backend_runs_the_frozen_evaluator_seed(tmp_path, monkeypatch):
    from trex.campaign.runtime import paths
    from trex.observations import backends
    from trex.tests.fixtures.tranche_controller import write_pdb
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", "canonical_af2_target_aligned")
    monkeypatch.setenv("TREX_AF2_PROTOCOL", "af2_refold")
    python = Path(sys.executable)
    monkeypatch.setattr(paths.RuntimePaths, "from_environment", classmethod(lambda cls, **kw: SimpleNamespace(
        complexa_python=python, community_models_root=tmp_path, af2_data_dir=tmp_path, repo_root=tmp_path)))
    pdb = tmp_path / "input.pdb"
    write_pdb(pdb)
    frozen = {"path": str(pdb), "file_sha256": file_sha256(pdb), "reference_path": str(pdb),
              "reference_sha256": file_sha256(pdb), "target_chains": ["A"], "binder_chain": "B",
              "axes_profile": "canonical_af2_target_aligned", "evaluator_seed": 2}
    candidate = SimpleNamespace(candidate_id="tranche_obs_x_a1", config_delta={
        "observation_id": "x", "attempt": 1, "kind": "ph_calibration_L", "protocol_id": "p", "frozen": frozen})
    context = SimpleNamespace(candidate=candidate, output_root=tmp_path / "out", gpu_id="0", campaign_seed=0,
                              parent_pdb=None)
    monkeypatch.setattr("trex.native.gpu.physical_gpu", lambda gpu: "0")
    command = backends.build_af2(context)
    assert command.argv[list(command.argv).index("--seed") + 1] == "2"
    launch = json.loads((tmp_path / "out" / "observation" / "observation_launch.json").read_text())
    assert launch["evaluator_seed"] == 2
    expected = json.loads((tmp_path / "out" / "observation" / "af2_expected_input.json").read_text())
    assert expected["seed"] == 2


from trex.tests.fixtures.campaign_control import campaign  # noqa: E402,F401
from trex.tests.fixtures.tranche_controller import bridge  # noqa: E402,F401
