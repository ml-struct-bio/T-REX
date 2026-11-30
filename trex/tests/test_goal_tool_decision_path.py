"""Minimal goals leave tool choice to validated proposals, with real CPU admission.

Synthetic parent/center-preparation artifacts stand in for native computation. No
provider, native solver, structure predictor or subprocess runs in these tests.
"""
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

from trex import campaign_contract
from trex.af2_observation import file_sha256
from trex.archive import Archive
from trex.execution.tranche_controller import TrancheController
from trex.evaluation_policy import resolve
from trex.campaign_objective import secondary_goals
from trex.identity import digest
from trex.proton import adapter, cache, registry
from trex.proton.contracts import request_arms
from trex.proton.plans import build_plan
from trex.proton.profiles import official_profile, profile_digest
from trex.schemas import ActionCandidate, HypothesisCard
from trex.tests.fixtures.proton_auto_admission import STRICT, add_design, build, complete_L


FAMILY = "proton_pottsmpnn_redesign"


@pytest.fixture
def admitted_official_plan(tmp_path, monkeypatch):
    cache.clear()
    source, target, binder = build(tmp_path, monkeypatch)
    profile = official_profile("low_pH_OFF")
    config = deepcopy(source.config)
    config["observation_profile"] = "canonical_af2_binder_aligned"
    config["resolved_evaluation_policy"] = resolve(config["observation_profile"]).document()
    config["proton"].update(
        solver_profile=profile, solver_profile_id=profile["profile_id"],
        solver_profile_sha256=profile_digest(profile), python=sys.executable,
        python_sha256=file_sha256(Path(sys.executable)))
    # Reuse synthetic geometry, not a historical observation/profile binding.
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", "canonical_af2_binder_aligned")
    controller = TrancheController(Archive(tmp_path / "official-archive"),
        target=source.target, target_pdb=source.target_pdb, config=config)
    controller.ledger.qualify_evaluator(receipt_sha256=digest("fixture"), healthy=True)
    add_design(controller, target, binder, tmp_path, "d0")
    complete_L(controller, tmp_path, STRICT, "d0")
    entry, = registry.admit_campaign_parents(controller)["entries"]
    assert entry["status"] == "admissible"
    parent = registry.load_parent(controller, entry["registration_id"])
    assert parent["admission"]["parent_criteria"] == {
        "plddt_min": 90., "ipae_max_A": 7., "binder_ca_rmsd_max_A": 1.5}

    # Only the expensive native preparation is represented by synthetic files.
    # The registry, exact parent/hash checks, candidate and controller are real.
    root = tmp_path / "prepared"
    family = "H+D+E"
    native = root / family
    native.mkdir(parents=True)
    manifest = root / "runtime_manifest.json"
    manifest.write_text(json.dumps({"schema": "trex.proton-runtime.v1"}))
    encoded = root / "encoded_context.npz"
    encoded.write_bytes(b"synthetic encoded table fixture; not solver input")
    context_id = digest("synthetic-prepared-context")
    (root / "context.json").write_text(json.dumps({
        "encoded_context_id": context_id,
        "encoded_context_sha256": file_sha256(encoded),
        "parent_sha256": parent["frozen_parent"]["sha256"],
        "adapter_source_hashes": registry.current_source_hashes()}))
    (root / "request.json").write_text(json.dumps({
        "mode": "prepare_centers", "parent_registration_sha256": parent["sha256"],
        "parent_sha256": parent["frozen_parent"]["sha256"],
        "runtime_manifest": str(manifest), "runtime_manifest_sha256": file_sha256(manifest),
        "cpu_threads": 4}))
    (root / "run_result.json").write_text(json.dumps({"status": "prepared"}))
    sites = [{"binder_position": i, "native_res_id": i + 1,
              "context_position": 6 + i, "placement_gap": -1.} for i in range(3)]
    plan = build_plan(profile, family=family, context={"encoded_context_id": context_id},
        potts_table_hash=digest("synthetic-tables"), scans=[[site] for site in sites],
        sites=sites, pins=[], designable_context=[], designable_binder=[], cap=None,
        allowed=[0], pinned_assignment=[0] * 9, normalization={"sdH": 1., "sdSel": 1.},
        criteria_template={}, target_chains=parent["chain_map"]["target_chains"])
    plan["comparison_group_id"] = digest(plan)
    (native / "center_plan.json").write_text(json.dumps(plan))
    (native / "pinned_baseline.json").write_text(json.dumps({"kind": "counterfactual_pinned_baseline"}))
    registered = registry.register_plan(controller, parent_id=parent["registration_id"],
                                        prepared_root=root, family=family)
    view_plan, = registry.registry_view(controller)["plans"]
    cap = {"executable": True, "requires_parent_pdb": True,
        "operator_id": "proton_independent_v1", "lane_id": "campaign",
        "runtime_bucket_id": "proton_v6_cpu_v1", "native_parameters": {
            "center_plan_id": {"enum": [registered["center_plan_id"]]},
            "max_outputs": {"type": "integer", "minimum": 1, "maximum": 2**31},
            "solver_seed": {"type": "integer", "minimum": 0, "maximum": 2**31 - 1},
            "combined_lambda": {"minimum": 0., "maximum": 1.}}}
    yield controller, parent, registered, view_plan, cap, profile
    cache.clear()


def _candidate(data, goal_id="acidic_release", *, available=True, extra=None):
    controller, parent, plan, view_plan, cap, _profile = data
    goals = [{"id": goal_id, "description": "Retain binding near neutral pH and seek weaker binding in acidic conditions."}]
    assert secondary_goals({"objectives": {"secondary_goals": goals}}) == goals
    params = {"center_plan_id": plan["center_plan_id"], **(extra or {})}
    proposal = {"method_family": FAMILY, "config_delta": params,
                "execution_parent_ref": parent["local_ref"]}
    hypothesis = HypothesisCard("hypothesis-proton", 1,
        "Compare an admitted parent using its prepared His-containing center plan.", [],
        proposals=[proposal], intent="mechanism_test", comparison_refs=[{"ref": parent["local_ref"]}])
    capability = {**deepcopy(cap), "executable": available}
    context = {"archive_id": controller.origin, "snapshot_id": "synthetic-evidence-snapshot",
        "goal": {"secondary_goals": goals}, "capabilities": {FAMILY: capability},
        "proton_plans": [view_plan], "observation_protocols": {}}
    row = {"ref": parent["local_ref"], "frozen_parent": parent["frozen_parent"]}
    return campaign_contract._build_family(hypothesis, FAMILY, context, SimpleNamespace(tick_id=1),
        {digest(parent["local_ref"]): row}, row, parent["local_ref"], ActionCandidate,
        proposal=proposal)


@pytest.mark.parametrize("goal_id", ["acidic_release", "operator_named_endpoint"])
def test_minimal_goal_allows_selected_official_plan_through_real_cpu_guard(admitted_official_plan, tmp_path, goal_id):
    data = admitted_official_plan
    controller, parent, _plan, _view, _cap, profile = data
    candidate = _candidate(data, goal_id)
    authority = candidate.intent_contract["proton_execution"]
    assert authority == registry.execution_contract(controller, candidate)
    request = authority["request"]
    assert request["solver_profile_payload"] == profile
    assert profile["center_compositions"] == [["H", "D", "E"]]
    assert profile["criteria"]["max_mutations"] == 20
    assert list(request_arms(request)) == [
        {"lambda": .3, "solver_seed": 0}, {"lambda": .3, "solver_seed": 1}]
    candidate.config_delta["resource_lease"] = {
        "max_worker_gpu_h": .05, "lease_expires_at": time.time() + 600}
    controller.reserve_candidates([candidate], request_id="minimal-goal-proton")
    state = controller.ledger.read()
    batch = state["batches"][candidate.candidate_id]
    assert batch["native_resource"] == "cpu" and batch["native_cpu_threads"] == 4
    assert batch["cap_gpu_h"] == batch["charged_gpu_h"] == 0.
    assert state["rounds"][batch["round_ids"][0]]["quota"] == 2
    commands = []

    def capture_native_command():
        commands.append(adapter.build_command(SimpleNamespace(candidate=candidate,
            parent_pdb=Path(parent["frozen_parent"]["path"]), output_root=tmp_path / "worker")))
        return None  # Deliberately do not start the native process.

    assert controller.guarded_dispatch(candidate, capture_native_command) is None
    command, = commands
    assert command.env["CUDA_VISIBLE_DEVICES"] == ""
    assert command.env["OMP_NUM_THREADS"] == "4"
    request_path = Path(command.argv[command.argv.index("--request") + 1])
    assert json.loads(request_path.read_text()) == request
    assert controller.ledger.read()["batches"][candidate.candidate_id]["dispatch_state"] == "released_unstarted"


def test_goal_description_cannot_override_unavailable_capability(admitted_official_plan):
    with pytest.raises(campaign_contract._Rejected, match="not a currently executable capability"):
        _candidate(admitted_official_plan, available=False)


def test_his_strategy_cannot_inject_unexposed_site_parameters(admitted_official_plan):
    with pytest.raises(campaign_contract._Rejected) as caught:
        _candidate(admitted_official_plan, extra={"histidine_positions": [1, 2]})
    assert caught.value.code == "native_parameter_invalid"
