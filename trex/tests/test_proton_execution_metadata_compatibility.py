"""Old Proton authorities keep their integrity while new work stores one native request.

Real registry/controller wiring with synthetic structures and registered plans;
no native inference, provider request or process launch is performed.
"""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

from trex.af2_observation import file_sha256
from trex.archive import Archive, _reconstruct
from trex.identity import digest
from trex.native.errors import PermanentDispatchSkip
from trex.proton import adapter as proton_adapter
from trex.proton import cache, registry
from trex.proton.contracts import request_arms
from trex.proton.profiles import ACIDIC_ON_PROFILE_ID, STRUCTURAL_OFF_PROFILE_ID
from trex.schemas import ActionCandidate, to_jsonable
from trex.tests.fixtures.proton_auto_admission import (
    STRICT, add_design, admitted, build, complete_L, prepared,
)


CORE = {"request", "python", "parent_ref", "origin_parent_key", "comparison_group_id"}
REMOVED = {"root_ref", "stage", "family", "solver_profile_id"}


@pytest.fixture(params=[False, True], ids=["recorded-target-frame-six", "recorded-structural-nine"])
def registered(request, tmp_path, monkeypatch):
    """Create both real historical producer forms, under the current source revision."""
    cache.clear()
    modern = request.param
    controller, target, binder = build(tmp_path, monkeypatch, modern=modern)
    add_design(controller, target, binder, tmp_path, "d0")
    _, observation = complete_L(controller, tmp_path, STRICT, "d0")
    controller, parent = admitted((controller, target, binder, observation), tmp_path)
    profile_id = STRUCTURAL_OFF_PROFILE_ID if modern else ACIDIC_ON_PROFILE_ID
    plan = registry.register_plan(controller, parent_id=parent["registration_id"], family="H",
        prepared_root=prepared(controller, parent, tmp_path, "H", profile_id=profile_id,
                               chains=tuple(parent["chain_map"]["target_chains"])))
    controller.config["proton"].update(python=sys.executable,
        python_sha256=file_sha256(Path(sys.executable)))
    candidate = ActionCandidate("fresh-proton", [], parent["local_ref"]["local_id"],
        "proton_pottsmpnn_redesign", {"center_plan_id": plan["center_plan_id"],
            "combined_lambda": .7, "solver_seed": 19, "max_outputs": 3,
            "resource_lease": {"max_worker_gpu_h": .05, "lease_expires_at": time.time() + 600}})
    authority = registry.execution_contract(controller, candidate)
    assert set(authority) == CORE
    candidate = replace(candidate, intent_contract={"proton_execution": authority})
    # Recreate the documented old wire fields from the registered facts, never
    # from arbitrary values returned by the new compatibility reader.
    historical = {**deepcopy(authority), "root_ref": deepcopy(parent["root_ref"])}
    if modern:
        historical.update(stage="A", family="H", solver_profile_id=STRUCTURAL_OFF_PROFILE_ID)
    assert len(historical) == (9 if modern else 6)
    old = replace(candidate, candidate_id="recorded-proton",
                  intent_contract={"proton_execution": historical})
    yield SimpleNamespace(controller=controller, parent=parent, plan=plan, candidate=candidate,
                          old=old, modern=modern, root=tmp_path)
    cache.clear()


def test_current_and_historical_reconstruction_preserve_exact_request_and_native_selection(registered):
    data = registered
    before = [to_jsonable(candidate) for candidate in (data.candidate, data.old)]
    for candidate, frozen in zip((data.candidate, data.old), before):
        authority = candidate.intent_contract["proton_execution"]
        assert registry.execution_contract(data.controller, candidate) == authority
        assert to_jsonable(candidate) == frozen
        assert digest(to_jsonable(candidate)) == digest(frozen)
        assert list(request_arms(authority["request"])) == [
            {"lambda": .7, "solver_seed": seed} for seed in (19, 20, 21)]
    new = data.candidate.intent_contract["proton_execution"]
    old = data.old.intent_contract["proton_execution"]
    assert new["request"] == old["request"]
    assert digest(new["request"]) == digest(old["request"])
    assert {key: value for key, value in old.items() if key not in REMOVED} == new


def test_recorded_values_nulls_falsy_unknowns_and_hashes_are_never_rewritten(registered):
    data = registered
    row = to_jsonable(data.old)
    candidates = [row]
    for value in (None, False, 0, "", [], {}):
        altered = deepcopy(row)
        altered["candidate_id"] = "old-" + str(len(candidates))
        altered["intent_contract"]["proton_execution"]["root_ref"] = value
        altered["intent_contract"]["proton_execution"]["historical_unknown"] = {"keep": value}
        candidates.append(altered)
    archive = Archive(data.root / "historical-roundtrip")
    original = deepcopy(candidates)
    for raw in candidates:
        restored = _reconstruct(ActionCandidate, raw)
        assert to_jsonable(restored) == raw
        assert digest(to_jsonable(restored)) == digest(raw)
        archive.append(restored)
    restored = [to_jsonable(candidate) for candidate in archive.iter_records(ActionCandidate)]
    assert restored == original and candidates == original
    assert [digest(row) for row in restored] == [digest(row) for row in original]
    assert archive.read_skip_counts() == {}


@pytest.mark.parametrize("recorded", [False, True])
def test_real_reservation_and_dispatch_accept_both_forms_without_a_gpu_reservation(registered, recorded):
    data = registered
    candidate = data.old if recorded else data.candidate
    data.controller.reserve_candidates([candidate], request_id="authority-form")
    batch = data.controller.ledger.read()["batches"][candidate.candidate_id]
    assert batch["native_resource"] == "cpu"
    assert batch["native_cpu_threads"] == 4
    assert batch["cap_gpu_h"] == batch["charged_gpu_h"] == 0.
    assert batch["cpu_cap_core_h"] == pytest.approx(.05 * 4)
    assert batch["cap_wall_h"] == .05
    assert data.controller.ledger.read()["rounds"][batch["round_ids"][0]]["quota"] == 3
    launched = []
    assert data.controller.guarded_dispatch(candidate, lambda: launched.append(candidate.candidate_id)) is None
    assert launched == [candidate.candidate_id]
    terminal = data.controller.ledger.read()["batches"][candidate.candidate_id]
    assert terminal["batch_sealed"] and terminal["dispatch_state"] == "released_unstarted"
    assert terminal["charged_gpu_h"] == terminal["charged_cpu_core_h"] == 0.


def test_adapter_builds_identical_native_request_environment_and_exact_parent_for_both_forms(registered):
    data = registered
    commands = []
    requests = []
    for name, candidate in (("current", data.candidate), ("historical", data.old)):
        assert "execution_parent_ref" not in candidate.intent_contract  # Bind-only parent remains supported.
        ctx = SimpleNamespace(candidate=candidate, parent_pdb=Path(data.parent["frozen_parent"]["path"]),
                              output_root=data.root / name)
        command = proton_adapter.build_command(ctx)
        assert command.argv[:3] == (sys.executable, "-m", "trex.proton.runner")
        assert command.env["CUDA_VISIBLE_DEVICES"] == ""
        assert command.env["OMP_NUM_THREADS"] == "4"
        path = Path(command.argv[command.argv.index("--request") + 1])
        requests.append(json.loads(path.read_text()))
        commands.append(command)
    assert requests[0] == requests[1] == data.candidate.intent_contract["proton_execution"]["request"]
    assert commands[0].env == commands[1].env


def test_recorded_wrong_metadata_still_fails_actual_reservation_before_any_claim(registered):
    data = registered
    authority = data.old.intent_contract["proton_execution"]
    for key in REMOVED & set(authority):
        for value in (None, False, 0, "wrong-recorded-metadata", []):
            wrong = deepcopy(authority)
            wrong[key] = value
            candidate = replace(data.old, intent_contract={"proton_execution": wrong})
            frozen = to_jsonable(candidate)
            assert registry.execution_contract(data.controller, candidate) != wrong
            with pytest.raises(ValueError, match="execution identity changed"):
                data.controller.reserve_candidates([candidate], request_id="wrong-" + key)
            assert candidate.candidate_id not in data.controller.ledger.read()["batches"]
            assert to_jsonable(candidate) == frozen


def test_partial_old_metadata_does_not_silently_gain_new_format_authority(registered):
    data = registered
    authority = data.old.intent_contract["proton_execution"]
    if not data.modern:
        # The only key of the six-key form beyond the five-key form is root_ref; removing it gives
        # exactly the five-key representation, not a distinguishable partial six-key form.
        assert {k: v for k, v in authority.items() if k != "root_ref"} == data.candidate.intent_contract["proton_execution"]
        return
    for key in REMOVED:
        partial = {name: value for name, value in authority.items() if name != key}
        candidate = replace(data.old, intent_contract={"proton_execution": partial})
        with pytest.raises(ValueError, match="execution identity changed"):
            data.controller.reserve_candidates([candidate], request_id="partial-" + key)
        assert candidate.candidate_id not in data.controller.ledger.read()["batches"]


@pytest.mark.parametrize("recorded", [False, True])
def test_native_request_mutation_is_rejected_by_actual_dispatch_before_launch(registered, recorded):
    data = registered
    candidate = data.old if recorded else data.candidate
    data.controller.reserve_candidates([candidate], request_id="unchanged-approval")
    altered = deepcopy(candidate.intent_contract)
    altered["proton_execution"]["request"]["cpu_threads"] = 8
    changed = replace(candidate, intent_contract=altered)
    with pytest.raises(PermanentDispatchSkip, match="registered authority changed"):
        data.controller.guarded_dispatch(changed, lambda: pytest.fail("Changed native input must not launch"))
    batch = data.controller.ledger.read()["batches"][candidate.candidate_id]
    assert batch["dispatch_state"] == "released_unstarted" and batch["batch_sealed"]
    assert batch["charged_gpu_h"] == batch["charged_cpu_core_h"] == 0.


def test_adding_truthful_old_metadata_after_approval_cannot_bypass_whole_candidate_integrity(registered):
    data = registered
    candidate = data.candidate
    data.controller.reserve_candidates([candidate], request_id="current-approval")
    data.controller.ledger._mutate("fixture_approval", {},
        lambda state: state["batches"][candidate.candidate_id].update(approved_candidate=to_jsonable(candidate)))
    data.controller.adaptive = True
    changed = replace(candidate, intent_contract={"proton_execution": deepcopy(data.old.intent_contract["proton_execution"])})
    # Reconstructing the six-key metadata is legitimate, but it is still a different
    # approved candidate. The whole-payload guard must reject it.
    assert registry.execution_contract(data.controller, changed) == changed.intent_contract["proton_execution"]
    with pytest.raises(PermanentDispatchSkip, match="Candidate changed after resource approval"):
        data.controller.guarded_dispatch(changed, lambda: pytest.fail("Changed approved payload must not launch"))
    assert data.controller.ledger.read()["batches"][candidate.candidate_id]["dispatch_state"] == "released_unstarted"


def test_native_source_staleness_is_not_relaxed_by_old_metadata_compatibility(registered, monkeypatch):
    data = registered
    monkeypatch.setattr(registry, "current_source_hashes", lambda: {"changed": digest("source")})
    for candidate in (data.candidate, data.old):
        before = to_jsonable(candidate)
        with pytest.raises(registry.PlanStale, match="source changed"):
            registry.execution_contract(data.controller, candidate)
        assert to_jsonable(candidate) == before


@pytest.mark.parametrize("config", [{}, {"proton": None}])
def test_non_proton_campaign_does_not_enter_automatic_preparation(config, monkeypatch):
    from trex.execution.tranche_controller import TrancheController
    from trex.proton import preparation
    controller = TrancheController.__new__(TrancheController)
    controller.config = config
    controller.adaptive = True
    monkeypatch.setattr(preparation, "service", lambda *args, **kwargs: pytest.fail("Unselected Proton must not prepare"))
    assert controller.service_proton_preparation() is None
