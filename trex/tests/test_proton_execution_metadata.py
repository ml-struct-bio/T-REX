"""Frozen native work stays identical while optional outer copies disappear.

CPU-only contracts/registry fixtures. No native Proton, AF2 or provider invocation.
"""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from trex.af2_observation import file_sha256
from trex.archive import Archive, _reconstruct
from trex.identity import RecordRef, digest
from trex.proton import registry
from trex.proton.contracts import (
    EXECUTION_METADATA_FIELDS, execution_metadata, request_arms, select_execution,
)
from trex.proton.profiles import ACIDIC_ON_PROFILE_ID, STRUCTURAL_OFF_PROFILE_ID
from trex.schemas import ActionCandidate, to_jsonable
from trex.tests.fixtures.proton_auto_admission import prepared
from trex.tests.fixtures.proton_lane_failure_boundaries import registered_plan

ORIGIN = "11111111-1111-4111-8111-111111111111"
CORE = {"request", "python", "parent_ref", "origin_parent_key", "comparison_group_id"}


def loaded_plan(tmp_path, *, target_frame=False):
    """Real plan/profile files at the registry's already-verified loaded boundary."""
    pose = tmp_path / "parent.pdb"
    pose.write_text("synthetic registered pose; no native inference\n")
    parent_ref = RecordRef(ORIGIN, "result", "R21", digest("exact R21 row")).to_dict()
    parent = {"frozen_parent": {"path": str(pose), "sha256": file_sha256(pose)},
        "chain_map": {"binder_chain": "D", "target_chains": ["A"] if target_frame else ["A", "B", "C"]},
        "local_ref": parent_ref, "origin_parent_key": digest("original parent"),
        "root_ref": RecordRef(ORIGIN, "result", "R5", digest("exact root row")).to_dict()}
    registration = tmp_path / "parent_registration.json"
    registration.write_text(json.dumps(parent))
    parent.update(path=str(registration), sha256=file_sha256(registration))
    adapter = SimpleNamespace(config={"proton": {"python": sys.executable,
        "python_sha256": file_sha256(Path(sys.executable))}})
    profile_id = ACIDIC_ON_PROFILE_ID if target_frame else STRUCTURAL_OFF_PROFILE_ID
    output = prepared(adapter, parent, tmp_path, "H", profile_id=profile_id,
                      chains=tuple(parent["chain_map"]["target_chains"]))
    plan_path = output / "H" / "center_plan.json"
    native = json.loads(plan_path.read_text())
    runtime = tmp_path / "runtime_manifest.json"
    plan = {"runtime_manifest": str(runtime), "runtime_manifest_sha256": file_sha256(runtime),
        "plan_path": str(plan_path), "plan_sha256": file_sha256(plan_path), "cpu_threads": 4,
        "family": "H", "comparison_group_id": native["comparison_group_id"]}
    action = ActionCandidate("proton-candidate", [], "R21", "proton_pottsmpnn_redesign",
        {"center_plan_id": native["comparison_group_id"], "combined_lambda": .7,
         "solver_seed": 19, "max_outputs": 3})
    return adapter, plan, parent, action, profile_id




@pytest.mark.parametrize("target_frame", [False, True])
def test_current_contract_binds_native_work_and_roundtrips_without_metadata_copies(tmp_path, target_frame):
    adapter, plan, parent, action, profile_id = loaded_plan(tmp_path, target_frame=target_frame)
    current = registry.execution_contract(adapter, action, loaded=(plan, parent))
    assert set(current) == CORE
    assert current["parent_ref"] == parent["local_ref"]
    assert current["request"]["parent_sha256"] == parent["frozen_parent"]["sha256"]
    assert current["request"]["cpu_threads"] == 4
    assert list(request_arms(current["request"])) == [
        {"lambda": .7, "solver_seed": seed} for seed in (19, 20, 21)]
    assert select_execution(current, action.config_delta) == current
    assert execution_metadata(current) == {'stage':'A','family':'H','solver_profile_id':profile_id}
    bound = replace(action,intent_contract={'proton_execution':deepcopy(current)})
    raw = to_jsonable(bound)
    restored = _reconstruct(ActionCandidate,raw)
    assert to_jsonable(restored) == raw
    assert execution_metadata(restored.intent_contract['proton_execution']) == execution_metadata(current)






def test_actual_registry_offer_and_bind_only_candidate_emit_current_five(tmp_path, monkeypatch):
    adapter, parent, plan = registered_plan(tmp_path, monkeypatch)
    offer, = registry.registry_view(adapter)["plans"]
    assert set(offer["proton_execution"]) == CORE
    action = ActionCandidate("bind-only", [], parent["local_ref"]["local_id"],
        "proton_pottsmpnn_redesign", {"center_plan_id": plan["center_plan_id"]})
    bound = registry.bind_candidate(adapter, action)
    assert set(bound.intent_contract) == {"proton_execution"}
    assert set(bound.intent_contract["proton_execution"]) == CORE
    assert bound.intent_contract["proton_execution"]["parent_ref"] == parent["local_ref"]
    assert not action.intent_contract




@pytest.mark.parametrize("family,stage", [("H", "A"), ("H+D", "B"), ("H+H+D", "B")])
def test_current_metadata_comes_from_the_frozen_request_without_registry_lookup(monkeypatch, family, stage):
    def forbidden(*args, **kwargs):
        raise AssertionError("Derived labels must not read registry/archive files")
    monkeypatch.setattr(registry, "load_plan", forbidden)
    monkeypatch.setattr(registry, "checked_json", forbidden)
    monkeypatch.setattr(Archive, "iter_records", forbidden)
    authority = {"request": {"families": [family], "solver_profile": STRUCTURAL_OFF_PROFILE_ID}}
    before = deepcopy(authority)
    assert execution_metadata(authority) == {"stage": stage, "family": family,
                                             "solver_profile_id": STRUCTURAL_OFF_PROFILE_ID}
    assert authority == before


@pytest.mark.parametrize("authority", [None, [], {}, {"request": None}, {"request": []},
    {"request": {}}, {"request": {"families": []}}, {"request": {"families": ["H", "D"]}},
    {"request": {"families": "H"}}, {"request": {"families": [None]}},
    {"request": {"families": ["unsupported"]}}, {"request": {"target_chain": "A"}}])
def test_partial_or_sourcefree_display_does_not_guess_family_stage_or_implicit_profile(authority):
    assert execution_metadata(authority) == {"stage": None, "family": None, "solver_profile_id": None}


@pytest.mark.parametrize("native_request", [
    {"mode": "campaign_design", "families": ["H"], "target_chain": "A", "binder_chain": "D"},
    {"mode": "campaign_design", "families": ["H"], "target_chain": "A", "binder_chain": "A"},
    {"mode": "campaign_design", "families": ["H"], "target_chain": "AA", "binder_chain": "D"},
    {"mode": "campaign_design", "families": ["H"], "target_chain": "A", "binder_chain": " "},
])
def test_official_request_profile_default_requires_valid_chain_context(native_request):
    expected = ACIDIC_ON_PROFILE_ID if native_request["target_chain"] == "A" and native_request["binder_chain"] == "D" else None
    assert execution_metadata({"request": native_request})["solver_profile_id"] == expected


