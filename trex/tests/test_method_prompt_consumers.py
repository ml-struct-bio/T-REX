"""Actual prompt consumers accept merged method views without granting new actions."""
from copy import deepcopy
import json

import pytest

from trex import campaign_contract, planner
from trex.method_view import merge_method_view
from trex.tests.fixtures.campaign_control import campaign, bridge  # noqa: F401

PROTON = "proton_pottsmpnn_redesign"


def test_real_planner_payload_lists_executable_methods_only(campaign, monkeypatch):
    _, evidence = campaign
    shown = campaign_contract.prompt_context(evidence)
    assert "methods" in shown and "capabilities" not in shown and "method_cards" not in shown
    shown["methods"]["description_only"] = {"role": "generator", "mechanism": "Description without authority."}
    monkeypatch.setattr(campaign_contract, "prompt_context", lambda _: shown)
    source = deepcopy(evidence.task_context)
    body = json.loads(planner.build_user_prompt(evidence, [], []))
    expected = [family for family, cap in source["capabilities"].items() if cap.get("executable")]
    assert body["available_families_this_cluster"] == expected
    assert "description_only" in body["task_context"]["methods"]
    assert "description_only" not in body["available_families_this_cluster"]
    assert evidence.task_context == source


def test_target_frame_parent_floor_is_identical_for_raw_and_merged_context():
    raw = {"goal": {"secondary_goals": [{"id": "condition", "description": "Compare declared conditions.", "tools": [PROTON]}]},
           "capabilities": {PROTON: {"executable": True, "parent_criteria": {
        "plddt_min": 82., "ipae_max_A": 9., "binder_ca_rmsd_max_A": 2.}}}}
    before = deepcopy(raw)
    merged = merge_method_view(raw)
    assert campaign_contract._target_frame_contract(raw) == campaign_contract._target_frame_contract(merged)
    assert "floor: pLDDT >= 82, iPAE <= 9 A," in campaign_contract._target_frame_contract(merged)
    assert raw == before


@pytest.mark.parametrize("executable", [False, True])
def test_generated_descendant_observation_forms_use_actual_methods(executable):
    raw = {"capabilities": {"fixture_generator": {"executable": executable}},
           "method_cards": [{"method_family": "description_only", "role": "generator"}],
           "observation_protocols": {"fixture_canonical": {"kind": "af2_refold", "qualified": True}}}
    before = deepcopy(raw)
    merged = merge_method_view(raw)
    assert campaign_contract.observation_protocol_view(raw) == campaign_contract.observation_protocol_view(merged)
    available = campaign_contract.observation_protocol_view(merged)
    assert all(entry["executable"] for entry in available.values())
    assert ("generated_descendants" in available["fixture_canonical"]["input_forms"]) is executable
    assert "input_ref" in available["fixture_canonical"]["input_forms"]
    assert raw == before
