"""Frozen Proton input still explains current views without stored outer labels."""
from copy import deepcopy
from pathlib import Path

import pytest

from trex.decision_context import compact_plan
from trex.proton.contracts import select_execution
from trex.proton.profiles import ACIDIC_ON_PROFILE_ID, official_profile, request_fields
from trex.supervisor import _contract_for_prompt


PARENT = {"archive_id": "11111111-1111-4111-8111-111111111111", "kind": "result",
          "local_id": "input-R21", "row_sha256": "a" * 64}
ROOT = {**PARENT, "local_id": "root-R5", "row_sha256": "b" * 64}


def authority(direction="low_pH_OFF", family="H+D"):
    profile = official_profile(direction, center_compositions=[family.split("+")])
    raw = {"request": {**request_fields(profile, ["A", "C"]), "families": [family],
                        "parent_pdb": "/unread/frozen-input.pdb", "parent_sha256": "c" * 64,
                        "cpu_threads": 4},
           "python": "/unread/proton-env/bin/python", "parent_ref": deepcopy(PARENT),
           "origin_parent_key": "d" * 64, "comparison_group_id": "e" * 64}
    selected = select_execution(raw, {"combined_lambda": .7, "solver_seed": 19, "max_outputs": 3})
    return selected




def plan(execution, family="H+D"):
    return {"center_plan_id": execution["comparison_group_id"], "parent_ref": deepcopy(PARENT),
            "origin_parent_key": execution["origin_parent_key"], "family": family,
            "stage": "A" if "+" not in family else "B", "reservation_status": "available",
            "parent_admission": {"tier": "PH-P0", "status": "admissible"},
            "proton_execution": execution}


@pytest.mark.parametrize("direction", ["low_pH_ON", "low_pH_OFF"])
@pytest.mark.parametrize("family", ["H", "H+D", "H+H+D"])
def test_current_candidate_summary_uses_frozen_request_without_request_leak(direction, family):
    current = authority(direction, family)
    before_current = deepcopy(current)
    shown = _contract_for_prompt({"proton_execution": current})["proton_execution"]
    assert shown == {"comparison_group_id": current["comparison_group_id"],
                     "stage": "A" if family == "H" else "B", "family": family,
                     "solver_profile_id": current["request"]["solver_profile"],
                     "origin_parent_key": current["origin_parent_key"], "parent_ref": PARENT}
    assert not {"request", "python", "root_ref"} & shown.keys()
    assert current == before_current


@pytest.mark.parametrize("direction", ["low_pH_ON", "low_pH_OFF"])
def test_plan_keeps_profile_direction_repeated_centers_and_actual_selection(direction):
    current = authority(direction, "H+H+D")
    current_plan = plan(current, "H+H+D")
    before = deepcopy(current_plan)
    shown = compact_plan(current_plan)
    assert shown["desired_direction"] == direction
    assert [center["family"] for center in shown["center_tokens"]] == ["H", "H", "D"]
    assert [center["target"] for center in shown["center_tokens"]] == (
        ["HIS-P", "HIS-P", "ASP-P"] if direction == "low_pH_ON" else
        ["HIS-S", "HIS-S", "ASP-D"])
    assert current_plan == before
    assert current_plan["proton_execution"]["request"]["conditions"]["count"] == 3






@pytest.mark.parametrize("native_request", [None, {}, {"cpu_threads": 4}, {"families": []},
                                             {"families": ["H", "D"]}])
def test_partial_source_free_summaries_do_not_invent_a_family_or_profile(native_request):
    execution = {"request": deepcopy(native_request), "parent_ref": deepcopy(PARENT)}
    before = deepcopy(execution)
    shown = _contract_for_prompt({"proton_execution": execution})["proton_execution"]
    assert shown["stage"] is None and shown["family"] is None
    assert shown["solver_profile_id"] is None
    assert shown["parent_ref"] == PARENT
    assert execution == before




def test_new_metadata_views_do_not_open_native_files_or_mutate_the_frozen_request(monkeypatch):
    current = authority()
    current_plan = plan(current)
    before = deepcopy(current_plan)
    def forbidden(*args, **kwargs):
        raise AssertionError("A metadata view must not read native/runtime/registration files")
    monkeypatch.setattr(Path, "read_text", forbidden)
    monkeypatch.setattr(Path, "read_bytes", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    shown = _contract_for_prompt({"proton_execution": current})["proton_execution"]
    compact = compact_plan(current_plan)
    assert shown["family"] == "H+D" and compact["desired_direction"] == "low_pH_OFF"
    assert current_plan == before


def test_current_request_profile_default_is_retained_in_candidate_and_plan_views():
    execution = {
        "request": {"mode": "campaign_design", "target_chain": "A", "binder_chain": "D",
                    "families": ["H"], "cpu_threads": 4},
        "python": "/unread/proton-env/bin/python", "parent_ref": deepcopy(PARENT),
        "origin_parent_key": "d" * 64, "comparison_group_id": "e" * 64,
    }
    before = deepcopy(execution)
    shown = _contract_for_prompt({"proton_execution": execution})["proton_execution"]
    assert shown["family"] == "H" and shown["stage"] == "A"
    assert shown["solver_profile_id"] == ACIDIC_ON_PROFILE_ID
    compact = compact_plan(plan(execution, "H"))
    assert compact["solver_profile_id"] == ACIDIC_ON_PROFILE_ID
    assert compact["desired_direction"] == "low_pH_ON"
    assert execution == before
