"""Goal authoring reaches role inputs exactly; retired goal keys are rejected, not converted."""
from copy import deepcopy
import json
import os

import pytest

from trex.campaign_objective import (
    diagnostic_groups, goal_for_prompt, goal_tools, normalize_secondary_goals, secondary_goals,
)
from trex.campaign import variants
from trex.af2_observation import file_sha256
from trex.tests.fixtures.current_role_record_delivery import ready_current_campaign, _body


def _goal(**extra):
    return {"id": "operator_endpoint", "description": (
        "Retain the desired computational pose and compare the declared assay conditions. "
        "Model confidence and conditional energies are computational evidence, not affinity measurements."), **extra}


@pytest.mark.parametrize("field", ["required_evidence", "required_for_biological_success", "diagnostic_groups"])
@pytest.mark.parametrize("value", [None, False, "", []])
def test_retired_goal_keys_are_rejected_in_all_current_goal_boundaries(field, value):
    goal = _goal(**{field: value})
    with pytest.raises(ValueError):
        normalize_secondary_goals([goal])
    with pytest.raises(ValueError):
        secondary_goals({"objectives": {"secondary_goals": [goal]}})
    with pytest.raises(ValueError):
        goal_for_prompt({"secondary_goals": [goal]})


def test_current_description_order_criteria_and_tool_bindings_are_exact_private_values():
    goals = [_goal(tools=["arcrefine"], criteria={"operator_pH": 6.0}),
             _goal(id="second", description="A second independent endpoint.", tools=[])]
    original = deepcopy(goals)
    shown = normalize_secondary_goals(goals)
    assert shown == original
    assert shown is not goals and shown[0] is not goals[0]
    shown[0]["criteria"]["operator_pH"] = 7.4
    assert goals == original
    assert goal_for_prompt({"secondary_goals": goals}) == {"secondary_goals": original}


def test_explicit_tools_select_only_the_existing_available_method_and_observation_pool():
    goals = [_goal(tools=["arcrefine", "proton_pottsmpnn_redesign", "mouse_af2_refold"]),
             _goal(id="another", tools=["arcrefine"])]
    assert goal_tools(goals) == {"arcrefine", "proton_pottsmpnn_redesign", "mouse_af2_refold"}
    assert variants._selected_tools(goals, ()) == (
        ("arcrefine", "proton_pottsmpnn_redesign"), {"mouse_af2_refold"})
    assert variants._selected_tools([_goal(tools=[])], ()) == ((), set())
    assert goal_tools([_goal(id="ph_selectivity")]) is None
    variants._check_selection((), [])
    with pytest.raises(ValueError, match="requires explicit secondary goals"):
        variants._check_selection(("proton_pottsmpnn_redesign",), [])


@pytest.mark.parametrize("goals", [None, [], [_goal(id="ph_selectivity")]])
@pytest.mark.parametrize("selection", [None, [], ["ph_geometry"]])
def test_independent_diagnostic_selection_preserves_enabled_disabled_and_unspecified_modes(goals, selection):
    context = {}
    if goals is not None:
        context["objectives"] = {"secondary_goals": goals}
    if selection is not None:
        context["diagnostics"] = {"enabled_groups": selection}
    expected = set(selection) if selection is not None and goals else set()
    assert diagnostic_groups(context) == expected


@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("enabled", [False, True], ids=["su_only", "goals"])
def test_goal_enabled_and_disabled_current_text_reaches_actual_role_input(ready_current_campaign, monkeypatch, role, enabled):
    from pathlib import Path
    path = Path(os.environ["TREX_TARGET_CONTEXT"])
    data = json.loads(path.read_text())
    goals = [_goal(tools=[])] if enabled else []
    data["objectives"]["secondary_goals"] = goals
    path.write_text(json.dumps(data))
    monkeypatch.setenv("TREX_TARGET_CONTEXT_SHA256", file_sha256(path))
    _, body, _, _, _ = _body(ready_current_campaign, role, False)
    assert body["task_context"]["goal"]["secondary_goals"] == goals
    assert body["task_context"]["goal"]["experimental_endpoints"] == "unmeasured"
    assert set(body["task_context"]["goal"]) >= {"primary", "denominator", "secondary_goals"}
    assert body["task_context"]["goal"]["denominator"] == "allocated_worker_gpu_h_total"


def test_core_pxdesign_fixture_authors_current_sequence_bound_runtime(tmp_path):
    import hashlib
    from trex.tests.fixtures.target_msa_binding import px_runtime
    from trex.methods.catalog import import_plugin
    path = px_runtime(tmp_path)
    runtime = json.loads(path.read_text())["methods"]["pxdesign"]
    assert not {"target_sequence", "msa_dir", "msa_mode"} & set(runtime)
    key = hashlib.sha256(b"TTT").hexdigest()
    assert set(runtime["target_msas"]) == {key}
    record = runtime["target_msas"][key]
    assert record["sequence"] == "TTT" and record["msa_mode"] == "query_only_fallback"
    adapter = import_plugin("trex_pxdesign.adapter")
    assert adapter.protocol(runtime)["target_msas"][key]["sequence_counts"] == {
        "pairing.a3m": 1, "non_pairing.a3m": 1}
