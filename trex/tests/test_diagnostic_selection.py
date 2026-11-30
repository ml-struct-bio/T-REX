"""Explicit goal diagnostic selection preserves scientific computations and sources."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
import yaml

from trex.campaign import variants
from trex.campaign_objective import (
    PROFILE, diagnostic_groups, goal_for_prompt, normalize_secondary_goals,
    secondary_goals, validate_diagnostic_groups,
)
from trex.identity import digest
from trex.target_diagnostics import assess_record, geometry
from trex.tests.fixtures.target_diagnostics_multichain import _complex, _context
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa: F401


GROUPS = [[], ["ph_geometry"], ["mouse_conservation"], ["ph_geometry", "mouse_conservation"]]


def _goal(**extra):
    return {"id": "operator_endpoint", "description": "Seek the declared phenotype.", **extra}


@pytest.mark.parametrize("groups", GROUPS)
def test_explicit_context_selection_is_independent_of_goal_description(groups):
    context = {"diagnostics": {"enabled_groups": groups}, "objectives": {"secondary_goals": [
        _goal()]}}
    before = deepcopy(context)
    assert diagnostic_groups(context) == set(groups)
    assert secondary_goals(context) == [_goal()]
    assert context == before





@pytest.mark.parametrize("goals", [[], [_goal()], [_goal(id="ph_mouse_conservation", description="pH and mouse")]])
def test_minimal_goals_without_diagnostic_config_never_infer_groups(goals):
    assert diagnostic_groups({"objectives": {"secondary_goals": goals}}) == set()


def test_unspecified_diagnostics_defaults_to_explicit_empty():
    assert diagnostic_groups({}) == set()
    assert diagnostic_groups({"diagnostics": {}}) == set()
    assert diagnostic_groups({"diagnostics": {"histidine_positions": []}}) == set()
    assert diagnostic_groups({"diagnostics": {"enabled_groups": []}}) == set()
    assert diagnostic_groups({"diagnostics": {"enabled_groups": ["mouse_conservation"]}}) == set()


@pytest.mark.parametrize('invalid',[None,'ph_geometry',True,{},[True],['unknown'],['ph_geometry','ph_geometry'],[[]]])
def test_invalid_group_config_is_rejected_explicitly(invalid):
    with pytest.raises(ValueError,match='diagnostic group'):validate_diagnostic_groups(invalid)
    with pytest.raises(ValueError,match='diagnostic group'):diagnostic_groups({'diagnostics':{'enabled_groups':invalid}})


@pytest.mark.parametrize("groups", GROUPS)
@pytest.mark.parametrize("goals", [[], [_goal()]])
def test_geometry_uses_only_explicit_groups_for_active_goals(tmp_path, groups, goals):
    context = _context(tmp_path)
    context["objectives"] = {"allocation": {"profile": PROFILE}, "secondary_goals": deepcopy(goals)}
    context["diagnostics"]["enabled_groups"] = groups
    before = deepcopy(context)
    _, metrics, detail = geometry(_complex(tmp_path / "pose.pdb"), context)
    assert metrics["heavy_atom_pairs_5A"] > 0
    assert "interchain_clash_pairs_below_2A" in metrics
    groups = groups if goals else []
    assert ("h27_min_binder_distance_A" in metrics) == ("ph_geometry" in groups)
    assert ("binder_interface_his_count" in metrics) == ("ph_geometry" in groups)
    assert ("histidine_protonation_assumptions" in detail) == ("ph_geometry" in groups)
    assert ("human_mouse_interface_identity" in metrics) == ("mouse_conservation" in groups)
    assert context == before


def test_no_groups_preserves_contacts_without_optional_ph_or_mouse_metrics(tmp_path):
    context = _context(tmp_path)
    context["objectives"] = {"allocation": {"profile": PROFILE}, "secondary_goals": [_goal()]}
    context["diagnostics"].pop("enabled_groups")
    _, metrics, detail = geometry(_complex(tmp_path / "pose.pdb"), context)
    assert metrics["heavy_atom_pairs_5A"] > 0
    assert "binder_interface_his_count" not in metrics
    assert "human_mouse_interface_identity" not in metrics
    assert "histidine_protonation_assumptions" not in detail


def test_report_metadata_agrees_with_explicit_selection_and_context_hash(tmp_path):
    context = _context(tmp_path)
    context["objectives"] = {"secondary_goals": [_goal()]}
    context["diagnostics"]["enabled_groups"] = ["mouse_conservation"]
    original = deepcopy(context)
    context_hash = digest(context)
    pose = _complex(tmp_path / "pose.pdb")
    record = SimpleNamespace(result_id="diagnostic_fixture", target_id="T", method_family="fixture",
                             artifacts={"pdb_path": str(pose)})
    report = json.loads(assess_record(record, context, context_hash, tmp_path / "reports").read_text())
    assert report["status"] == "computed"
    assert report["enabled_diagnostic_groups"] == ["mouse_conservation"]
    assert report["endpoints"] == {"operator_endpoint": "not_assessed"}
    assert report["target_context_sha256"] == context_hash
    assert "human_mouse_interface_identity" in report["metrics"]
    assert "binder_interface_his_count" not in report["metrics"] and "propka_status" not in report
    assert context == original and digest(context) == context_hash







@pytest.mark.parametrize('base_groups,override,expected',[
    (['mouse_conservation'],{'enabled_groups':[]},[]),
    (['mouse_conservation'],None,[]),
    (None,None,[])])
def test_derive_freezes_explicit_diagnostics_without_unrelated_base_inheritance(target_campaign,tmp_path,base_groups,override,expected):
    from pathlib import Path
    base=target_campaign();authored=yaml.safe_load(base.read_text())
    context_path=Path(authored['memory']['target_context_path']);context=json.loads(context_path.read_text())
    context['diagnostics']={'ph_values':[6.0,7.4],'histidine_positions':[],'operator_note':'retained'}
    if base_groups is not None:context['diagnostics']['enabled_groups']=base_groups
    context_path.write_text(json.dumps(context));goals=[_goal()];before_goals=deepcopy(goals)
    before={str(path):path.read_bytes() for path in (base,context_path)}
    derived=variants.derive(base,tmp_path/'derived',goals=goals,optimizers=[],diagnostics=override)
    output=yaml.safe_load(derived.read_text());result=json.loads((derived.parent/output['memory']['target_context_path']).read_text())
    assert result['objectives']['secondary_goals']==goals
    assert result['diagnostics']['enabled_groups']==expected
    assert result['diagnostics']['ph_values']==[6.0,7.4] and result['diagnostics']['operator_note']=='retained'
    assert output['run']['enabled_families']==authored['run']['enabled_families']
    assert goals==before_goals and {str(path):path.read_bytes() for path in (base,context_path)}==before
    receipt=json.loads((derived.parent/'secondary.derivation.json').read_text())
    assert receipt['selection']['diagnostics']=={'enabled_groups':expected}


def test_variant_diagnostic_changes_select_distinct_prepared_artifacts(target_campaign):
    base = target_campaign()
    original = yaml.safe_load(base.read_text())
    original["variant"] = {"selected": "target_goals", "target_goals": {
        "secondary_goals": [_goal()], "diagnostics": {"enabled_groups": ["ph_geometry"]}}}
    base.write_text(yaml.safe_dump(original))
    first = variants.materialize(base)
    assert variants.materialize(base) == first
    original["variant"]["target_goals"]["diagnostics"]["enabled_groups"] = []
    base.write_text(yaml.safe_dump(original))
    second = variants.materialize(base)
    assert second != first
    output = yaml.safe_load(second.read_text())
    context = json.loads((second.parent / output["memory"]["target_context_path"]).read_text())
    assert context["diagnostics"]["enabled_groups"] == []


def test_current_goal_views_preserve_tool_and_criteria_fields_independently():
    goal=_goal(tools=['arcrefine'],criteria={'operator_condition':1.0});before=deepcopy(goal)
    shown=normalize_secondary_goals([goal])[0]
    assert shown==goal and 'diagnostic_groups' not in shown and goal==before


@pytest.mark.parametrize('override',[None,{'enabled_groups':[]}])
def test_variant_rejects_retired_per_goal_diagnostic_fields_without_rewriting_input(target_campaign,tmp_path,override):
    base=target_campaign();goals=[_goal(diagnostic_groups=['removed_unknown_group'])];before=deepcopy(goals)
    with pytest.raises(ValueError):variants.derive(base,tmp_path/'derived',optimizers=[],goals=goals,diagnostics=override)
    assert goals==before
