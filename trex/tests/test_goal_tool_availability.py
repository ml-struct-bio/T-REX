"""Goal bindings expose a shared tool pool; they do not prescribe tool use."""
import json

import pytest
import yaml

from trex.campaign import variants
from trex.campaign_objective import secondary_goals
from trex.campaign_entry import load_definition
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa: F401


from trex.tests.fixtures.goal_tool_availability import _goal, _with_goal_tools  # noqa: F401


def test_tool_bindings_preserve_goal_meaning():
    goals = [_goal("species_comparison", ["arcrefine"])]
    assert secondary_goals({"objectives": {"secondary_goals": goals}}) == goals


def test_different_goals_share_one_available_tool(target_campaign, monkeypatch):
    monkeypatch.setenv("TREX_BACKEND_PLUGINS", "trex.arcrefine_adapter:backend")
    path = _with_goal_tools(target_campaign("UNREGISTERED_TARGET"), [
        _goal("species_comparison", ["arcrefine"]),
        _goal("acidic_release", ["arcrefine"]),
    ])
    definition = load_definition(path)
    assert definition.campaign.run.enabled_families.count("arcrefine") == 1
    assert definition.methods["arcrefine"]["provider"] == "trex.arcrefine_adapter:backend"
    assert definition.campaign.execution.canonical_observation_profile == "canonical_af2_binder_aligned"
    assert definition.template["proton"] == {}
    assert not any(x["kind"] == 'mouse_refold' for x in definition.template["observations"].values())


def test_explicit_goal_tools_do_not_restrict_tool_to_goal_ids(target_campaign, monkeypatch):
    monkeypatch.setenv("TREX_BACKEND_PLUGINS", "trex.arcrefine_adapter:backend")
    path = _with_goal_tools(target_campaign(), [_goal("unrelated_operator_name", ["arcrefine"])])
    assert "arcrefine" in load_definition(path).methods


def test_conflicting_authoring_sources_are_not_silently_merged(target_campaign):
    path = _with_goal_tools(target_campaign(), [_goal("endpoint", ["arcrefine"])])
    raw = yaml.safe_load(path.read_text())
    raw["variant"]["target_goals"]["optimizers"] = ["proton_pottsmpnn_redesign"]
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="disagree"):
        variants.materialize(path)


def test_su_only_does_not_activate_goal_tools(target_campaign):
    path = _with_goal_tools(target_campaign(), [_goal("species_comparison", ["arcrefine"])],
                           variant="su_only")
    assert "arcrefine" not in load_definition(path).methods


def test_goal_text_is_not_a_tool_selector(target_campaign):
    path = _with_goal_tools(target_campaign(), [_goal("mouse_and_ph", [])])
    definition = load_definition(path)
    assert not set(variants.OPTIMIZERS) & set(definition.methods)
    assert not any(x["kind"] == 'mouse_refold' for x in definition.template["observations"].values())


def test_common_mouse_goal_binds_only_supplied_target_data(target_campaign):
    path = _with_goal_tools(target_campaign(), [_goal('ortholog', ['mouse_af2_refold'])])
    raw = yaml.safe_load(path.read_text())
    mouse_pdb = path.parent / 'mouse.pdb'
    mouse_pdb.write_text((path.parent / 'target.pdb').read_text().replace(' A ', ' X '))
    pairs = path.parent / 'pairs.json'
    pairs.write_text(json.dumps([[f'A{i}', f'X{i}'] for i in range(1, 9)]))
    raw['target']['mouse'] = {'pdb': mouse_pdb.name, 'correspondence': pairs.name,
        'chain_map': {'A': 'X'}, 'scope': 'test_ortholog', 'max_superposition_rmsd_A': .5, 'endpoint_pH': 7.4}
    path.write_text(yaml.safe_dump(raw))
    definition = load_definition(path)
    binding = definition.template['observations']['mouse_af2_refold']['config']['target_binding']
    assert binding == definition.template['target']['mouse']
    assert binding['target_profile']['scope'] == 'test_ortholog'
    assert binding['files']['mouse_pdb']['path'] == str(mouse_pdb)
    assert definition.template['proton'] == {}
