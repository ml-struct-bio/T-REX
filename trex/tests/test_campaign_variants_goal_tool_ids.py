"""Unknown goal tool IDs fail prepare on both goal authoring paths.

Goals authored through the ``variant:`` section and goals written directly into the target
context share one check: a tool must be a supported optional method or a registered
observation protocol. The direct path does not silently drop the goal observation.
"""
import pytest

from trex.campaign import variants
from trex.campaign_entry import PrepareError, load_definition
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa: F401 (fixture)

GOAL = {"id": "specificity", "description": "No detectable binding to the declared off-target state."}


def test_unknown_goal_tools_lists_only_unsupported_ids():
    assert variants.unknown_goal_tools([GOAL]) == []
    assert variants.unknown_goal_tools(
        [{**GOAL, "tools": ["protenix_target_comparison", "proton_pottsmpnn_redesign"]}]) == []
    assert variants.unknown_goal_tools(
        [{**GOAL, "tools": ["protenix_target_comparsion", "protenix_target_comparison"]}]) == [
            "protenix_target_comparsion"]


def test_variant_path_message_is_unchanged():
    with pytest.raises(ValueError, match=r"Goal tools are not supported optional methods/protocols: \['typo_tool'\]"):
        variants._selected_tools([{**GOAL, "tools": ["typo_tool"]}], [])


def test_direct_structural_goal_rejects_unknown_tool_ids(target_campaign):
    path = target_campaign("TOOLS_TARGET", goals=[{**GOAL, "tools": ["protenix_target_comparsion"]}])
    with pytest.raises(PrepareError, match=r"Goal tools are not supported optional methods/protocols: "
                                           r"\['protenix_target_comparsion'\]"):
        load_definition(path)


def test_direct_structural_goal_with_registered_tool_still_loads(target_campaign):
    path = target_campaign("TOOLS_TARGET", goals=[{**GOAL, "tools": ["protenix_target_comparison"]}])
    load_definition(path)
