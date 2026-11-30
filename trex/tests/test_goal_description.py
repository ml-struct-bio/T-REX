"""Goal-description compatibility and provenance, not endpoint qualification."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from trex.campaign_objective import (
    PROFILE, diagnostic_groups, goal_for_prompt, goal_tools,
    normalize_secondary_goals, secondary_goals,
)
from trex.identity import digest


ROOT = Path(__file__).resolve().parents[2]
RETIRED = {"required_evidence", "required_for_biological_success"}


def _goal(**extra):
    return {"id": "declared_endpoint", "description": "Compare the declared assay constructs.", **extra}


def test_new_minimal_goals_preserve_authored_order_and_text():
    goals = [_goal(id="second", description="Second named endpoint is first priority."),
             _goal(id="first", description="First named endpoint is second priority.")]
    shown = normalize_secondary_goals(goals)
    assert shown == goals
    assert [row["id"] for row in shown] == ["second", "first"]
    assert all(set(row) == {"id", "description"} for row in shown)
    assert shown is not goals and shown[0] is not goals[0]


def test_absent_and_empty_goals_do_not_select_diagnostics():
    data = {"objectives": {"panel_review": ["Historical authored endpoint"]}}
    assert secondary_goals(data) is None
    data["objectives"]["secondary_goals"] = []
    assert secondary_goals(data) == []
    assert diagnostic_groups(data) == set()





def test_nested_tools_criteria_and_diagnostics_are_independent_copies():
    goals = [_goal(tools=["arcrefine"],
                   criteria={"conditions": [{"on": 7.4, "off": 6.0}], "unknown": None})]
    before = deepcopy(goals)
    shown = normalize_secondary_goals(goals)
    shown[0]["tools"].append("another_tool")
    assert "diagnostic_groups" not in shown[0]
    shown[0]["criteria"]["conditions"][0]["on"] = 5.0
    assert goals == before





def test_current_goal_descriptions_are_idempotent_and_keep_authored_order():
    goals=[_goal(id='first'),_goal(id='second',description='Compare the declared assay constructs. Original assay evidence')]
    once=normalize_secondary_goals(goals)
    assert once==goals and normalize_secondary_goals(once)==once
    assert secondary_goals({'objectives':{'secondary_goals':goals}})==once
    assert once[1]['description'].count('Original assay evidence')==1


def test_goal_display_preserves_unknown_metadata_source_hash_and_raw_description():
    raw = {"profile": PROFILE, "source_sha256": "a" * 64,
           "secondary_goals": [_goal(description="Compare the declared assay constructs.\n\nOriginal assay")],
           "assay_conditions": {"operator_defined": {"temperature_C": 25, "note": None}},
           "future_metadata": {"values": [False, 0, 1.0]}}
    before = deepcopy(raw)
    raw_hash = digest(raw)
    shown = goal_for_prompt(raw)
    assert shown["source_sha256"] == raw["source_sha256"]
    assert shown["secondary_goals"][0]["description"].endswith("\n\nOriginal assay")
    assert goal_for_prompt(shown) == shown
    shown["future_metadata"]["values"].append("changed")
    shown["assay_conditions"]["operator_defined"]["temperature_C"] = 30
    assert raw == before and digest(raw) == raw_hash


@pytest.mark.parametrize("legacy", [None, "Historical endpoint prose", {},
    {"source_sha256": "b" * 64, "secondary_guidance": ["Retained historical instruction"],
     "future_metadata": {"known": False}}])
def test_goal_display_preserves_missing_secondary_goals_without_inventing_an_empty_list(legacy):
    before = deepcopy(legacy)
    shown = goal_for_prompt(legacy)
    assert shown == before and legacy == before
    if isinstance(legacy, dict):
        assert shown is not legacy and "secondary_goals" not in shown


def test_target_prior_claim_scope_and_text_and_original_hash_are_unmodified(monkeypatch):
    from trex import campaign_profiles, campaign_contract
    from trex.target_context import prompt_view
    monkeypatch.setattr(campaign_profiles, "modern_reasoning", lambda *args: True)
    data = {"target": {"target_id": "fixture", "sequence": "ACDE"},
            "objectives": {"allocation": {"profile": PROFILE}, "secondary_goals": [
                _goal(description="Compare the declared assay constructs. Assay evidence remains explicit")]},
            "sources": {"fixture": {"title": "Synthetic reviewed source"}},
            "claims": [
                {"id": "physical", "scope": "model_scope", "text": "Preserve this physical claim.", "source_ids": ["fixture"]},
                {"id": "endpoint", "scope": "official_specification", "text": "Preserve this endpoint claim.",
                 "source_ids": ["fixture"], "goal_ids": ["declared_endpoint"]}]}
    before = deepcopy(data)
    source_hash = digest(data)
    selected = secondary_goals(data)
    prior = prompt_view(data, source_hash)
    assert prior["claims"] == data["claims"]  # Common claim and explicitly matching goal claim.
    assert [(c["scope"], c["text"]) for c in prior["claims"]] == [(c["scope"], c["text"]) for c in before["claims"]]
    assert prior["sha256"] == source_hash
    assert "secondary_goals" not in prior["objectives"]
    assert selected[0]["description"].endswith("Assay evidence remains explicit")
    assert data == before and digest(data) == source_hash


def test_unsupported_saved_goal_fields_are_rejected_without_rewriting_frozen_source():
    path=ROOT/'trex/tests/fixtures/saved_goals/unsupported_secondary.context.json'
    before=path.read_bytes();source=json.loads(before)
    with pytest.raises(ValueError):secondary_goals(source)
    assert path.read_bytes()==before


@pytest.mark.parametrize("goal", [{"description": "No identity"}, {"id": "no_description"},
                                   {"id": "blank", "description": "   "}])
def test_simplified_goal_still_requires_meaningful_identity_and_description(goal):
    with pytest.raises(ValueError):
        normalize_secondary_goals([goal])
