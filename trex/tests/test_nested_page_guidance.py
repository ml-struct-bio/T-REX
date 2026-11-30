"""Current role prompts and refusal hint describe the implemented page selector."""
import pytest
from trex import planner, supervisor
from trex.llm.lookup_dialogue import _LOOKUP_HINT


@pytest.mark.parametrize("profile", ["structural_campaign", "target_frame_campaign"])
@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_current_prompt_describes_literal_keys_and_nested_key_arrays(monkeypatch, profile, role):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", profile)
    module = planner if role == "planner" else supervisor
    prompt = module.planner_system_prompt() if role == "planner" else module.supervisor_system_prompt()
    assert "field:exact top-level key or key-array path" in prompt
    assert '["independent_evaluations","protocols"]' in prompt
    assert "strings stay literal top-level keys" in prompt
    assert "scalar fields" in prompt and "offset=0, limit=1" in prompt


def test_refusal_hint_uses_the_same_selector_forms_and_current_limit():
    assert "exact top-level key or key-array path" in _LOOKUP_HINT
    assert '["independent_evaluations", "protocols"]' in _LOOKUP_HINT
    assert "limit 1..16" in _LOOKUP_HINT
