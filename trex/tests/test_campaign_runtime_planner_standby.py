"""The Planner's view states the standby launches the Supervisor may keep."""
import json

import pytest

from trex.execution.campaign_runtime import (DECISION_INSTRUCTION, PLANNER_STANDBY_INSTRUCTION, decision_instruction,
                                             planner_decision_instruction, standby_slots_offered)
from trex.tests.fixtures.context_blocks import _body


@pytest.fixture
def modern(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.delenv('TREX_CROSS_CAMPAIGN_MEMORY', raising=False)


def test_planner_text_exists_only_for_an_exact_standby_instruction():
    assert standby_slots_offered(decision_instruction(0)) == 0
    assert planner_decision_instruction(DECISION_INSTRUCTION) is None
    assert planner_decision_instruction(None) is None
    for n in (1, 3, 7):
        assert standby_slots_offered(decision_instruction(n)) == n
        assert planner_decision_instruction(decision_instruction(n)) == PLANNER_STANDBY_INSTRUCTION.format(n=n)
    # A text that is not exactly decision_instruction(n) offers nothing.
    assert planner_decision_instruction(decision_instruction(3) + ' extra') is None
    assert planner_decision_instruction(decision_instruction(3).replace('up to 3', 'up to 0')) is None


def test_planner_text_states_the_mechanics_and_keeps_the_card_limit():
    text = planner_decision_instruction(decision_instruction(3))
    assert 'up to 3 additional GPU workers' in text
    assert 'Funded options remain available across decisions' in text
    assert 'At most four cards still applies.' in text
    assert 'task_context.standby_requested' in text
    assert 'Leave standby empty if the next experiment needs pending results.' in text
    assert 'You may approve none.' in decision_instruction(3)


def _packed(role, instruction):
    from trex.llm.context_packing import pack_request
    (body, system) = _body(role)
    if instruction is not None:
        body['task_context']['decision_instruction'] = instruction
    request = pack_request(body, system, max_bytes=10 ** 7, role=role)
    return json.loads(request['validation_payload'])['task_context'], system


@pytest.mark.parametrize('n', [1, 3])
def test_planner_view_carries_the_planner_standby_text_and_supervisor_view_is_unchanged(modern, n):
    instruction = decision_instruction(n)
    (planner, planner_system) = _packed('planner', instruction)
    assert planner['decision_instruction'] == PLANNER_STANDBY_INSTRUCTION.format(n=n)
    assert DECISION_INSTRUCTION not in planner['decision_instruction']
    (supervisor, supervisor_system) = _packed('supervisor', instruction)
    assert supervisor['decision_instruction'] == instruction
    # The system prompts do not depend on standby.
    assert (planner_system, supervisor_system) == (_body('planner')[1], _body('supervisor')[1])


def test_planner_view_without_standby_is_unchanged(modern):
    (planner, _) = _packed('planner', decision_instruction(0))
    assert 'decision_instruction' not in planner
