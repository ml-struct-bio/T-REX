"""Presentation aliases cannot hide already supplied decision dependencies."""
from copy import deepcopy
import json

import pytest

from trex import decision_dependencies as dep
from trex.identity import digest
pass
from trex.tests.fixtures.campaign_control import campaign, bridge
from trex.tests.fixtures.parent_advisory_dialogue import prepared, role_call
from trex.tests.fixtures.parent_advisory_retention import source_context, decision
from trex.tests.fixtures.target_neutral_campaign import target_campaign


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_actual_role_uses_public_advisory_facts_without_an_unnecessary_second_call(
        campaign, target_campaign, monkeypatch, role):
    evidence = prepared(campaign, target_campaign, "incomplete")
    original = deepcopy(evidence.task_context)
    output, client = role_call(role, evidence, monkeypatch, redecide=False)
    assert output.valid, output.fail_reason
    assert client.chat.call_count == 1
    assert all(row["eligible"] for row in output.usage["decision_dependencies"]["proposals"])
    sent = json.loads(client.chat.call_args.args[0][0]["content"])
    assert sent["task_context"]["input_rows"][0]["advisory"][0]["kind"] == "complex_prediction"
    assert evidence.task_context == original


@pytest.mark.parametrize("status", ["complete", "pending", "failed", "incomplete"])
def test_raw_and_public_inline_facts_have_identical_coverage_and_original_wire_hash(status):
    context, row = source_context(status)
    row["requested_interpretation"] = {"meaning": "Inspect the canonical L row before another observation."}
    body = {"task_context": deepcopy(context)}
    before = deepcopy(body)
    for value in (body, deepcopy(body)):
        assessment = dep.assess(decision(row), role="planner", context=context, payload=json.dumps(value))
        assert assessment["proposals"][0]["eligible"]
        assert assessment["effective_view_sha256"] == digest(value)
    assert body == before


def test_public_global_advisory_alternative_is_used_without_changing_exact_refs():
    context, row = source_context("failed")
    shown = deepcopy(row)
    advisory = shown.pop("advisory")
    body = deepcopy({"task_context": {"input_rows": [shown],
                       "advisory_observations": {"items": advisory}}})
    original = deepcopy(body)
    result = dep.assess(decision(row), role="planner", context=context, payload=json.dumps(body))
    assert result["proposals"][0]["eligible"]
    assert body == original
