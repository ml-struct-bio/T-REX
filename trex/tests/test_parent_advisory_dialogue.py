"""Existing parent observations reach fresh role decisions with bounded recovery.

The archive/campaign and role calls are real; providers and advisory facts are
synthetic. No predictor, native method or biological performance is qualified.
"""
from copy import deepcopy
from dataclasses import replace
import json
import socket
from unittest.mock import MagicMock

import pytest

from trex import campaign_contract, planner, supervisor
from trex import decision_dependencies as dep
from trex.execution import campaign_runtime as runtime
from trex.identity import digest
pass
from trex.llm import lookup_dialogue
from trex.tests.fixtures.campaign_control import action, bridge, campaign, card
from trex.tests.test_dependency_redecision import final, gated
from trex.tests.fixtures.output_compaction import compact_output
from trex.tests.fixtures.output_contract_v2 import response
from trex.tests.fixtures.parent_advisory_retention import advisory
from trex.tests.fixtures.target_neutral_campaign import target_campaign


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("Advisory feedback regression must not call the network")
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)


from trex.tests.fixtures.parent_advisory_dialogue import prepared, role_call  # noqa: F401


def strip_observation(monkeypatch, module, *, globally_shown=False):
    original = module.build_user_prompt
    def prompt(*args, **kwargs):
        body = json.loads(original(*args, **kwargs))
        observations = []
        for row in body["task_context"].get("input_rows") or []:
            observations.extend(row.pop("advisory", []))
        if globally_shown:
            body["task_context"]["advisory_observations"] = {"items": observations}
        return json.dumps(body)
    monkeypatch.setattr(module, "build_user_prompt", prompt)


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_missing_parent_observation_causes_fresh_role_choice(campaign, target_campaign, monkeypatch, role):
    evidence = prepared(campaign, target_campaign)
    source = deepcopy(evidence.task_context)
    strip_observation(monkeypatch, planner if role == "planner" else supervisor)
    output, client = role_call(role, evidence, monkeypatch, redecide=True)
    assert output.valid, output.fail_reason
    assert client.chat.call_count == 2
    first = json.loads(client.chat.call_args_list[0].args[0][0]["content"])
    second = json.loads(client.chat.call_args_list[1].args[0][0]["content"])
    assert all("advisory" not in row for row in first["task_context"]["input_rows"])
    assert second[dep.KEY]["rows"][0]["facts"]["advisory"] == [
        {**item, "kind": (item["kind"])}
        for item in source["input_rows"][0]["advisory"]]
    assert second["context_lookup_rounds_remaining"] == 1
    assert output.usage["context_calls"][0]["dependency_redecision_required"]
    assert all(p["eligible"] for p in output.usage["decision_dependencies"]["proposals"])
    if role == "planner":
        assert campaign_contract.build_candidates(output.cards, evidence)[0].config_delta["num_sequences"] == 3
    else:
        assert output.actions[0]["resource_increment"]["gpu_h"] == .2
    assert evidence.task_context == source


@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("status", [None, "complete", "pending", "failed", "incomplete"])
def test_shown_or_absent_observations_need_no_extra_call(campaign, target_campaign, monkeypatch, role, status):
    evidence = prepared(campaign, target_campaign, status)
    source = deepcopy(evidence.task_context)
    output, client = role_call(role, evidence, monkeypatch, redecide=False)
    assert output.valid, output.fail_reason
    assert client.chat.call_count == 1
    assert all(p["eligible"] for p in output.usage["decision_dependencies"]["proposals"])
    sent = json.loads(client.chat.call_args.args[0][0]["content"])
    if status is None:
        assert all(not row.get("advisory") for row in sent["task_context"]["input_rows"])
    else:
        assert sent["task_context"]["input_rows"][0]["advisory"] == [
            {**item, "kind": (item["kind"])}
            for item in source["input_rows"][0]["advisory"]]
    assert evidence.task_context == source


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_exact_global_observation_avoids_duplicate_role_call(campaign, target_campaign, monkeypatch, role):
    evidence = prepared(campaign, target_campaign)
    strip_observation(monkeypatch, planner if role == "planner" else supervisor, globally_shown=True)
    output, client = role_call(role, evidence, monkeypatch, redecide=False)
    assert output.valid, output.fail_reason
    assert client.chat.call_count == 1
    assert all(p["eligible"] for p in output.usage["decision_dependencies"]["proposals"])
    sent = json.loads(client.chat.call_args.args[0][0]["content"])
    assert "advisory" not in sent["task_context"]["input_rows"][0]
    assert sent["task_context"]["advisory_observations"]["items"] == [
        {**item, "kind": (item["kind"])}
        for item in evidence.task_context["input_rows"][0]["advisory"]]


def test_exhausted_lookup_defers_only_parent_needing_observation(campaign, target_campaign, monkeypatch):
    from trex.schemas import ResultRecord, hypothesis_comparison_refs
    adapter, evidence = campaign
    original = next(adapter.archive.iter_records(ResultRecord))
    adapter.archive.append(replace(original, result_id="independent-parent"))
    evidence = prepared((adapter, evidence), target_campaign)
    context = evidence.task_context
    assert len(context["input_rows"]) == 2
    blocked = card(evidence)
    other_ref = context["input_rows"][1]["ref"]
    independent = deepcopy(blocked)
    independent["comparison_refs"] = [{"ref": other_ref}]
    independent["proposals"][0]["execution_parent_ref"] = other_ref
    value = final(blocked)
    value["cards"].append(independent)
    strip_observation(monkeypatch, planner)
    client = MagicMock()
    client.chat.return_value = response(value)
    monkeypatch.setattr(planner, "create_client", lambda *a, **kw: client)
    monkeypatch.setitem(lookup_dialogue.LIMITS, "max_lookup_rounds", 0)
    output = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert output.valid and len(output.cards) == 1, output.fail_reason
    assert hypothesis_comparison_refs(output.cards[0]) == [other_ref]
    assert output.usage["dependency_deferrals"]["reason"] == "lookup_budget_exhausted"
    assert client.chat.call_count == 1
    assert len(json.loads(output.raw_text)["cards"]) == 2
