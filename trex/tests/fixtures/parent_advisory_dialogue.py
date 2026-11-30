"""Fixtures and helpers that ``test_parent_advisory_dialogue.py`` shares with other test modules."""

from copy import deepcopy
from dataclasses import replace
from unittest.mock import MagicMock
from trex import campaign_contract, planner, supervisor
from trex.execution import campaign_runtime as runtime
from trex.identity import digest
from trex.tests.fixtures.campaign_control import action, campaign, card
from trex.tests.test_dependency_redecision import final, gated
from trex.tests.fixtures.output_compaction import compact_output
from trex.tests.fixtures.output_contract_v2 import response
from trex.tests.fixtures.parent_advisory_retention import advisory
from trex.tests.fixtures.target_neutral_campaign import target_campaign


def prepared(campaign, target_campaign, status="complete"):
    adapter, evidence = campaign
    target_campaign(adapter.target.target_id)
    evidence = gated(replace(evidence, task_context=runtime.project(adapter, evidence, slots=2)))
    context = deepcopy(evidence.task_context)
    context["context_efficiency_profile"] = "goal_context"
    context["advisory_observations"] = {"items": [], "total": 1, "shown": 0}
    if status is not None:
        item = advisory(status)
        item["detail_ref"]["archive_id"] = context["archive_id"]
        context["input_rows"][0]["advisory"] = [item]
    context["context_sha256"] = digest({k: v for k, v in context.items() if k != "context_sha256"})
    return replace(evidence, task_context=context)


def role_call(role, evidence, monkeypatch, *, redecide):
    client = MagicMock()
    if role == "planner":
        first = final(card(evidence))
        second = deepcopy(first)
        second["cards"][0]["proposals"][0]["config_delta"]["num_sequences"] = 3
        second["cards"][0]["description"] = "The existing comparison motivates a different sequence count."
        client.chat.side_effect = [response(first), response(second)] if redecide else [response(first)]
        monkeypatch.setattr(planner, "create_client", lambda *a, **kw: client)
        output = planner.call_planner(evidence, [], [], tick_id_int=1)
    else:
        h = planner._materialize_cards(final(card(evidence)), target_id=evidence.target_id, tick_id=1)[0]
        candidates = campaign_contract.build_candidates([h], evidence)
        first = compact_output(candidates[0].candidate_id)
        first["actions"] = [action(evidence, candidates[0], budget=.1)]
        second = deepcopy(first)
        second["actions"][0]["resource_increment"]["gpu_h"] = .2
        client.chat.side_effect = [response(first), response(second)] if redecide else [response(first)]
        monkeypatch.setattr(supervisor, "create_client", lambda *a, **kw: client)
        output = supervisor.call_supervisor(evidence, [h], candidates,
            cfg=supervisor.SupervisorCallConfig())
    return output, client
