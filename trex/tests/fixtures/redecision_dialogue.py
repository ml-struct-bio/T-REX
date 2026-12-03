"""A real Planner role call whose first answer needs one dependency re-decision.

The first answer cites a parent whose execution history the view did not carry (rows
hidden), so the controller adds that component and asks once more: the re-decision is
the dialogue's second provider call. A mock provider and a controllable monotonic clock.
"""
import copy
import json
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

from trex import planner
from trex.context_profiles import SHARED_EVIDENCE
from trex.identity import digest
from trex.llm import role_dialogue as dialogue
from trex.tests.fixtures.campaign_control import card
from trex.tests.fixtures.output_contract_v2 import profile
from trex.tests.fixtures.role_dialogue import reply

TIMEOUT_S = 100.0


def gated(evidence):
    """The ``test_dependency_redecision`` setup: shared evidence and a parent with partial history."""
    evidence = profile(evidence)
    context = copy.deepcopy(evidence.task_context)
    context["context_efficiency_profile"] = SHARED_EVIDENCE
    context["input_rows"][0]["execution_history"] = {"dispatched_batches": 3,
                                                     "observation_status_counts": {"incomplete": 2, "pending": 1}}
    context["parent_history_coverage"] = {"status": "partial", "missing_obligations": 1}
    context["context_sha256"] = digest({k: v for k, v in context.items() if k != "context_sha256"})
    return replace(evidence, task_context=context)


def hide_rows(monkeypatch):
    original = planner.build_user_prompt

    def prompt(*args, **kwargs):
        body = json.loads(original(*args, **kwargs))
        body["task_context"]["input_rows"] = []
        body["task_context"].pop("input_row_index", None)
        return json.dumps(body)
    monkeypatch.setattr(planner, "build_user_prompt", prompt)


def final(value):
    return {"abstain": False, "confidence": 0.8, "cards": [value], "rationale": ""}


def plan_with_redecision(campaign, monkeypatch, second, *, first_s=0.0, recover=True, timeout_s=TIMEOUT_S,
                         pack=None, first_status="verified", before_each=None):
    """``second(clock, evidence, blocked)`` answers (or fails) the re-decision call.

    ``first_s`` = seconds the first call takes. Returns ``(out, client, created)``;
    ``created`` holds the keyword arguments of every ``create_client`` call;
    ``before_each(number)`` runs at the start of every provider chat (1 = first).
    """
    _, evidence = campaign
    evidence = gated(evidence)
    hide_rows(monkeypatch)
    clock = {"now": 1000.0, "begun": 1000.0}
    monkeypatch.setattr(dialogue, "_recovering", lambda: recover)
    monkeypatch.setattr(dialogue, "time", SimpleNamespace(monotonic=lambda: clock["now"], time=time.time))
    if pack is not None:
        real = dialogue.pack_request
        monkeypatch.setattr(dialogue, "pack_request", lambda *a, **k: pack(clock) or real(*a, **k))
    blocked = card(evidence)
    client, created = MagicMock(), []

    def answer(messages, **kwargs):
        if before_each is not None:
            before_each(client.chat.call_count)
        if client.chat.call_count == 1:
            clock["now"] += first_s
            first = reply(final(blocked))
            first.usage["resolved_model_status"] = first_status
            return first
        return second(clock, evidence, blocked)

    client.chat.side_effect = answer
    monkeypatch.setattr(planner, "create_client", lambda *a, **kw: created.append(kw) or client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1, cfg=planner.PlannerCallConfig(timeout_s=timeout_s))
    return out, client, created
