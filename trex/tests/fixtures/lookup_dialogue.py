"""Fixtures and helpers that ``test_lookup_dialogue.py`` shares with other test modules."""

import json
from trex.llm.base import LLMResponse
from trex.tests.fixtures.campaign_control import campaign, bridge, card


def reply(obj):
    return LLMResponse(text=json.dumps(obj), usage={"resolved_model_status": "verified",
        "resolved_models": ["fixture_model"], "input_tokens": 10, "output_tokens": 4,
        "cost_usd": None, "attempt_count": 1})


def request(evidence, refs=None):
    ctx = evidence.task_context
    return {"snapshot_id": ctx["snapshot_id"], "needs_context_refs": refs or [ctx["input_rows"][0]["ref"]],
            "rationale": "Inspect exact provenance before selecting a parent"}


def final_card(evidence):
    return {"abstain": False, "confidence": .7, "cards": [card(evidence)], "rationale": "fixture evidence"}
