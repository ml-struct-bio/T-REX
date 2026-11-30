"""Fixtures and helpers that ``test_output_contract_v2.py`` shares with other test modules."""

import copy
import json
from dataclasses import replace
from unittest.mock import MagicMock
from trex import planner
from trex.context_profiles import EXPLICIT_EXPLANATION
from trex.identity import digest
from trex.llm.base import LLMResponse


def profile(evidence):
    ctx = copy.deepcopy(evidence.task_context)
    ctx['output_profile'] = EXPLICIT_EXPLANATION
    ctx['context_sha256'] = digest({k: v for (k, v) in ctx.items() if k != 'context_sha256'})
    return replace(evidence, task_context=ctx)


def response(obj):
    return LLMResponse(text=json.dumps(obj), usage={'resolved_model_status': 'verified'})


def planner_call(evidence, cards, monkeypatch):
    raw = {'abstain': False, 'confidence': 0.8, 'cards': cards, 'rationale': ''}
    client = MagicMock()
    client.chat.return_value = response(raw)
    monkeypatch.setattr(planner, 'create_client', lambda *a, **kw: client)
    return (planner.call_planner(evidence, [], [], tick_id_int=1), raw, client)
