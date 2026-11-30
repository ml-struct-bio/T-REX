"""Fixtures and helpers that ``test_unified_target_delivery.py`` shares with other test modules."""

import json
from trex.decision_context import core_view
from trex.llm import context_packing as packing


def _force_stage(monkeypatch, module, role, stage):
    if stage == "full":
        return
    original = module.build_user_prompt
    def rendered(*args, **kwargs):
        body = json.loads(original(*args, **kwargs))
        body["task_context"] = core_view(body["task_context"], supervisor=role == "supervisor")
        packing._core_evidence(body)
        if stage == "emergency":
            packing._core_minimum(body)
            packing._core_emergency(body)
        return json.dumps(body)
    monkeypatch.setattr(module, "build_user_prompt", rendered)
