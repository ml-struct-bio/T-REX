"""Fixtures and helpers that ``test_dependency_local_failure.py`` shares with other test modules."""

import copy
import json
from dataclasses import replace
from trex.identity import digest
from trex.tests.fixtures.campaign_control import campaign, card
from trex.tests.test_dependency_redecision import gated
from trex.tests.fixtures.output_contract_v2 import profile


def modern_view(evidence, monkeypatch):
    from dataclasses import replace
    from trex.identity import digest
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    ctx = copy.deepcopy(evidence.task_context)
    ctx['profile'] = 'structural_campaign'
    ctx['context_sha256'] = digest({k: v for k, v in ctx.items() if k != 'context_sha256'})
    return profile(replace(evidence, task_context=ctx))


def two_parents(campaign, monkeypatch, module, aliases):
    from trex.schemas import ResultRecord
    from trex.execution import campaign_runtime as runtime
    adapter, evidence = campaign
    original = next(adapter.archive.iter_records(ResultRecord))
    adapter.archive.append(replace(original, result_id="independent_parent"))
    evidence = gated(modern_view(replace(evidence, task_context=runtime.project(adapter, evidence)), monkeypatch))
    if aliases:
        from trex.tests.fixtures.reference_transport_runtime import aliased
        evidence = aliased(evidence)
    prompt = module.build_user_prompt
    def visible(*args, **kwargs):
        body = json.loads(prompt(*args, **kwargs))
        body["task_context"]["input_rows"] = [r for r in body["task_context"]["input_rows"]
            if r["ref"]["local_id"] == "independent_parent"]
        body["task_context"].pop("input_row_index", None)
        return json.dumps(body)
    monkeypatch.setattr(module, "build_user_prompt", visible)
    blocked = card(evidence)
    good = copy.deepcopy(blocked)
    good["comparison_refs"] = [{"ref": r["ref"]} for r in evidence.task_context["input_rows"]
        if r["ref"]["local_id"] == "independent_parent"]
    good["proposals"][0]["execution_parent_ref"] = good["comparison_refs"][0]["ref"]
    return adapter, evidence, blocked, good
