"""Empty abstention preserves an explicit no-allocation choice; not action coverage."""
import copy
import json
from dataclasses import replace
from trex.identity import digest
from unittest.mock import MagicMock
import pytest
from trex import supervisor, live_tick
from trex.schemas import LLMCallRecord
from trex.tests.fixtures.campaign_control import bridge, campaign, action  # noqa: F401
from trex.tests.fixtures.output_contract_v2 import profile, response


def empty_abstention():
    return {"abstain": True, "confidence": .72,
            "mode_mixture": {"exploit": 0, "rescue": 0, "explore": 0},
            "candidate_decisions": [], "actions": [],
            "rationale": "All work is complete; retain the budget for later generation."}


@pytest.mark.parametrize("goal", ["target_frame_campaign", "structural_campaign"])
@pytest.mark.parametrize("compact", [False, True])
def test_empty_abstention_preserves_zero_allocation_without_repair(campaign, monkeypatch, goal, compact):
    _, evidence = campaign
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", goal)
    context = copy.deepcopy(evidence.task_context)
    context["profile"] = goal  # Synthetic role-routing fixture, not target qualification.
    context["context_sha256"] = digest({k: v for k, v in context.items() if k != "context_sha256"})
    evidence = replace(evidence, task_context=context)
    if compact:
        evidence = profile(evidence)
    obj = empty_abstention()
    client = MagicMock()
    client.chat.return_value = response(obj)
    monkeypatch.setattr(supervisor, "create_client", lambda *a, **k: client)
    out = supervisor.call_supervisor(evidence, [], [])
    assert out.valid and out.abstain, out.fail_reason
    assert out.candidate_decisions == [] and out.actions == []
    assert out.mode_mixture == {}
    assert json.loads(out.raw_text) == obj
    assert client.chat.call_count == 1
    assert "schema_repair" not in out.usage


def test_empty_abstention_in_actual_control_tick_never_dispatches_or_counts_fallback(campaign, monkeypatch):
    adapter, _ = campaign
    client = MagicMock()
    client.chat.return_value = response(empty_abstention())
    monkeypatch.setattr(supervisor, "create_client", lambda *a, **k: client)
    monkeypatch.setattr(live_tick, "call_planner", lambda *a, **k: pytest.fail("No Planner in control-only tick"))
    result = live_tick.run_live_tick(adapter.archive, adapter.target, tick_id="empty_abstain", tick_id_int=2,
        elapsed_wall_h=.01, remaining_wall_h=1, available_slots_override=0, control_review_only=True)
    call = list(adapter.archive.iter_records(LLMCallRecord))[-1]
    assert call.parse_status == "ok" and call.abstain
    assert result["valid"] and result["abstain"]
    assert not call.fallback_triggered
    assert result["applied_action_count"] == 0
    assert client.chat.call_count == 1


@pytest.mark.parametrize("decisions,reason", [([{}], "missing:candidate_id"), (None, "candidate_decisions_not_list")])
def test_malformed_decisions_still_rejected(campaign, decisions, reason):
    obj = empty_abstention(); obj["candidate_decisions"] = decisions
    valid, why = supervisor._validate_schema(obj, set())
    assert not valid and reason in why


def test_control_action_does_not_require_an_unused_mixture(campaign):
    _, evidence = campaign
    obj = empty_abstention()
    obj.pop("mode_mixture")
    # A control action without a candidate.
    obj["actions"] = [action(evidence, None, verb="stop", kind="batch", local="g")]
    assert supervisor._validate_schema(obj, set()) == (True, "")


def test_noncampaign_legacy_zero_sum_stays_invalid(monkeypatch):
    monkeypatch.delenv("TREX_CAMPAIGN_GOAL_PROFILE", raising=False)
    obj = empty_abstention()
    before = copy.deepcopy(obj)
    assert supervisor._validate_schema(obj, set()) == (True, "")
    assert obj == before and obj["candidate_decisions"] == [] and obj["actions"] == []
