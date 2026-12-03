"""A role that uses up its own shared dialogue time is a timeout, not a provider failure.

Only a provider/call error makes the next planning tick retry the whole cycle; a
Supervisor that used up its own time does not restart a valid Planner.
"""
import time
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from trex import controller, supervisor
from trex.execution import campaign_runtime as runtime
from trex.llm import role_dialogue as dialogue
from trex.llm.call_outcome import ROLE_CYCLE, call_failure_reason
from trex.schemas import PlannerOutput, SupervisorOutput
from trex.tests.fixtures.role_dialogue import reply, request
from trex.tests.fixtures.campaign_control import action, bridge, campaign, card  # noqa: F401
from trex.tests.fixtures.tranche_loop_async import VALID, harness  # noqa: F401

from trex.tests.fixtures.simple_controller_role_time import TIMEOUT_S, _supervise  # noqa: F401


SUPERVISOR_TIMEOUT = {**VALID, "supervisor": {"valid": False},
                      "fallback_reason": "timeout:ContextRequestError:Role time budget exhausted during packing"}


def test_provider_timeout_within_role_time_remains_a_call_error(campaign, monkeypatch):
    def provider(clock, evidence):
        raise TimeoutError("fixture provider timeout")

    out, client, _ = _supervise(campaign, monkeypatch, provider)
    assert client.chat.call_count == 1
    assert out.fail_reason.startswith("call_error:") and "timeout_scope" not in out.usage, out.fail_reason


def test_failure_reason_names_role_time_only_from_its_scope():
    role_time = dialogue.ContextRequestError("x", {"timeout_scope": ROLE_CYCLE}, failure_kind="timeout")
    assert call_failure_reason(role_time).startswith("timeout:ContextRequestError:")
    assert call_failure_reason(OSError("network")) == "call_error:OSError:network"
    provider = dialogue.ContextRequestError("y", {"timeout_scope": "call_timeout"}, failure_kind="timeout")
    assert call_failure_reason(provider).startswith("call_error:")


@pytest.mark.parametrize("summary, transport", [
    (SUPERVISOR_TIMEOUT, False),
    ({**VALID, "supervisor": {"valid": False}, "fallback_reason": "call_error:OSError:x"}, True),
    ({**VALID, "planner": {"valid": False, "fail_reason": "timeout:ContextRequestError:x"}}, True),
    ({**VALID, "planner": {"valid": False, "fail_reason": "call_error:TimeoutError:x"}}, True),
], ids=["supervisor_role_time", "supervisor_provider", "planner_role_time", "planner_provider"])
def test_only_provider_errors_or_planner_without_output_retry(summary, transport):
    assert controller._decision_transport_failed(summary) is transport
    assert controller._zero_approval_hold_applies(summary) is (summary["planner"]["valid"] and not transport)


def test_supervisor_role_time_does_not_restart_the_planner(harness):
    harness.release.set()
    harness.calls["outcome"], harness.calls["summary"] = "nothing", SUPERVISOR_TIMEOUT
    loop = harness.make("sync")
    loop._iteration()
    assert loop.planning_hold is not None and loop.retry_planning_at == 0.
    loop._iteration()
    assert loop.round_id == 1, "no new Planner call while the planning signature is unchanged"


def test_rewrite_that_uses_up_role_time_holds_planning(campaign, monkeypatch):
    from trex import live_tick
    from trex.planner import _materialize_cards
    adapter, _ = campaign
    supervised = []

    def planner(evidence, **kwargs):
        hypothesis = _materialize_cards({"cards": [card(evidence)]}, target_id=evidence.target_id, tick_id=1)[0]
        return PlannerOutput(True, False,  None, [hypothesis], "fixture", "{}", {"resolved_model_status": "verified"})

    def supervise(evidence, hypotheses, candidates, **kwargs):
        supervised.append(evidence)
        if len(supervised) == 1:  # rejected as a whole: the cycle's one rewrite follows
            # An unknown subject.
            bad = action(evidence, None, verb="stop", kind="batch", local="no-such-batch")
            return SupervisorOutput(True, False,  None, {}, [], "fixture", "{}",
                                    {"resolved_model_status": "verified"}, [bad])
        exc = dialogue.ContextRequestError("Role time budget exhausted during packing",
                                           {"timeout_scope": ROLE_CYCLE}, failure_kind="timeout")
        return SupervisorOutput(False, False,  call_failure_reason(exc), {}, [], "", "",
                                {"resolved_model_status": "verified", **exc.usage}, [])

    monkeypatch.setattr(live_tick, "call_planner", planner)
    monkeypatch.setattr(live_tick, "call_supervisor", supervise)
    summary = live_tick.run_live_tick(adapter.archive, adapter.target, tick_id="role-time", tick_id_int=1,
                                      elapsed_wall_h=.01, remaining_wall_h=1, available_slots_override=1)
    assert len(supervised) == 2, "exactly one rewrite in the Supervisor cycle"
    assert summary["planner"]["valid"] and summary["fallback_reason"].startswith("timeout:")
    assert not controller._decision_transport_failed(summary)
    assert controller._zero_approval_hold_applies(summary)


def test_an_unpackable_first_request_is_recorded_as_unsent(campaign, monkeypatch, tmp_path):
    """A context_ceiling before any provider call has no wire input."""
    import json
    from trex import planner
    _, evidence = campaign
    monkeypatch.setattr(dialogue, "_recovering", lambda: True)
    monkeypatch.setenv("TREX_LLM_AUDIT_DIR", str(tmp_path / "inputs"))
    body = json.loads(planner.build_user_prompt(evidence, [], []))
    body["task_context"]["mandatory_blob"] = "x" * 200000
    factory = MagicMock()
    with pytest.raises(dialogue.ContextRequestError) as caught:
        dialogue.chat(evidence=evidence, user_payload=json.dumps(body), system_prompt=planner.planner_system_prompt(),
                      cfg=planner.PlannerCallConfig(), create_client=factory, parse_json=planner._extract_json)
    usage = caught.value.usage
    assert factory.call_count == 0 and usage["failure_kind"] == "context_ceiling"
    assert "input_artifact" not in usage and usage["unsent_input_artifact"]["sha256"]


@pytest.mark.parametrize("after_lookup", [False], ids=["first_input"])
def test_campaign_deadline_before_chat_preserves_actual_wire(campaign, monkeypatch, tmp_path, after_lookup):
    """The campaign clock can close during packing, before a client exists."""
    from trex import planner
    _, evidence = campaign
    monkeypatch.setattr(dialogue, "_recovering", lambda: True)
    monkeypatch.setenv("TREX_LLM_AUDIT_DIR", str(tmp_path / "inputs"))
    packs = []
    real = dialogue.pack_request

    def pack(*args, **kwargs):
        packed = real(*args, **kwargs)
        packs.append(packed)
        if len(packs) == 1 + int(after_lookup):
            monkeypatch.setenv("TREX_PLANNING_DEADLINE_EPOCH", str(time.time() - 1))
        return packed

    monkeypatch.setattr(dialogue, "pack_request", pack)
    client, factory = MagicMock(), MagicMock()
    client.chat.return_value = reply(request(evidence))
    factory.return_value = client
    adapter, _ = campaign
    with pytest.raises(dialogue.ContextRequestError, match="PlanningDeadlineReached") as caught:
        dialogue.chat(evidence=evidence, user_payload=planner.build_user_prompt(evidence, [], []),
                      system_prompt=planner.planner_system_prompt(), cfg=planner.PlannerCallConfig(),
                      create_client=factory, parse_json=planner._extract_json)
    usage = caught.value.usage
    assert factory.call_count == client.chat.call_count == int(after_lookup)
    assert len(usage["context_calls"]) == int(after_lookup)
    assert usage["unsent_input_artifact"]["sha256"]
    if after_lookup:
        sent = usage["context_calls"][-1]
        for key in ("input_artifact", "unpacked_input_artifact", "context_packing", "evidence_exposure"):
            assert usage.get(key) == sent.get(key)
        assert usage["input_artifact"] != usage["unsent_input_artifact"]
        assert usage["attempt_count"] == 1 and usage["input_tokens"] == 10
    else:
        assert "input_artifact" not in usage and "context_packing" not in usage
        assert not usage.get("attempt_count")


# REWRITE alternatives of (4)-69..73 and (4)-68[after_sent_input]: the second call is a dependency
# re-decision. A re-decision that cannot run returns the first answer's supported proposals with a
# typed deferral reason; it is not a ROLE_CYCLE timeout of the role call.
class ProviderProcessTimeout(TimeoutError):
    usage = {"failure_kind": "timeout", "timeout_scope": "provider_process"}


def _never(clock, evidence, blocked):
    raise AssertionError("no re-decision provider call")


def test_role_time_used_up_before_a_redecision_keeps_only_supported_proposals(campaign, monkeypatch):
    from trex.tests.fixtures.redecision_dialogue import plan_with_redecision
    out, client, _ = plan_with_redecision(campaign, monkeypatch, _never,
                                          first_s=dialogue.DIALOGUE_CALLS * TIMEOUT_S + 1.0)
    assert client.chat.call_count == 1 and out.cards == []
    assert out.usage["dependency_deferrals"]["reason"] == "role_time_budget_exhausted"
    assert not (out.fail_reason or "").startswith("timeout:") and out.usage.get("timeout_scope") != ROLE_CYCLE


@pytest.mark.parametrize("reaches_deadline", [True, False], ids=["at_role_deadline", "before_role_deadline"])
def test_a_redecision_provider_timeout_is_a_typed_redecision_timeout(campaign, monkeypatch, reaches_deadline):
    from trex.tests.fixtures.redecision_dialogue import plan_with_redecision

    def second(clock, evidence, blocked):
        if reaches_deadline:
            clock["now"] = clock["begun"] + dialogue.DIALOGUE_CALLS * TIMEOUT_S
        raise ProviderProcessTimeout("fixture provider timeout")

    out, client, created = plan_with_redecision(campaign, monkeypatch, second,
                                                first_s=dialogue.DIALOGUE_CALLS * TIMEOUT_S - 10.0)
    assert client.chat.call_count == 2 and created[-1]["timeout"] <= 10.0
    assert out.cards == [] and out.usage["dependency_deferrals"]["reason"] == "redecision_timeout"
    attempted = out.usage["context_calls"][-1]
    assert attempted["failure_kind"] == "timeout" and attempted["raw_response"] is None
    assert attempted["usage"]["timeout_scope"] == "provider_process", "the provider's own scope is kept"
    assert out.usage.get("timeout_scope") != ROLE_CYCLE
    assert out.usage["input_artifact"] == out.usage["context_calls"][0]["input_artifact"]


def test_role_time_used_up_by_packing_a_redecision_makes_no_provider_attempt(campaign, monkeypatch):
    from trex.tests.fixtures.redecision_dialogue import plan_with_redecision
    packs = []

    def pack(clock):
        packs.append(clock["now"])
        if len(packs) == 2:  # packing the re-decision request crosses the role deadline
            clock["now"] += 1.0

    out, client, _ = plan_with_redecision(campaign, monkeypatch, _never, pack=pack,
                                          first_s=dialogue.DIALOGUE_CALLS * TIMEOUT_S - .5)
    assert client.chat.call_count == 1, "no provider attempt after the role time ended"
    assert out.usage["dependency_deferrals"]["reason"] == "role_time_budget_exhausted"
    assert out.usage["attempt_count"] == 1 and out.usage["input_tokens"] == 10
    sent = out.usage["context_calls"][-1]
    assert len(out.usage["context_calls"]) == 1
    assert out.usage["input_artifact"] == sent["input_artifact"]
    assert out.usage["context_packing"] == sent["context_packing"]
    assert "unsent_input_artifact" not in out.usage


def test_legacy_profile_redecision_after_role_time_keeps_its_recorded_form(campaign, monkeypatch):
    from trex.tests.fixtures.redecision_dialogue import plan_with_redecision
    out, client, _ = plan_with_redecision(campaign, monkeypatch, _never, recover=False, first_s=TIMEOUT_S + 1.0)
    assert client.chat.call_count == 1 and out.cards == []
    assert out.usage["dependency_deferrals"]["reason"] == "role_time_budget_exhausted"
    assert "timeout_scope" not in out.usage and "dialogue_budget" not in out.usage


def test_campaign_deadline_while_packing_a_redecision_preserves_the_sent_wire(campaign, monkeypatch, tmp_path):
    """The campaign clock closes while the re-decision request is packed, before a client exists."""
    import json
    from trex import planner
    from trex.tests.fixtures.redecision_dialogue import final, gated
    _, evidence = campaign
    evidence = gated(evidence)
    monkeypatch.setattr(dialogue, "_recovering", lambda: True)
    monkeypatch.setenv("TREX_LLM_AUDIT_DIR", str(tmp_path / "inputs"))
    monkeypatch.delenv("TREX_PLANNING_DEADLINE_EPOCH", raising=False)
    packs = []
    real = dialogue.pack_request

    def pack(*args, **kwargs):
        packed = real(*args, **kwargs)
        packs.append(packed)
        if len(packs) == 2:
            monkeypatch.setenv("TREX_PLANNING_DEADLINE_EPOCH", str(time.time() - 1))
        return packed

    monkeypatch.setattr(dialogue, "pack_request", pack)
    body = json.loads(planner.build_user_prompt(evidence, [], []))
    body["task_context"]["input_rows"] = []
    body["task_context"].pop("input_row_index", None)
    client, factory = MagicMock(), MagicMock()
    client.chat.return_value = reply(final(card(evidence)))
    factory.return_value = client
    with pytest.raises(dialogue.ContextRequestError, match="PlanningDeadlineReached") as caught:
        dialogue.chat(evidence=evidence, user_payload=json.dumps(body),
                      system_prompt=planner.planner_system_prompt(), cfg=planner.PlannerCallConfig(),
                      create_client=factory, parse_json=planner._extract_json, role="planner")
    usage = caught.value.usage
    assert len(packs) == 2 and factory.call_count == client.chat.call_count == 1
    assert len(usage["context_calls"]) == 1 and usage["context_calls"][0]["dependency_redecision_required"]
    sent = usage["context_calls"][-1]
    for key in ("input_artifact", "unpacked_input_artifact", "context_packing", "evidence_exposure"):
        assert usage.get(key) == sent.get(key)
    assert usage["unsent_input_artifact"]["sha256"] and usage["input_artifact"] != usage["unsent_input_artifact"]
    assert usage["attempt_count"] == 1 and usage["input_tokens"] == 10
