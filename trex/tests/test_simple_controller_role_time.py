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
from trex.llm import lookup_dialogue as dialogue
from trex.llm.call_outcome import ROLE_CYCLE, call_failure_reason
from trex.schemas import PlannerOutput, SupervisorOutput
from trex.tests.fixtures.lookup_dialogue import reply, request
from trex.tests.fixtures.campaign_control import action, bridge, campaign, card  # noqa: F401
from trex.tests.fixtures.tranche_loop_async import VALID, harness  # noqa: F401

from trex.tests.fixtures.simple_controller_role_time import TIMEOUT_S, _supervise  # noqa: F401


SUPERVISOR_TIMEOUT = {**VALID, "supervisor": {"valid": False},
                      "fallback_reason": "timeout:ContextRequestError:Role time budget exhausted during packing"}


DIALOGUE_S = dialogue.DIALOGUE_CALLS * TIMEOUT_S


class ProviderProcessTimeout(TimeoutError):
    usage = {"failure_kind": "timeout", "timeout_scope": "provider_process"}


def _lookup_then(left_s, *, total=DIALOGUE_S, reaches_deadline=True, error=TimeoutError):
    """First reply asks for a lookup and leaves ``left_s`` of the role's dialogue time;
    the next call times out, at the role deadline or (``reaches_deadline=False``) earlier."""
    def provider(clock, evidence):
        if clock["now"] == clock["begun"]:
            clock["now"] = clock["begun"] + total - left_s
            return reply(request(evidence))
        if reaches_deadline:
            clock["now"] = clock["begun"] + total
        raise error("fixture provider timeout")
    return provider


def test_role_time_used_up_between_lookups_is_a_timeout(campaign, monkeypatch):
    out, client, _ = _supervise(campaign, monkeypatch, _lookup_then(-1.0))
    assert not out.valid and out.fail_reason.startswith("timeout:"), out.fail_reason
    assert out.usage["timeout_scope"] == ROLE_CYCLE and client.chat.call_count == 1


def test_provider_timeout_at_the_role_deadline_is_a_timeout(campaign, monkeypatch):
    out, client, timeouts = _supervise(campaign, monkeypatch, _lookup_then(10.0, error=ProviderProcessTimeout))
    assert client.chat.call_count == 2 and timeouts[-1] <= 10.0
    assert out.fail_reason.startswith("timeout:") and out.usage["timeout_scope"] == ROLE_CYCLE, out.fail_reason
    assert out.usage["provider_timeout_scope"] == "provider_process", "the provider's own scope is kept"


def test_provider_timeout_before_the_role_deadline_remains_a_call_error(campaign, monkeypatch):
    """A clipped call that times out early is a provider timeout: observed, not inferred."""
    out, client, _ = _supervise(campaign, monkeypatch, _lookup_then(10.0, reaches_deadline=False))
    assert client.chat.call_count == 2
    assert out.fail_reason.startswith("call_error:") and "timeout_scope" not in out.usage, out.fail_reason


def test_role_time_used_up_by_packing_makes_no_provider_attempt(campaign, monkeypatch):
    packs = []

    def pack(clock):
        packs.append(clock["now"])
        if len(packs) == 2:  # packing the request after the lookup crosses the role deadline
            clock["now"] += 1.0

    out, client, _ = _supervise(campaign, monkeypatch, _lookup_then(.5), pack=pack)
    assert client.chat.call_count == 1, "no provider attempt after the role time ended"
    assert out.fail_reason.startswith("timeout:") and "during packing" in out.fail_reason
    assert out.usage["timeout_scope"] == ROLE_CYCLE
    # The one real attempt is counted once.
    assert out.usage["attempt_count"] == 1 and out.usage["input_tokens"] == 10
    # The wire record stays the input actually sent; the packed, never-sent one is labelled.
    sent = out.usage["context_calls"][-1]
    assert out.usage["input_artifact"] == sent["input_artifact"]
    assert out.usage["context_packing"] == sent["context_packing"]
    assert out.usage["unsent_input_artifact"] != sent["input_artifact"]


def test_legacy_profile_keeps_its_recorded_role_time_form(campaign, monkeypatch):
    out, client, _ = _supervise(campaign, monkeypatch, _lookup_then(-1.0, total=TIMEOUT_S), recover=False)
    assert client.chat.call_count == 1
    assert out.fail_reason.startswith("call_error:") and "timeout_scope" not in out.usage, out.fail_reason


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


@pytest.mark.parametrize("after_lookup", [False, True], ids=["first_input", "after_sent_input"])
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
                      create_client=factory, parse_json=planner._extract_json,
                      resolver=partial(runtime.resolve_context_refs, adapter, evidence.task_context))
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
