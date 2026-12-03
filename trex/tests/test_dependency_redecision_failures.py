"""A dependency re-decision that fails after it was attempted keeps the first answer's supported proposals."""
import json
from unittest.mock import MagicMock

import pytest
from trex import campaign_contract, planner
from trex.llm import role_dialogue
from trex.llm.claude_cli_client import ClaudeCLIError
from trex.llm.context_guard import ContextWindowError
from trex.llm.openai_client import OpenAIResponseError
from trex.tests.fixtures.campaign_control import bridge, campaign  # noqa: F401
from trex.tests.fixtures.dependency_local_failure import two_parents
from trex.tests.fixtures.output_contract_v2 import response
from trex.tests.fixtures.reference_transport_runtime import wire_reply
from trex.tests.test_dependency_redecision import final

#: Real provider errors of the sent re-decision, with the failure kind its attempt record keeps.
PROVIDER_ERRORS = {
    "openai_provider_error": (lambda: OpenAIResponseError(
        "Provider returned an empty response", failure_kind="provider_error", attempt_count=1),
        "provider_error"),
    "claude_cli_error": (lambda: ClaudeCLIError("Cannot launch Claude Code: synthetic"), "provider_error"),
    "cli_turn_contract": (lambda: ClaudeCLIError(
        "CLI response violates the isolated one-turn contract",
        usage={"failure_kind": "cli_turn_contract"}), "cli_turn_contract"),
}
CASES = {
    **{case: "redecision_provider_error" for case in PROVIDER_ERRORS},
    "refusal": "redecision_refusal",
    "truncation": "redecision_truncation",
    "context_window_repack": "redecision_context_ceiling",
    "alias_header": "redecision_alias_header_overflow",
}


@pytest.mark.parametrize("case", list(CASES))
def test_failed_redecision_keeps_the_supported_proposal_with_a_typed_reason(campaign, monkeypatch, case):
    aliases = case == "alias_header"
    adapter, evidence, blocked, good = two_parents(campaign, monkeypatch, planner, aliases)
    obj = final(blocked)
    obj["cards"].append(good)
    client = MagicMock()

    def reply(messages, **kwargs):
        if client.chat.call_count == 1:
            return wire_reply(obj, messages, evidence.task_context, "planner") if aliases else response(obj)
        if case in PROVIDER_ERRORS:
            raise PROVIDER_ERRORS[case][0]()
        if case == "context_window_repack":
            # The serving tokenizer reports almost no room, so the one re-pack cannot fit.
            raise ContextWindowError({"input_tokens": 10 ** 9, "reserved_output_tokens": 1000,
                                      "safety_margin_tokens": 100, "max_model_len": 2000})
        stop = {"refusal": "refusal", "truncation": "max_tokens"}[case]
        result = response(obj)
        result.stop_reason = stop
        return result
    client.chat.side_effect = reply
    retries = []

    def create(*args, **kwargs):
        retries.append(kwargs.get("max_retries"))
        return client
    monkeypatch.setattr(planner, "create_client", create)
    if aliases:
        real, checks = role_dialogue.context_limits, []

        def limits(profile):
            checks.append(profile)
            value = dict(real(profile))
            if len(checks) > 1:  # the re-decision's encoded request
                value["max_request_bytes"] = 1
            return value
        monkeypatch.setattr(role_dialogue, "context_limits", limits)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert out.valid and len(out.cards) == 1, out.fail_reason
    kept = campaign_contract.build_candidates(out.cards, evidence)
    assert len(kept) == 1 and kept[0].parent_result_id == "independent_parent"
    assert out.usage["dependency_deferrals"]["reason"] == CASES[case]
    assert out.usage["decision_response_call_index"] == 0
    calls = out.usage["context_calls"]
    assert out.raw_text == calls[0]["raw_response"]
    assert out.usage["input_artifact"] == calls[0]["input_artifact"]
    attempts = 1 if case == "alias_header" else 2  # the alias overflow is never sent
    assert client.chat.call_count == len(retries) == attempts
    assert retries[1:] == [0] * (attempts - 1)  # the re-decision runs with max_retries=0
    if case in {*PROVIDER_ERRORS, "refusal", "truncation"}:
        assert len(calls) == 2
        assert calls[1]["failure_kind"] == (PROVIDER_ERRORS[case][1] if case in PROVIDER_ERRORS else case)
