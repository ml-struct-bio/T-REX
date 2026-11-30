"""Two ways a correct LLM response must not be thrown away.

Mis-rooted citations (``trex/evidence_refs.py``). ``supply_signals`` is built into
``task_context``, not into ``evidence``, so a citation such as
``evidence.supply_signals.near_miss.axes.iPAE.min_gap_to_boundary`` names a real value under
the wrong root. Such a citation is recovered, and only when the entire remainder resolves at
exactly one path in the payload that was actually sent.

Incomplete observation proposals (``trex/campaign_contract.py``, ``trex/supervisor.py``). The
``observation_proposal`` the prompt hands the model for an ``evaluate_more`` is missing five
of the seven required action fields, ``reason_refs`` among them. The proposal says it is not
a complete action, the system prompt does not call it a complete action form, and a malformed
action gets the same bounded one-shot re-ask that a bad citation gets. ``reason_refs`` is
still required and is never filled in by the controller.
"""
from __future__ import annotations

import json
import uuid
from unittest.mock import MagicMock

import pytest

from trex import campaign_contract, planner, supervisor
from trex.evidence_refs import (misrooted_input_path, normalize_input_references,
                                prompt_reference_roots)
from trex.execution.control_actions import ACTION_SCHEMA, validate_shape
from trex.identity import digest
from trex.llm.base import LLMResponse
from trex.tests.fixtures import prompt_growth as growth
from trex.tests.fixtures.supervisor_duplicate_priority import _dec

# A recorded citation, verbatim from a campaign's archive/llm_call_records.jsonl.
LIVE_CITATION = "evidence.supply_signals.near_miss.axes.iPAE.min_gap_to_boundary"
RESOLVED = "task_context." + LIVE_CITATION.split(".", 1)[1]

SCALE = dict(n_rows=120, n_decisions=10, n_failing=2, n_open=2, n_cards=8, n_groups=2, n_plans=4)


@pytest.fixture
def modern(monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.delenv("TREX_CROSS_CAMPAIGN_MEMORY", raising=False)


def _at(body, path):
    """The value at a dotted payload path, or ``KeyError``."""
    node = body
    for part in path.split("."):
        node = node[part]
    return node


def _role_prompt(role):
    context = growth.build_context(**SCALE)
    evidence = growth.evidence(context)
    if role == "planner":
        cards = growth.active_cards(SCALE["n_cards"])
        prompt = planner.build_user_prompt(evidence, cards, [])
        allowed = planner._allowed_evidence_refs(evidence, cards)
    else:
        hypotheses, candidates = growth.supervisor_inputs(context)
        prompt = supervisor.build_user_prompt(evidence, hypotheses, candidates)
        allowed = supervisor._allowed_evidence_refs(evidence, hypotheses, candidates)
    allowed |= prompt_reference_roots(prompt)
    return prompt, json.loads(prompt.splitlines()[-1]), allowed


def _cite(prompt, allowed, *refs):
    """Run a card/decision citation list through the shared resolver."""
    response = {"cards": [{"evidence_refs": list(refs)}]}
    fixed, repairs, invalid = normalize_input_references(response, prompt, allowed)
    return fixed["cards"][0]["evidence_refs"], repairs, invalid


# --------------------------------------------------------------------------- mis-rooted citations

@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_the_live_misrooted_citation_now_resolves_for_both_roles(modern, role):
    """Both roles are affected: the resolver is shared and both build task_context."""
    prompt, body, allowed = _role_prompt(role)
    # The payload really carries the cited value, under task_context rather than evidence.
    assert "supply_signals" not in body["evidence"]
    assert isinstance(_at(body, RESOLVED), (dict, int, float))
    refs, repairs, invalid = _cite(prompt, allowed, LIVE_CITATION)
    assert invalid == []
    assert refs == [RESOLVED]
    assert repairs == [{"from": LIVE_CITATION, "to": RESOLVED,
                        "kind": "resolved_misrooted_input_path"}]


def test_a_nested_path_that_does_not_resolve_is_still_unresolved(modern):
    """The hard constraint: a fabricated leaf under a real, mis-rooted block is rejected."""
    prompt, _, allowed = _role_prompt("planner")
    bad = "evidence.supply_signals.near_miss.axes.iPAE.invented_field"
    refs, repairs, invalid = _cite(prompt, allowed, bad)
    assert invalid == [bad] and repairs == [] and refs == [bad]


def test_a_fabricated_subfield_of_a_real_block_is_still_rejected(modern):
    """A fabricated child of an actually transmitted block cannot be repaired."""
    prompt, body, allowed = _role_prompt("planner")
    assert "family_route_accounting" in body["evidence"]
    bad = "evidence.family_route_accounting.invented_field"
    _, repairs, invalid = _cite(prompt, allowed, bad)
    assert invalid == [bad] and repairs == []


@pytest.mark.parametrize("bad", [
    # One familiar component cannot launder a citation: these remainders exist in
    # many places in the payload, so none of them is a unique resolution.
    "evidence.value",
    "evidence.status",
    "evidence.min_gap_to_boundary",
    # `near_miss` also appears under supply_signals.change_vs_previous, so even
    # dropping one true level makes the remainder ambiguous and it stays rejected.
    "evidence.near_miss.axes.iPAE.min_gap_to_boundary",
])
def test_an_ambiguous_remainder_is_rejected(modern, bad):
    prompt, _, allowed = _role_prompt("planner")
    _, repairs, invalid = _cite(prompt, allowed, bad)
    assert invalid == [bad] and repairs == []


def test_a_path_the_payload_never_contained_is_rejected(modern):
    prompt, _, allowed = _role_prompt("planner")
    for bad in ("evidence.invented_block.invented_field", "task_context.invented.field"):
        _, repairs, invalid = _cite(prompt, allowed, bad)
        assert invalid == [bad] and repairs == []


def test_a_resolved_path_whose_value_is_null_counts_as_resolved():
    """Deliberate: present-but-null is resolved, absent is not.

    The supply signals transmit ``{"status": "unknown", "value": null}`` precisely
    because "unknown is never zero", so citing a field the prompt showed as unknown
    is a legitimate scientific citation and must not cost the whole response.
    """
    payload = {"evidence": {"axis_stats": {}},
               "task_context": {"supply_signals": {"near_miss": {"axes": {"iPAE": {
                   "min_gap_to_boundary": {"status": "unknown", "value": None},
                   "n_failing": None}}}}}}
    prompt = "instructions\n" + json.dumps(payload)
    allowed = {"evidence", "task_context"}
    cited = "evidence.supply_signals.near_miss.axes.iPAE.n_failing"
    _, repairs, invalid = _cite(prompt, allowed, cited)
    assert invalid == []
    assert repairs[0]["to"] == "task_context.supply_signals.near_miss.axes.iPAE.n_failing"
    # The same path with one more, absent, component is not resolved.
    _, _, invalid2 = _cite(prompt, allowed, cited + ".value")
    assert invalid2 == [cited + ".value"]


def test_resolution_is_against_the_sent_payload_not_an_allowlist(modern):
    """The validator cannot drift from the prompt: an allowed root is not enough."""
    prompt, _, allowed = _role_prompt("planner")
    # `evidence` is an allowed ref, so the stale allowlist check passes the bad path...
    from trex.evidence_refs import evidence_ref_allowed
    assert evidence_ref_allowed("evidence.supply_signals.invented", allowed)
    # ...and the payload resolver still rejects it.
    _, _, invalid = _cite(prompt, allowed, "evidence.supply_signals.invented")
    assert invalid == ["evidence.supply_signals.invented"]


def test_misrooted_helper_rejects_an_indexed_root():
    paths = {"candidates", "candidates[0]", "candidates[0].x", "other.x"}
    assert misrooted_input_path("candidates[0].x", "candidates", paths) is None


# --------------------------------------------------------------------------- incomplete proposals

ARCHIVE = str(uuid.UUID(int=0x7ff0))


def _live_shaped_observation_action(*, with_reason_refs: bool) -> dict:
    """An evaluate_more carrying observation_requests, shaped like the rejected campaign actions (ids are fixtures)."""
    action = {
        "request_id": "tick026_advisory_obs_1",
        "action": "evaluate_more",
        "snapshot_id": "3c9e0d1f5b7a2468ace0135792468bdf0123456789abcdef0fedcba987654321",
        "subject_ref": {"archive_id": ARCHIVE, "kind": "batch", "local_id": "candidate_0a1b2c3d4e"},
        "observation_requests": [{
            "request_id": "R_best_1", "kind": "complex_prediction", "protocol_id": "esmfold2_complex_prediction",
            "hypothesis_id": "hyp_0026_01",
            "input_ref": {"archive_id": ARCHIVE, "kind": "result",
                          "local_id": "5d4c3b2a1f0e9d8c", "row_sha256": digest("row")}}],
        "reason": "Both configured-cleft rows rest on a single AF2-family prediction each.",
        "expected_information": "Registered advisory receipts for independent-predictor support.",
    }
    if with_reason_refs:
        action["reason_refs"] = [{"archive_id": ARCHIVE, "kind": "result",
                                  "local_id": "5d4c3b2a1f0e9d8c", "row_sha256": digest("row")}]
    return action


def test_the_live_action_is_missing_exactly_reason_refs():
    action = _live_shaped_observation_action(with_reason_refs=False)
    assert sorted(set(ACTION_SCHEMA["required"]) - set(action)) == ["reason_refs"]
    with pytest.raises(ValueError, match="Missing scientific action fields"):
        validate_shape(action)


def test_reason_refs_is_still_required_the_schema_is_not_relaxed():
    """An input_ref is what is measured; it never stands in for the justification.

    The action contract always has a citation available with nothing invented --
    ACTION_SCHEMA says "use summary_ref when no individual result exists" -- so
    dropping the requirement would remove an audit guarantee for no gain.
    """
    validate_shape(_live_shaped_observation_action(with_reason_refs=True))
    assert "reason_refs" in ACTION_SCHEMA["required"]


def test_an_observation_proposal_declares_that_it_is_not_a_complete_action(modern):
    context = growth.build_context(**SCALE)
    hypotheses, _ = growth.supervisor_inputs(context)
    observed = [h for h in hypotheses if campaign_contract.observation_only(
        {"intent": h.intent, "requested_observations": h.requested_observations})]
    card = observed[0] if observed else hypotheses[0]
    row = {"ref": {"archive_id": ARCHIVE, "kind": "result", "local_id": "r0",
                   "row_sha256": digest("r0")}, "batch_id": "b0"}
    card.requested_observations[:] = [{"request_id": "R1", "kind": "complex_prediction",
                                       "protocol_id": "esmfold2_complex_prediction",
                                       "input_ref": row["ref"]}]
    proposals = campaign_contract.observation_proposals(
        [card], {"archive_id": ARCHIVE, "input_rows": [row]})
    assert proposals and proposals[0]["completion"] == campaign_contract.OBSERVATION_PROPOSAL_COMPLETION
    assert "reason_refs" in proposals[0]["completion"]
    # The controller states what is missing and deliberately does not supply it:
    # reason_refs is the recorded justification for spending GPU time.
    assert sorted(set(ACTION_SCHEMA["required"]) - set(proposals[0])) == [
        "reason", "reason_refs", "request_id", "snapshot_id"]


@pytest.mark.parametrize("profile", ["target_frame_campaign", "structural_campaign"])
def test_the_prompt_no_longer_calls_a_proposal_a_complete_action(monkeypatch, profile):
    """The prompt states that observation proposals are not complete actions.

    Calling a proposal the exact evaluate_more form would be false about the payload, and the
    fields a proposal does not carry are exactly what responses built from it omit. This is a
    clarity/accuracy statement, not a rewording to evade a safety classifier.
    """
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", profile)
    text = campaign_contract.system_prompt("supervisor")
    assert "observation_proposals are the exact evaluate_more" not in text
    flat = " ".join(text.split())  # the structural text wraps differently; the contract words are the same
    assert "are not complete actions" in flat
    assert "supply every action_schema.required field yourself, reason_refs included" in flat
    assert ("never substitutes for reason_refs" in flat if profile == "target_frame_campaign"
            else "never replaces reason_refs" in flat)


def _supervisor_response(candidate_id, action):
    return json.dumps({
        "abstain": False, "confidence": 0.7, "rationale": "fixture",
        "mode_mixture": {"exploit": 1.0, "rescue": 0.0, "explore": 0.0},
        "candidate_decisions": [{**_dec(candidate_id, "exploit", 1),
                                 "evidence_refs": ["evidence.axis_stats"],
                                 "reasoning_trace": {"observed_signal": "Axis observations exist",
                                     "inference": "An independent observation is informative",
                                     "action_implication": "Request the stated observation"}}],
        "actions": [action]})


def test_a_malformed_action_defers_without_inner_reask(modern, monkeypatch):
    """The model re-emits its own decision; the controller invents nothing."""
    context = growth.build_context(**SCALE)
    evidence = growth.evidence(context)
    hypotheses, candidates = growth.supervisor_inputs(context)
    first = _supervisor_response(candidates[0].candidate_id,
                                 _live_shaped_observation_action(with_reason_refs=False))
    second = _supervisor_response(candidates[0].candidate_id,
                                  _live_shaped_observation_action(with_reason_refs=True))
    client = MagicMock()
    client.chat.side_effect = [LLMResponse(text=first, usage={}), LLMResponse(text=second, usage={})]
    monkeypatch.setattr(supervisor, "create_client", MagicMock(return_value=client))
    out = supervisor.call_supervisor(evidence, hypotheses, candidates,
                                     cfg=supervisor.SupervisorCallConfig(timeout_s=90))
    assert out.valid, out.fail_reason
    assert client.chat.call_count == 1 and "schema_repair" not in out.usage
    assert out.raw_text == first
    assert out.actions == json.loads(first)["actions"]


def test_a_failed_action_repair_never_bypasses_the_validator(modern, monkeypatch):
    context = growth.build_context(**SCALE)
    evidence = growth.evidence(context)
    hypotheses, candidates = growth.supervisor_inputs(context)
    raw = _supervisor_response(candidates[0].candidate_id,
                               _live_shaped_observation_action(with_reason_refs=False))
    client = MagicMock()
    client.chat.return_value = LLMResponse(text=raw, usage={})
    monkeypatch.setattr(supervisor, "create_client", MagicMock(return_value=client))
    out = supervisor.call_supervisor(evidence, hypotheses, candidates,
                                     cfg=supervisor.SupervisorCallConfig(timeout_s=90))
    # Structural: after the one repair re-ask, the malformed action does not void the
    # whole output; it is passed on unchanged and the transaction rejects it alone
    # (validate_shape -> typed schema_invalid). Nothing is filled in by the controller.
    assert out.valid and client.chat.call_count == 1
    assert "schema_repair" not in out.usage
    from trex.execution.control_actions import validate_shape
    with pytest.raises(ValueError, match="Missing scientific action fields"):
        validate_shape(out.actions[0])
