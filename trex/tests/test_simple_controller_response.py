import copy
import json
from unittest.mock import MagicMock

import pytest

from trex import planner, supervisor, campaign_contract
from trex.llm.response_objects import select
from trex.tests.fixtures.campaign_control import campaign, bridge, card, action
from trex.tests.fixtures.output_contract_v2 import response
from trex.tests.fixtures.reference_transport_runtime import aliased, wire_reply
from trex.tests.test_dependency_redecision import final
from trex.tests.fixtures.output_compaction import compact_output


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("alias", [False, True])
def test_one_complete_whole_planner_response_is_selected(campaign, monkeypatch, reverse, alias):
    _, evidence = campaign
    evidence = aliased(evidence) if alias else evidence
    good = final(card(evidence))
    if not alias:
        good["cards"][0]["evidence_refs"].append("input:task_context.input_rows")
    good["cards"].append(copy.deepcopy(good["cards"][0]))
    bad = copy.deepcopy(good)
    del bad["cards"][1]["description"]
    before = copy.deepcopy([bad, good])
    client = MagicMock()
    def provider(messages, **kwargs):
        values = [good, bad] if reverse else [bad, good]
        raw = [wire_reply(obj, messages, evidence.task_context, "planner").text if alias
               else json.dumps(obj) for obj in values]
        out = response({})
        out.text = "\n".join(raw)
        return out
    client.chat.side_effect = provider
    monkeypatch.setattr(planner, "create_client", lambda *a, **k: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert out.valid and len(out.cards) == 2, out.fail_reason
    assert out.usage["output_object_selection"]["selected_index"] == (0 if reverse else 1)
    assert client.chat.call_count == 1 and [bad, good] == before


@pytest.mark.parametrize("kind", ["two_valid", "two_incomplete", "lookup_and_decision", "array", "truncated_outer"])
def test_no_position_or_field_stitching_authority(campaign, kind):
    _, evidence = campaign
    good = final(card(evidence))
    first, second = copy.deepcopy(good), copy.deepcopy(good)
    if kind == "two_valid":
        second["rationale"] = "A different complete decision."
    if kind == "two_incomplete":
        first["cards"][0].pop("description"); second.pop("abstain")
    raw = json.dumps(first) + "\n" + json.dumps(second)
    if kind == "lookup_and_decision":
        raw = json.dumps({"needs_context_refs": [], "snapshot_id": "s", "rationale": "read"}) + "\n" + json.dumps(good)
    elif kind == "array":
        raw = json.dumps([good])
    elif kind == "truncated_outer":
        raw = '{"cards": [' + json.dumps(good)
    obj, receipt = select(raw, role="planner", validate=planner._validate_schema)
    assert obj is None and "selected_index" not in receipt


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_an_object_repeated_verbatim_is_one_choice(campaign, role):
    _, evidence = campaign
    if role == "planner":
        good, validate = final(card(evidence)), planner._validate_schema
    else:
        good = {"abstain": True, "candidate_decisions": [], "actions": [], "rationale": "Nothing to approve."}
        validate = lambda obj: (True, "")  # noqa: E731
    raw = json.dumps(good) + "\n" + json.dumps(copy.deepcopy(good))
    obj, receipt = select(raw, role=role, validate=validate)
    assert obj == good and receipt["selected_index"] == 0 and receipt["repeated_objects"] == 1
    lookup = {"needs_context_refs": [], "snapshot_id": "s", "rationale": "read"}
    obj, receipt = select(json.dumps(lookup) * 2, role=role, validate=validate)
    assert obj == lookup and receipt["selected_index"] == 0


def test_campaign_validation_never_supplies_missing_choices(campaign):
    _, evidence = campaign
    obj = final(card(evidence)); obj.pop("abstain")
    before = copy.deepcopy(obj)
    assert not planner._validate_schema(obj)[0] and obj == before
    obj = final(card(evidence)); obj["cards"][0].pop("requested_observations")
    before = copy.deepcopy(obj)
    assert not planner._validate_schema(obj)[0] and obj == before


def test_independent_choice_keeps_its_original_rank_and_trace(campaign, monkeypatch):
    _, evidence = campaign
    hypotheses = planner._materialize_cards(final(card(evidence)), target_id=evidence.target_id, tick_id=1)
    candidates = campaign_contract.build_candidates(hypotheses, evidence)
    good = compact_output(candidates[0].candidate_id)
    decision = good["candidate_decisions"][0]
    decision["global_rank"] = 2
    bad = copy.deepcopy(decision)
    bad.update(candidate_id="not-an-input-candidate", global_rank=1)
    good["candidate_decisions"] = [bad, decision]
    good["actions"] = [action(evidence, candidates[0])]
    before = copy.deepcopy(good)
    client = MagicMock(); client.chat.return_value = response(good)
    monkeypatch.setattr(supervisor, "create_client", lambda *a, **k: client)
    out = supervisor.call_supervisor(evidence, hypotheses, candidates)
    assert out.valid and len(out.candidate_decisions) == 1, out.fail_reason
    assert out.candidate_decisions[0].global_rank == 2
    assert out.usage["decision_unit_rejections"][0]["decision_index"] == 0
    assert out.actions == good["actions"] and json.loads(out.raw_text) == before
    assert client.chat.call_count == 1 and "schema_repair" not in out.usage


@pytest.mark.parametrize("second_valid", [False, True])
def test_control_cycle_owns_one_semantic_rewrite(campaign, monkeypatch, second_valid):
    from trex import live_tick
    from trex.schemas import LLMCallRecord
    adapter, _ = campaign
    client = MagicMock()
    count = []
    def provider(messages, **kwargs):
        count.append(messages)
        good = {"abstain": True, "confidence": .4, "rationale": "Wait for the requested measurement.",
                "candidate_decisions": [], "actions": []}
        if len(count) == 1 or not second_valid:
            good.pop("abstain")
        return response(good)
    client.chat.side_effect = provider
    monkeypatch.setattr(supervisor, "create_client", lambda *a, **k: client)
    monkeypatch.setattr(live_tick, "call_planner", lambda *a, **k: pytest.fail("control called Planner"))
    result = live_tick.run_live_tick(adapter.archive, adapter.target, tick_id="control-owner", tick_id_int=2,
        elapsed_wall_h=.01, remaining_wall_h=1, available_slots_override=0, control_review_only=True)
    assert len(count) == 2 and result["applied_action_count"] == 0
    calls = list(adapter.archive.iter_records(LLMCallRecord))
    assert len(calls) == 2 and all("schema_repair" not in row.provider_usage for row in calls)
    assert [row.provider_usage["rejection_reinvocation"] for row in calls] == [0, 1]


@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("verified", [False, True])
def test_rejected_alias_actions_reach_next_role_without_changing_authority(campaign, role, verified):
    from trex import live_tick
    from trex.execution import campaign_runtime as runtime
    from trex.execution.control_actions import load_rejections
    from trex.schemas import SupervisorOutput
    adapter, evidence = campaign
    rejected = [{"proposal": "actions:0", "reason": "unknown_unshown_or_nonalias_reference"},
                {"proposal": "actions:1", "reason": "unknown_unshown_or_nonalias_reference"}]
    output = SupervisorOutput(True, False, None, {}, [], "Ranked choices retained.", "{}",
        {"resolved_model_status": "verified" if verified else "unknown",
         "reference_restoration": {"rejections": copy.deepcopy(rejected)}}, [])
    before = copy.deepcopy(output)
    applied = []
    ledger_before = adapter.ledger.read()
    def apply_empty():
        applied.append(list(output.actions))
        return []
    for _ in range(2):
        assert live_tick._role_rejections(adapter, evidence, output, decision_id="alias-rejection",
            attempt=0, apply=apply_empty) == []
    rows = load_rejections(adapter)
    assert len(rows) == (2 if verified else 0)
    assert applied == ([[], []] if verified else [])
    assert output == before and adapter.ledger.read() == ledger_before
    if not verified:
        return
    assert [row["details"] for row in rows] == rejected
    assert all(row["code"] == "invalid_alias_reference" and not row["dispatch_authorized"] for row in rows)
    refreshed = runtime.project_evidence(adapter, evidence)
    module = planner if role == "planner" else supervisor
    body = json.loads(module.build_user_prompt(refreshed, [], []))
    shown = body["task_context"]["previous_rejections"]
    assert len(shown) == 1 and shown[0]["count"] == 2
    assert shown[0]["code"] == "invalid_alias_reference"
    assert "reason_refs" in shown[0]["reason"]
    assert "shown R aliases" in shown[0]["reason"]
