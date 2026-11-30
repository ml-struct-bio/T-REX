import copy
import json
from dataclasses import replace
from unittest.mock import MagicMock

import pytest

from trex import campaign_contract, planner, supervisor
from trex.archive import Archive
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import apply_actions
from trex.identity import digest
from trex.reference_transport import AliasDialogue, PROFILE, restore
from trex.schemas import HypothesisCard, ResultRecord, to_jsonable
from trex.tests.fixtures.campaign_control import bridge, campaign, card, action  # noqa: F401
from trex.tests.test_dependency_redecision import gated, final, hide_rows
from trex.tests.fixtures.output_contract_v2 import response
from trex.tests.fixtures.output_compaction import compact_output
from trex.tests.fixtures.planner_reply import planner_reply


from trex.tests.fixtures.reference_transport_runtime import aliased, wire_reply  # noqa: F401


def test_planner_alias_choice_survives_build_archive_and_new_tick_memory(campaign, monkeypatch):
    adapter, evidence = campaign
    evidence = aliased(evidence)
    ctx = evidence.task_context
    parent = ctx["input_rows"][0]["ref"]
    alias = AliasDialogue(ctx, "planner").by_ref[digest(parent)]
    historical_wire = card(evidence)
    value = {"description":f"Does {alias} retain the pose? Test alternatives to {alias} and use pose retention to choose the next design.",
        "intent":historical_wire["intent"], "evidence_refs":historical_wire["evidence_refs"],
        "proposals":[{"method_family":"proteinmpnn_redesign", "config_delta":{"num_sequences":2}}],
        "comparison_refs":[{"ref":parent,"primary":True}],
        "requested_observations":historical_wire["requested_observations"]}
    client = MagicMock()
    client.chat.side_effect = lambda messages, **kw: wire_reply(final(value), messages, ctx, "planner")
    monkeypatch.setattr(planner, "create_client", lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert out.valid and out.cards, out.fail_reason
    hypothesis = out.cards[0]
    assert hypothesis.comparison_refs == [{"ref":parent,"primary":True}]
    assert json.loads(out.raw_text)["cards"][0]["comparison_refs"] == [{"ref":alias,"primary":True}]
    assert hypothesis.reference_origin["bindings"][alias] == parent
    candidate = campaign_contract.build_candidates(out.cards, evidence)[0]
    assert candidate.intent_contract["reference_origin"] == hypothesis.reference_origin
    adapter.archive.append(hypothesis)
    assert list(Archive(adapter.archive.root).iter_records(HypothesisCard))[-1] == hypothesis
    original = next(adapter.archive.iter_records(ResultRecord))
    adapter.archive.append(replace(original, result_id="a_new_parent"))
    next_evidence = aliased(replace(evidence, task_context=runtime.project(adapter, evidence)))
    new_map = AliasDialogue(next_evidence.task_context, "planner")
    assert new_map.aliases.get(alias) != parent  # actual reassignment across ticks
    next_client = MagicMock()
    next_client.chat.side_effect = lambda messages, **kw: wire_reply(
        planner_reply(confidence=.5, rationale="Review prior observations."),
        messages, next_evidence.task_context, "planner")
    monkeypatch.setattr(planner, "create_client", lambda *a, **kw: next_client)
    result = planner.call_planner(next_evidence, [to_jsonable(hypothesis)], [], tick_id_int=2)
    assert result.valid, result.fail_reason
    shown = json.loads(next_client.chat.call_args.args[0][0]["content"])
    question = shown["task_context"]["active_question_memory"][0]
    assert question["description"] == value["description"]
    assert not {"claim","rationale","decision_question"} & question.keys()
    assert question["reference_origin"]["bindings"][alias] == parent
    assert question["reference_origin"]["reference_view_id"] != shown["reference_transport"]["reference_view_id"]
    next_candidates = campaign_contract.build_candidates([hypothesis], next_evidence)
    sclient = MagicMock()
    sclient.chat.side_effect = lambda messages, **kw: wire_reply(
        compact_output(next_candidates[0].candidate_id), messages, next_evidence.task_context, "supervisor")
    monkeypatch.setattr(supervisor, "create_client", lambda *a, **kw: sclient)
    sout = supervisor.call_supervisor(next_evidence, [hypothesis], next_candidates)
    assert sout.valid, sout.fail_reason
    sbody = json.loads(sclient.chat.call_args.args[0][0]["content"])
    assert sbody["hypotheses"][0]["reference_origin"]["bindings"][alias] == parent


def test_supervisor_aliases_survive_selection_and_atomic_action_commit(campaign, monkeypatch):
    adapter, evidence = campaign
    evidence = aliased(evidence)
    hypothesis = planner._materialize_cards(final(card(evidence)), target_id=evidence.target_id, tick_id=1)[0]
    candidates = campaign_contract.build_candidates([hypothesis], evidence)
    obj = compact_output(candidates[0].candidate_id)
    obj["actions"] = [action(evidence, candidates[0])]
    client = MagicMock()
    client.chat.side_effect = lambda messages, **kw: wire_reply(obj, messages, evidence.task_context, "supervisor")
    monkeypatch.setattr(supervisor, "create_client", lambda *a, **kw: client)
    out = supervisor.call_supervisor(evidence, [hypothesis], candidates)
    assert out.valid, out.fail_reason
    launches, _ = campaign_contract.select_launches(evidence, candidates, out, tick_id="alias", slots=1, fallback_reason=None)
    assert len(launches) == 1
    origin = out.usage["reference_restoration"]["reference_origin"]
    apply_actions(adapter, evidence.task_context, out.actions, candidates, decision_id="alias",
                  selected_launches=launches, reference_origin=origin)
    assert adapter.ledger.read()["scientific_decisions"]["alias"]["reference_origin"] == origin


def test_alias_dependency_enrichment_requires_new_view_and_new_choice(campaign, monkeypatch):
    _, evidence = campaign
    evidence = aliased(evidence)
    # Leave identity visible through detail_refs; withhold only its facts.
    hide_rows(monkeypatch, planner)
    value = card(evidence)
    client = MagicMock()
    client.chat.side_effect = lambda messages, **kw: wire_reply(final(value), messages, evidence.task_context, "planner")
    monkeypatch.setattr(planner, "create_client", lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert out.valid and out.cards, out.fail_reason
    assert client.chat.call_count == 2
    calls = out.usage["context_calls"]
    assert calls[0]["reference_transport"]["reference_view_id"] != calls[1]["reference_transport"]["reference_view_id"]
    assert calls[0]["reference_transport"]["manifest"]["aliases"] == calls[1]["reference_transport"]["manifest"]["aliases"]
    assert calls[1]["decision_dependencies"]["proposals"][0]["eligible"]


@pytest.mark.parametrize("bad", ["R99999", {"archive_id": "legacy_full_ref"}])
def test_bad_alias_rejects_only_its_card(campaign, monkeypatch, bad):
    _, evidence = campaign
    evidence = aliased(evidence)
    def provider(messages, **kw):
        good = json.loads(wire_reply(final(card(evidence)), messages, evidence.task_context, "planner").text)
        wrong = copy.deepcopy(good["cards"][0]); wrong["comparison_refs"] = [bad]
        good["cards"].insert(0, wrong)
        return response(good)
    client = MagicMock(); client.chat.side_effect = provider
    monkeypatch.setattr(planner, "create_client", lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert out.valid and len(out.cards) == 1, out.fail_reason
    assert out.usage["reference_restoration"]["rejections"][0]["proposal"] == "cards:0"


def test_stale_view_and_tampered_receipt_are_rejected(campaign, monkeypatch):
    _, evidence = campaign
    evidence = aliased(evidence)
    client = MagicMock()
    client.chat.side_effect = lambda messages, **kw: response({**final(card(evidence)), "reference_view_id": digest("stale")})
    monkeypatch.setattr(planner, "create_client", lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert not out.valid and "reference_view_mismatch" in out.fail_reason
    receipt = out.usage["reference_transport"]
    changed = copy.deepcopy(receipt); changed["manifest"]["role"] = "supervisor"
    with pytest.raises(ValueError, match="manifest_mismatch"):
        restore({}, changed, role="planner")
    with pytest.raises(ValueError, match="manifest_mismatch"):
        restore({}, receipt, role="supervisor")


def test_empty_origin_does_not_change_legacy_serialized_card(campaign):
    _, evidence = campaign
    value = planner._materialize_cards(final(card(evidence)), target_id=evidence.target_id, tick_id=1)[0]
    assert "reference_origin" not in to_jsonable(value)
    assert "reference_origin" not in campaign_contract.intent_fields(value)


def test_supervisor_alias_rejection_keeps_its_bound_response(campaign, monkeypatch):
    _, evidence = campaign
    evidence = aliased(evidence)
    h = planner._materialize_cards(final(card(evidence)), target_id=evidence.target_id, tick_id=1)[0]
    candidates = campaign_contract.build_candidates([h], evidence)
    good = compact_output(candidates[0].candidate_id)
    good["actions"] = [action(evidence, candidates[0])]
    bad = copy.deepcopy(good); bad["candidate_decisions"][0]["global_rank"] = 9
    client = MagicMock()
    def provider(messages, **kw):
        return wire_reply(bad if len(messages) == 1 else good, messages, evidence.task_context, "supervisor")
    client.chat.side_effect = provider
    monkeypatch.setattr(supervisor, "create_client", lambda *a, **kw: client)
    out = supervisor.call_supervisor(evidence, [h], candidates)
    assert out.valid and client.chat.call_count == 1
    assert not out.candidate_decisions
    assert out.usage["decision_unit_rejections"][0]["reason"] == "noncontiguous_global_rank"
    assert out.actions[0]["subject_ref"] == good["actions"][0]["subject_ref"]
    assert "schema_repair" not in out.usage
    assert out.usage["reference_restoration"]["reference_view_id"] == out.usage["reference_transport"]["reference_view_id"]
    assert out.usage["evidence_exposure"]["messages_sha256"] == digest(client.chat.call_args.args[0])


def test_explicit_alias_lookup_preserves_assignment_and_requires_final_view(campaign, monkeypatch):
    adapter, evidence = campaign
    evidence = aliased(evidence); ctx = evidence.task_context
    ref = ctx["input_rows"][0]["ref"]
    lookup = {"snapshot_id": ctx["snapshot_id"], "needs_context_refs": [ref], "rationale": "Inspect source."}
    client = MagicMock()
    def provider(messages, **kw):
        obj = lookup if client.chat.call_count == 1 else final(card(evidence))
        return wire_reply(obj, messages, ctx, "planner")
    client.chat.side_effect = provider
    monkeypatch.setattr(planner, "create_client", lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1,
        context_resolver=lambda refs: runtime.resolve_context_refs(adapter, ctx, refs))
    assert out.valid and out.cards and client.chat.call_count == 2, out.fail_reason
    receipts = [c["reference_transport"] for c in out.usage["context_calls"]]
    assert receipts[0]["manifest"]["aliases"] == receipts[1]["manifest"]["aliases"]
    assert receipts[0]["reference_view_id"] != receipts[1]["reference_view_id"]


def test_wire_citations_cannot_read_controller_only_hash_fields(campaign, monkeypatch):
    _, evidence = campaign
    evidence = aliased(evidence)
    good = card(evidence)
    bad = copy.deepcopy(good)
    bad["evidence_refs"] = ["task_context.input_rows[0].ref.row_sha256"]
    client = MagicMock()
    client.chat.side_effect = lambda messages, **kw: wire_reply(
        {**final(good), "cards": [bad, good]}, messages, evidence.task_context, "planner")
    monkeypatch.setattr(planner, "create_client", lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert out.valid and len(out.cards) == 1, out.fail_reason
    assert out.cards[0].evidence_refs == good["evidence_refs"]


@pytest.mark.parametrize("narrative_field", ["claim", "rationale"])
def test_origin_survives_hypothesis_packing_and_unbound_text_is_not_rewritten(campaign, narrative_field):
    from trex.llm.context_packing import STEP_IMPLEMENTATIONS, pack_request
    from trex.reference_transport import origin, restore_input
    _, evidence = campaign
    evidence = aliased(evidence); ctx = evidence.task_context
    body = json.loads(planner.build_user_prompt(evidence, [], []))
    body["hypotheses"] = [{
        "description": ("R7 is a literal file label. " * 40 + "What does R7 mean?" if narrative_field == "claim"
                        else "Inspect the recorded label. " + "R7 is a literal file label. " * 40),
    }]
    request = AliasDialogue(ctx, "planner", call_id="fixed").encode(pack_request(body, campaign_contract.system_prompt("planner")))
    decoded = restore_input(request["wire_validation_payload"], request["reference_transport"])
    assert json.loads(decoded) == json.loads(request["validation_payload"])
    shown = json.loads(request["payload"])["hypotheses"][0]
    assert shown["description"] == body["hypotheses"][0]["description"]
    assert shown["reference_origin"]["status"] == "unrecorded"
    assert origin({"description": "filename R7"}, request["reference_transport"])["bindings"] == {}
    for key in ("hypotheses", "core_hypotheses"):
        STEP_IMPLEMENTATIONS[key](json_body := json.loads(request["payload"]))
        assert json_body["hypotheses"][0]["reference_origin"] == shown["reference_origin"]


@pytest.mark.parametrize('role', ['planner', 'supervisor'])
@pytest.mark.parametrize('bad_lookup', [
    {'needs_context_refs': ['R999999']},
    {'needs_context_refs': 7},
    {'needs_context_pages': [{'ref': 'R999999', 'field': 'metrics', 'offset': 0, 'limit': 1}]},
])
def test_bad_alias_lookup_is_typed_refusal_then_valid_choice(campaign, monkeypatch, role, bad_lookup):
    from trex.llm.context_packing import REFUSAL_KEY
    from trex.tests.fixtures.dependency_local_failure import modern_view
    _, evidence = campaign
    evidence = modern_view(evidence, monkeypatch)
    evidence = aliased(evidence); ctx = evidence.task_context
    h = planner._materialize_cards(final(card(evidence)), target_id=evidence.target_id, tick_id=1)[0]
    candidates = campaign_contract.build_candidates([h], evidence)
    good = final(card(evidence)) if role == 'planner' else compact_output(candidates[0].candidate_id)
    client = MagicMock()
    def provider(messages, **kw):
        if client.chat.call_count == 1:
            value = {'snapshot_id': ctx['snapshot_id'], 'rationale': 'Inspect source.', **bad_lookup}
        else:
            body = json.loads(messages[0]['content'])
            assert body[REFUSAL_KEY][0]['reason_code'] == 'invalid_alias_reference'
            assert not body.get('context_expansions')
            value = good
        out = wire_reply(value, messages, ctx, role)
        out.usage.update(input_tokens=10, output_tokens=3, attempt_count=1)
        return out
    client.chat.side_effect = provider
    module = planner if role == 'planner' else supervisor
    monkeypatch.setattr(module, 'create_client', lambda *a, **kw: client)
    out = (planner.call_planner(evidence, [], [], tick_id_int=1) if role == 'planner'
           else supervisor.call_supervisor(evidence, [h], candidates))
    assert out.valid and client.chat.call_count == 2, out.fail_reason
    assert out.usage['input_tokens'] == 20 and out.usage['attempt_count'] == 2
    assert len(out.usage['context_calls']) == 2
    assert 'R999999' in out.usage['context_calls'][0]['raw_response'] or bad_lookup == {'needs_context_refs': 7}


@pytest.mark.parametrize('mode,expected_calls,reason', [
    ('repeat', 3, 'context_lookup_budget_exhausted'),
    ('stale', 1, 'reference_view_mismatch'),
    ('unverified', 1, 'Provider identity is unverified'),
    ('legacy_policy', 1, 'unknown_unshown_or_nonalias_reference'),
])
def test_bad_alias_lookup_preserves_integrity_and_round_ceiling(campaign, monkeypatch, mode, expected_calls, reason):
    from trex.llm import lookup_dialogue
    from trex.tests.fixtures.dependency_local_failure import modern_view
    _, evidence = campaign
    if mode != 'legacy_policy':
        evidence = modern_view(evidence, monkeypatch)
    evidence = aliased(evidence); ctx = evidence.task_context
    client = MagicMock()
    def provider(messages, **kw):
        out = wire_reply({'snapshot_id':ctx['snapshot_id'], 'needs_context_refs':['R999999'],
                          'rationale':'Inspect source.'}, messages, ctx, 'planner')
        if mode == 'stale':
            obj = json.loads(out.text); obj['reference_view_id'] = digest('other view'); out.text = json.dumps(obj)
        if mode == 'unverified': out.usage['resolved_model_status'] = 'mismatch'
        return out
    if mode == 'legacy_policy': monkeypatch.setattr(lookup_dialogue, '_recovering', lambda: False)
    client.chat.side_effect = provider
    monkeypatch.setattr(planner, 'create_client', lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert not out.valid and client.chat.call_count == expected_calls
    assert reason in out.fail_reason
    assert len(out.usage['context_calls']) == expected_calls
