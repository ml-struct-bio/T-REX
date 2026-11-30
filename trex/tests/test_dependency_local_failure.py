"""Local failure isolation: a bad card, failed lookup or timeout keeps independently supported choices."""
import copy
import json
from dataclasses import replace
from unittest.mock import MagicMock
import pytest

from trex import planner, supervisor, campaign_contract, decision_dependencies as dep
from trex.identity import digest, ContextIntegrityError
from trex.llm.claude_cli_client import ClaudeCLIError
from trex.execution.deadline import PlanningDeadlineReached
from trex.tests.fixtures.campaign_control import bridge, campaign, card
from trex.tests.test_dependency_redecision import gated, final, hide_rows
from trex.tests.fixtures.output_contract_v2 import profile, response


from trex.tests.fixtures.dependency_local_failure import modern_view, two_parents  # noqa: F401


@pytest.mark.parametrize('field', ['comparison_refs', 'requested_observations'])
@pytest.mark.parametrize('modern', [False, True])
def test_bad_card_does_not_discard_good_card(campaign, monkeypatch, field, modern):
    _, evidence = campaign
    evidence = modern_view(evidence, monkeypatch)
    if modern:
        evidence = gated(evidence)
    good = card(evidence)
    bad = copy.deepcopy(good)
    bad[field] = 1
    obj = final(good)
    obj['cards'] = [bad, good]
    client = MagicMock()
    client.chat.return_value = response(obj)
    monkeypatch.setattr(planner, 'create_client', lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    print({'case': field, 'modern': modern, 'valid': out.valid,
           'cards': len(out.cards), 'failure': out.fail_reason})
    assert out.valid and len(out.cards) == 1, out.fail_reason
    assert json.loads(out.raw_text) == obj
    assert out.usage["context_calls"][0]["raw_response"] == out.raw_text
    assert client.chat.call_count == 1


def test_failed_auto_lookup_preserves_already_supported_card(campaign, monkeypatch):
    from dataclasses import replace
    from trex.schemas import ResultRecord
    from trex.execution import campaign_runtime as runtime
    import json
    adapter, evidence = campaign
    original = next(adapter.archive.iter_records(ResultRecord))
    adapter.archive.append(replace(original, result_id='independent_parent'))
    evidence = gated(modern_view(replace(evidence, task_context=runtime.project(adapter, evidence)), monkeypatch))
    prompt = planner.build_user_prompt
    def visible(*args, **kwargs):
        body = json.loads(prompt(*args, **kwargs))
        body['task_context']['input_rows'] = [r for r in body['task_context']['input_rows']
            if r['ref']['local_id'] == 'independent_parent']
        body['task_context'].pop('input_row_index', None)
        return json.dumps(body)
    monkeypatch.setattr(planner, 'build_user_prompt', visible)
    blocked = card(evidence)
    good = copy.deepcopy(blocked)
    good['comparison_refs'] = [{'ref': r['ref']} for r in evidence.task_context['input_rows']
        if r['ref']['local_id'] == 'independent_parent']
    good['proposals'][0]['execution_parent_ref'] = good['comparison_refs'][0]['ref']
    obj = final(blocked)
    obj['cards'].append(good)
    client = MagicMock()
    client.chat.side_effect = [response(obj), TimeoutError('review synthetic redecision timeout')]
    monkeypatch.setattr(planner, 'create_client', lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    print({'case': 'redecision_timeout', 'valid': out.valid, 'cards': len(out.cards),
           'failure': out.fail_reason, 'calls': client.chat.call_count,
           'dependencies': out.usage.get('decision_dependencies')})
    assert out.valid and len(out.cards) == 1, out.fail_reason


@pytest.mark.parametrize('role', ['planner', 'supervisor'])
@pytest.mark.parametrize("aliases", [False, True])
@pytest.mark.parametrize("transport", ["builtin", "claude"])
def test_timeout_retains_only_supported_choice_and_original_view(campaign, monkeypatch, role, aliases,
                                                                 transport):
    from trex.tests.fixtures.campaign_control import action
    from trex.tests.fixtures.output_compaction import compact_output
    from trex.tests.fixtures.reference_transport_runtime import wire_reply
    from trex.execution.control_actions import apply_actions
    module = planner if role == "planner" else supervisor
    adapter, evidence, blocked, good = two_parents(campaign, monkeypatch, module, aliases)
    obj = final(blocked)
    obj["cards"].append(good)
    hypotheses = planner._materialize_cards(obj, target_id=evidence.target_id, tick_id=1)
    candidates = campaign_contract.build_candidates(hypotheses, evidence)
    if role == "supervisor":
        obj = compact_output(candidates[0].candidate_id)
        second = copy.deepcopy(obj["candidate_decisions"][0])
        second.update(candidate_id=candidates[1].candidate_id, global_rank=2)
        obj["candidate_decisions"].append(second)
        obj["actions"] = [action(evidence, c, budget=.1) for c in candidates]
    failure = (TimeoutError("synthetic in-flight timeout") if transport == "builtin" else
               ClaudeCLIError("CLI exhausted timeout", usage={"failure_kind": "timeout",
                   "resolved_model_status": "unknown", "cost_usd": .05,
                   "input_tokens": 13, "output_tokens": 1, "attempt_count": 1}))
    client = MagicMock()
    def reply(messages, **kw):
        if client.chat.call_count > 1:
            raise failure
        result = wire_reply(obj, messages, evidence.task_context, role) if aliases else response(obj)
        result.usage.update(cost_usd=.1, input_tokens=10, output_tokens=2, attempt_count=1)
        return result
    client.chat.side_effect = reply
    monkeypatch.setattr(module, "create_client", lambda *a, **kw: client)
    if role == "planner":
        out = planner.call_planner(evidence, [], [], tick_id_int=1)
        assert out.valid and len(out.cards) == 1, out.fail_reason
        kept = campaign_contract.build_candidates(out.cards, evidence)
        assert len(kept) == 1 and kept[0].parent_result_id == "independent_parent"
    else:
        out = supervisor.call_supervisor(evidence, hypotheses, candidates,
            cfg=supervisor.SupervisorCallConfig())
        assert out.valid, out.fail_reason
        assert len(out.actions) == 1
        assert out.actions[0]["subject_ref"]["local_id"] == candidates[1].candidate_id
        launches, _ = campaign_contract.select_launches(evidence, candidates, out,
            slots=1, tick_id="timeout-recovery", fallback_reason=None)
        assert len(launches) == 1 and launches[0].candidate_id == candidates[1].candidate_id
        apply_actions(adapter, evidence.task_context, out.actions, [candidates[1]],
                      decision_id="timeout-recovery", selected_launches=launches)
        batches = adapter.ledger.read()["batches"]
        assert candidates[0].candidate_id not in batches
        assert batches[candidates[1].candidate_id]["dispatch_state"] == "reserved"
    assert client.chat.call_count == 2
    calls = out.usage["context_calls"]
    assert len(calls) == 2 and calls[1]["failure_kind"] == "timeout"
    assert calls[1]["raw_response"] is None
    assert out.raw_text == calls[0]["raw_response"]
    assert out.usage["input_artifact"] == calls[0]["input_artifact"] != calls[1]["input_artifact"]
    assert out.usage["decision_response_call_index"] == 0
    assert out.usage["decision_dependencies"] == calls[0]["decision_dependencies"]
    assert out.usage["dependency_deferrals"]["reason"] == "redecision_timeout"
    assert out.usage["resolved_model_status"] == "verified"  # identity of retained response
    if transport == "claude":
        assert out.usage["input_tokens"] == 23 and out.usage["output_tokens"] == 3
        assert out.usage["cost_usd"] == pytest.approx(.15)
    else:
        assert out.usage["cost_usd"] is None
    if aliases:
        assert out.usage["reference_transport"] == calls[0]["reference_transport"]
        assert (calls[0]["reference_transport"]["reference_view_id"] !=
                calls[1]["reference_transport"]["reference_view_id"])


@pytest.mark.parametrize("failure", [
    ClaudeCLIError("model mismatch", usage={"resolved_model_status": "mismatch", "failure_kind": "timeout"}),
    ClaudeCLIError("authentication", usage={"failure_kind": "authentication"}),
    ContextIntegrityError("frozen source mismatch"),
    PlanningDeadlineReached("campaign deadline"),
    ValueError("ordinary error mentioning timeout"),
])
def test_hard_errors_do_not_use_timeout_recovery(campaign, monkeypatch, failure):
    _, evidence, blocked, good = two_parents(campaign, monkeypatch, planner, False)
    obj = final(blocked)
    obj["cards"].append(good)
    client = MagicMock()
    client.chat.side_effect = [response(obj), failure]
    monkeypatch.setattr(planner, "create_client", lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert not out.valid and not out.cards
    assert "dependency_deferrals" not in out.usage


@pytest.mark.parametrize("role, field", [("planner", "cards"), ("supervisor", "actions"),
                                          ("supervisor", "candidate_decisions")])
@pytest.mark.parametrize("bad", [1, "not-a-list", {"not": "a list"}])
def test_dependency_prepass_leaves_malformed_envelopes_to_existing_validator(campaign, role, field, bad):
    _, evidence = campaign
    evidence = gated(evidence)
    obj = {field: bad}
    before = copy.deepcopy(obj)
    assessment = dep.assess(obj, role=role, context=evidence.task_context,
                            payload="{}", candidates=[])
    assert assessment["proposals"] == []
    assert obj == before


def test_all_cards_deferred_names_the_missing_components(campaign, monkeypatch):
    """Every card set aside for unseen row components is reported as such, not as no_cards."""
    from trex.schemas import ResultRecord
    from trex.execution import campaign_runtime as runtime
    adapter, evidence = campaign
    original = next(adapter.archive.iter_records(ResultRecord))
    adapter.archive.append(replace(original, result_id='independent_parent'))
    evidence = gated(modern_view(replace(evidence, task_context=runtime.project(adapter, evidence)), monkeypatch))
    prompt = planner.build_user_prompt
    def visible(*args, **kwargs):
        body = json.loads(prompt(*args, **kwargs))
        body['task_context']['input_rows'] = [r for r in body['task_context']['input_rows']
            if r['ref']['local_id'] == 'independent_parent']
        body['task_context'].pop('input_row_index', None)
        return json.dumps(body)
    monkeypatch.setattr(planner, 'build_user_prompt', visible)
    client = MagicMock()
    client.chat.side_effect = [response(final(card(evidence))), TimeoutError('review synthetic redecision timeout')]
    monkeypatch.setattr(planner, 'create_client', lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert not out.valid and out.fail_reason.startswith('schema_fail:cards_deferred:'), out.fail_reason
    assert 'card[0] needs' in out.fail_reason and 'no_cards' not in out.fail_reason


def test_deferred_cards_reason_lists_cards_refs_and_components():
    assessment = {"reason": "redecision_timeout", "proposals": [
        {"proposal": "cards:0", "eligible": False,
         "missing": [{"ref": {"kind": "result", "local_id": "r1"}, "components": ["scope", "execution_history"]}]},
        {"proposal": "cards:1", "eligible": True}]}
    text = planner.deferred_cards_reason(assessment)
    assert text.startswith("cards_deferred:") and "(redecision_timeout)" in text
    assert "card[0] needs result r1: scope, execution_history" in text and "card[1]" not in text
    # Scoped components come from the parents scope, not from the original row, and the
    # stated request is one the scope validator accepts as written.
    from trex import context_discovery
    shown = json.loads(text.split("needs_context_scopes ", 1)[1].split(" | ")[0].rsplit(". Look", 1)[0])
    assert shown == [{"collection": "parents", "where": {"local_id": "r1"}, "offset": 0, "limit": 1}]
    assert context_discovery.validate(shown[0])["where"] == {"local_id": "r1"}
    assert "needs_context_refs" not in text


def test_deferred_cards_reason_sends_metrics_only_gaps_to_the_row_lookup():
    assessment = {"proposals": [{"proposal": "cards:0", "eligible": False,
                                 "missing": [{"ref": {"kind": "result", "local_id": "r2"}, "components": ["metrics"]}]}]}
    text = planner.deferred_cards_reason(assessment)
    assert "result r2: metrics -> look up with needs_context_refs" in text and "parents" not in text
