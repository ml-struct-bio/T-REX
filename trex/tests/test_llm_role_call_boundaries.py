"""LLM-path boundaries: role schemas, multi-turn objects, re-ask ids and charges, launch waves and citations.

Synthetic providers only; no model-quality claim.
"""

from trex.tests.fixtures.campaign_control import bridge
import copy
import json
from unittest.mock import MagicMock
import pytest
from trex import supervisor
from trex.tests.fixtures.campaign_control import campaign
from trex.tests.fixtures.output_compaction import compact_output
from trex.tests.fixtures.output_contract_v2 import profile, response
from trex.tests.fixtures import prompt_growth as growth

from trex.tests.fixtures.llm_role_call_boundaries import (  # noqa: F401
    _trace_v2_supervisor_inputs,
    _with_usage,
    _bad_and_good,
)


def _supervise(monkeypatch, evidence, hypotheses, candidates, responses):
    client = MagicMock()
    client.chat.side_effect = [response(obj) for obj in responses]
    monkeypatch.setattr(supervisor, 'create_client', lambda *a, **kw: client)
    out = supervisor.call_supervisor(evidence, hypotheses, candidates, cfg=supervisor.SupervisorCallConfig())
    return (out, client)

def test_trace_profile_unknown_candidate_is_classified_before_display_fields():
    """A typo'd candidate_id under a compact profile is reported as an unknown candidate before any display-field check (no repair)."""
    obj = compact_output('typo')
    (ok, why) = supervisor._validate_schema(copy.deepcopy(obj), {'real'}, require_explicit_trace=True)
    assert not ok and 'unknown_candidate_id:typo' in why, why
    incomplete = compact_output('real')
    incomplete['candidate_decisions'][0]['reasoning_trace'] = ' '
    (ok, why) = supervisor._validate_schema(incomplete, {'real'}, require_explicit_trace=True)
    assert not ok and why == 'dec[0]:explicit_reasoning_trace_required', why
    (ok, why) = supervisor._validate_schema(compact_output('real'), {'real'})
    assert ok and why == '', why

def test_trace_v2_unknown_candidate_returns_to_role_cycle(monkeypatch):
    (evidence, hypotheses, candidates) = _trace_v2_supervisor_inputs(monkeypatch)
    good = compact_output(candidates[0].candidate_id)
    typo = copy.deepcopy(good)
    typo['candidate_decisions'][0]['candidate_id'] = candidates[0].candidate_id + 'x'
    (out, client) = _supervise(monkeypatch, evidence, hypotheses, candidates, [typo, good])
    assert client.chat.call_count == 1 and 'schema_repair' not in out.usage
    assert not out.valid and 'unknown_candidate_id' in out.fail_reason
    assert out.candidate_decisions == []

def _stream_client(monkeypatch, events):
    import subprocess
    from trex.llm import claude_cli_client as cli
    monkeypatch.setattr(cli, 'cli_metadata', lambda *a: {'provider': 'claude_cli', 'cli_version': '2.1.284', 'auth_method': 'claude.ai'})
    client = cli.ClaudeCLIClient(binary='/usr/bin/true', capture_thinking=True, enable_thinking=True, max_retries=0)
    stdout = '\n'.join((json.dumps(e) for e in events))
    monkeypatch.setattr(client, '_run', lambda *a, **kw: subprocess.CompletedProcess([], 0, stdout, ''))
    return client

def _turn(stop):
    return {'type': 'stream_event', 'event': {'type': 'message_delta', 'delta': {'stop_reason': stop}, 'usage': {'iterations': []}}}

def _final(text, turns, stop='end_turn'):
    from trex.tests.fixtures.claude_cli_client import envelope
    return envelope(result=text, num_turns=turns, stop_reason=stop)
PLANNER_OBJECT = json.dumps({'abstain': False, 'confidence': 0.4, 'cards': [], 'rationale': 'complete'})

@pytest.mark.parametrize('stops', [['end_turn', 'end_turn'], ['tool_use', 'end_turn']])
def test_complete_multi_turn_object_is_accepted(monkeypatch, stops):
    """A complete JSON object from a multi-turn answer (including one with a tool_use turn) is accepted."""
    client = _stream_client(monkeypatch, [*map(_turn, stops), _final(PLANNER_OBJECT, len(stops))])
    out = client.chat([{'role': 'user', 'content': 'decide'}])
    assert out.text == PLANNER_OBJECT
    assert out.usage['cli_turn_limit_status'] == 'multi_turn_complete_object'
    assert out.usage['cli_turn_stop_reasons'] == stops
    assert out.usage['resolved_model_status'] == 'verified'

@pytest.mark.parametrize('events,turns', [([_turn('max_tokens'), _turn('end_turn')], 2), ([_turn('end_turn')], 2), ([_turn('end_turn'), _turn('end_turn')], 2)])
def test_unverifiable_or_truncated_multi_turn_is_still_rejected(monkeypatch, events, turns):
    from trex.llm import claude_cli_client as cli
    text = PLANNER_OBJECT if events[0]['event']['delta']['stop_reason'] == 'max_tokens' or len(events) < turns else 'Here is the answer: ' + PLANNER_OBJECT
    client = _stream_client(monkeypatch, [*events, _final(text, turns)])
    truncated = events[0]['event']['delta']['stop_reason'] == 'max_tokens'
    with pytest.raises(cli.ClaudeCLIError, match='Truncated' if truncated else 'one-turn contract') as exc:
        client.chat([{'role': 'user', 'content': 'decide'}])
    assert exc.value.usage['failure_kind'] == ('truncation' if truncated else 'cli_turn_contract')
    if not truncated:
        assert exc.value.usage['cli_turn_limit_status'] == 'unqualified'
    assert exc.value.usage['rejected_public_text'] == text

def test_fragment_or_two_objects_are_not_one_complete_object(monkeypatch):
    from trex.llm import claude_cli_client as cli
    for text in ('"cards": []}', PLANNER_OBJECT + '\n' + PLANNER_OBJECT, '[' + PLANNER_OBJECT + ']'):
        client = _stream_client(monkeypatch, [_turn('end_turn'), _turn('end_turn'), _final(text, 2)])
        with pytest.raises(cli.ClaudeCLIError, match='one-turn contract'):
            client.chat([{'role': 'user', 'content': 'decide'}])

def test_multi_turn_object_still_passes_through_the_role_schema(campaign, monkeypatch):
    """The client keeps the object; the Planner's validator still decides."""
    from trex import planner
    from trex.llm.base import LLMResponse
    from trex.tests.fixtures.campaign_control import card
    (_, evidence) = campaign
    (good, bad) = (card(evidence), card(evidence))
    del bad['description']
    raw = {'abstain': False, 'confidence': 0.5, 'cards': [good, bad], 'rationale': 'two turns'}
    client = MagicMock()
    client.chat.return_value = LLMResponse(text=json.dumps(raw), usage={'resolved_model_status': 'verified', 'cli_turn_limit_status': 'multi_turn_complete_object'})
    monkeypatch.setattr(planner, 'create_client', lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert out.valid and len(out.cards) == 1
    assert [r['index'] for r in out.usage['card_rejections']] == [1]
SUMMARY = '{"abstain":false,"confidence":0.4,"rationale":"There are no strict results yet."}'
CARDS = '{"abstain":false,"confidence":0.4,"rationale":"See above.","cards":[{"claim":"x"}]}'

@pytest.mark.parametrize('text,expected', [(SUMMARY + '\n\nWait — the output must contain cards. Corrected output:\n\n' + CARDS, 'cards'), (SUMMARY + '\n\nCards:\n\n```json\n' + CARDS + '\n```', 'cards'), (SUMMARY + '\n\nCards:\n\n```json\n[\n  {"claim":"x","cards":[]}\n]\n```', 'none'), (SUMMARY + '\n' + CARDS + '\n' + CARDS, 'cards'), (SUMMARY + '\n' + CARDS + '\n' + CARDS.replace('"x"', '"y"'), 'none'), (CARDS + '\n' + SUMMARY, 'cards'), ('{"snapshot_id":"s","needs_context_refs":[],"rationale":"r"}\n' + CARDS, 'none')])
def test_parse_uses_the_single_top_level_object_with_cards(monkeypatch, text, expected):
    from trex import planner
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    obj = planner._extract_json(text)
    kind = 'none' if obj is None else 'cards' if 'cards' in obj else 'lookup' if 'needs_context_refs' in obj else 'summary'
    assert kind == expected

def test_parse_never_promotes_from_malformed_or_legacy_output(monkeypatch):
    from trex import planner
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    assert planner._extract_json('{"abstain": false, "cards": [' + CARDS) is None
    assert planner._extract_json(SUMMARY + '\n' + '{"x": ' + CARDS + ', BROKEN') is None

def test_parse_planner_uses_the_cards_object_and_records_the_selection(campaign, monkeypatch):
    from trex import planner
    from trex.llm.base import LLMResponse
    from trex.tests.fixtures.campaign_control import card
    (_, evidence) = campaign
    full = {'abstain': False, 'confidence': 0.5, 'cards': [card(evidence)], 'rationale': 'full'}
    text = SUMMARY + '\n\nWait — corrected output:\n\n' + json.dumps(full)
    client = MagicMock()
    client.chat.return_value = LLMResponse(text=text, usage={'resolved_model_status': 'verified'})
    monkeypatch.setattr(planner, 'create_client', lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert out.valid and len(out.cards) == 1, out.fail_reason
    assert out.raw_text == text
    assert out.usage['output_object_selection'] == {'rule': 'unique_complete_outer_response', 'role': 'planner', 'top_level_objects': 2, 'selected_index': 1}

def test_reask_cards_get_attempt_scoped_ids(campaign, monkeypatch):
    """Re-asked cards get attempt-scoped ids, so a re-ask's card never overwrites ``hyp_T_00`` and
    the attempt-0 rejection receipt names a card that exists."""
    from trex import live_tick
    from trex.execution.control_actions import load_rejections
    from trex.planner import _materialize_cards
    from trex.schemas import HypothesisCard, PlannerOutput, SupervisorOutput
    from trex.tests.fixtures.campaign_control import card
    (adapter, _) = campaign
    attempts = []

    def planner(evidence, **kwargs):
        attempts.append(kwargs.get('attempt', 0))
        value = card(evidence)
        if len(attempts) == 1:
            value['requested_observations'][0]['protocol_id'] = 'unregistered'
        hypothesis = _materialize_cards({'cards': [value]}, target_id=evidence.target_id, tick_id=1, attempt=kwargs.get('attempt', 0))[0]
        return PlannerOutput(True, False,  None, [hypothesis], 'fixture', '{}', {'resolved_model_status': 'verified'})

    def abstain(evidence, hypotheses, candidates, **kwargs):
        return SupervisorOutput(True, True,  None, {'explore': 1.0, 'exploit': 0.0, 'rescue': 0.0}, [], 'abstain', '{}', {'resolved_model_status': 'verified'}, [])
    monkeypatch.setattr(live_tick, 'call_planner', planner)
    monkeypatch.setattr(live_tick, 'call_supervisor', abstain)
    live_tick.run_live_tick(adapter.archive, adapter.target, tick_id='p1', tick_id_int=1, elapsed_wall_h=0.01, remaining_wall_h=1, available_slots_override=1)
    assert attempts == [0, 1]
    [receipt] = load_rejections(adapter)
    latest = {h.hypothesis_id: h for h in adapter.archive.iter_records(HypothesisCard)}
    assert receipt['subject_ref']['local_id'] == 'hyp_0001_00'
    assert latest['hyp_0001_00'].requested_observations[0]['protocol_id'] == 'unregistered'
    assert latest['hyp_0001_r1_00'].requested_observations[0]['protocol_id'] == 'canonical_af2_target_aligned'
    assert all((not hasattr(h, 'status') for h in latest.values()))
    assert set(latest) == {'hyp_0001_00', 'hyp_0001_r1_00'}

def test_call_planner_scopes_ids_by_attempt(campaign, monkeypatch):
    from trex import planner
    from trex.tests.fixtures.campaign_control import card
    (_, evidence) = campaign
    raw = {'abstain': False, 'confidence': 0.5, 'cards': [card(evidence)], 'rationale': ''}
    client = MagicMock()
    client.chat.return_value = response(raw)
    monkeypatch.setattr(planner, 'create_client', lambda *a, **kw: client)
    first = planner.call_planner(evidence, [], [], tick_id_int=7)
    second = planner.call_planner(evidence, [], [], tick_id_int=7, attempt=1)
    assert [c.hypothesis_id for c in first.cards] == ['hyp_0007_00']
    assert [c.hypothesis_id for c in second.cards] == ['hyp_0007_r1_00']







def test_no_unissued_inner_attempt_is_charged(monkeypatch):
    from trex.llm.claude_cli_client import ClaudeCLIError
    (evidence, hypotheses, candidates) = _trace_v2_supervisor_inputs(monkeypatch)
    (bad, _) = _bad_and_good(candidates)
    original = _with_usage(bad, cost_usd=1.0, output_tokens=10, stop_reason='end_turn', context_budget={'input_tokens': 90000, 'reserved_output_tokens': 32768, 'safety_margin_tokens': 256, 'max_model_len': 131072})
    failure = ClaudeCLIError('Input context budget exceeded', usage={'cost_usd': 0.5, 'output_tokens': 3, 'resolved_model_status': 'unknown', 'stop_reason': 'max_tokens', 'context_budget': {'input_tokens': 99000, 'reserved_output_tokens': 32768, 'safety_margin_tokens': 256, 'max_model_len': 131072}})
    client = MagicMock()
    client.chat.side_effect = [original, failure]
    monkeypatch.setattr(supervisor, 'create_client', lambda *a, **kw: client)
    out = supervisor.call_supervisor(evidence, hypotheses, candidates, cfg=supervisor.SupervisorCallConfig())
    assert client.chat.call_count == 1 and 'schema_repair' not in out.usage
    assert out.usage['context_budget']['input_tokens'] == 90000
    assert out.usage['resolved_model_status'] == 'verified' and out.usage['stop_reason'] == 'end_turn'
    assert out.usage['cost_usd'] == pytest.approx(1.0) and out.usage['output_tokens'] == 10

def test_unissued_second_answer_cannot_replace_original_metadata(monkeypatch):
    (evidence, hypotheses, candidates) = _trace_v2_supervisor_inputs(monkeypatch)
    (bad, good) = _bad_and_good(candidates)
    (out, _) = _supervise_with(monkeypatch, evidence, hypotheses, candidates, [_with_usage(bad, stop_reason='end_turn', output_tokens=5), _with_usage(bad, stop_reason='other', output_tokens=7)])
    assert not out.valid and 'schema_repair' not in out.usage
    assert out.usage['stop_reason'] == 'end_turn' and out.usage['output_tokens'] == 5
    (out, _) = _supervise_with(monkeypatch, evidence, hypotheses, candidates, [_with_usage(bad, stop_reason='end_turn', output_tokens=5), _with_usage(good, stop_reason='other', output_tokens=7)])
    assert not out.valid and 'schema_repair' not in out.usage
    assert out.usage['stop_reason'] == 'end_turn' and out.usage['output_tokens'] == 5

def _supervise_with(monkeypatch, evidence, hypotheses, candidates, responses):
    client = MagicMock()
    client.chat.side_effect = responses
    monkeypatch.setattr(supervisor, 'create_client', lambda *a, **kw: client)
    out = supervisor.call_supervisor(evidence, hypotheses, candidates, cfg=supervisor.SupervisorCallConfig())
    return (out, client)

def _two_launches(evidence):
    from dataclasses import replace
    from trex.tests.fixtures.campaign_control import built
    (_, first) = built(evidence)
    return (first, replace(first, candidate_id=first.candidate_id + 'second'))

@pytest.fixture
def structural_rules(monkeypatch):
    from trex import decision_rule_profiles
    monkeypatch.setattr(decision_rule_profiles, 'a5x_decision_rules', lambda : True)

def test_wave_one_invalid_continue_rejects_only_its_launch(campaign, structural_rules):
    """One invalid continue rejects only its own launch, not the other valid launches of the wave."""
    from trex.execution.control_actions import apply_actions
    from trex.identity import digest
    from trex.tests.fixtures.campaign_control import action, launch
    (adapter, evidence) = campaign
    (first, second) = _two_launches(evidence)
    bad = action(evidence, second)
    bad['reason_refs'] = [{**evidence.task_context['summary_ref'], 'row_sha256': digest('forged')}]
    result = apply_actions(adapter, evidence.task_context, [action(evidence, first), bad], [first, second], decision_id='wave1', selected_launches=[launch(first), launch(second)])
    assert list(result) == [first.candidate_id]
    # The rejected continue is the candidate's one receipt; it is not also reported as missing.
    assert [r.code for r in result.rejected] == ['evidence_ref_invalid']
    batches = adapter.ledger.read()['batches']
    assert first.candidate_id in batches and second.candidate_id not in batches

def test_wave_malformed_continue_has_one_rejection_receipt(campaign, structural_rules):
    """A continue with a malformed lease_expires_at gets one schema_invalid receipt and no
    missing_resource_lease receipt for the same candidate; a selected candidate with no continue
    at all is still reported missing."""
    from dataclasses import replace
    from trex.execution.control_actions import apply_actions, load_rejections, refreshed_context
    from trex.tests.fixtures.campaign_control import action, launch
    (adapter, evidence) = campaign
    (first, second) = _two_launches(evidence)
    third = replace(first, candidate_id=first.candidate_id + 'third')
    malformed = action(evidence, second)
    malformed['resource_increment']['lease_expires_at'] = 'soon'
    result = apply_actions(adapter, evidence.task_context, [action(evidence, first), malformed], [first, second, third],
                           decision_id='malformed', selected_launches=[launch(first), launch(second), launch(third)])
    assert list(result) == [first.candidate_id]
    assert [(r.code, r.subject_ref['local_id']) for r in result.rejected] == [
        ('schema_invalid', second.candidate_id), ('missing_resource_lease', third.candidate_id)]
    assert [(row['code'], row['subject_ref']['local_id']) for row in result.rejection_receipts] == [
        ('schema_invalid', second.candidate_id), ('missing_resource_lease', third.candidate_id)]
    assert sorted(row['code'] for row in load_rejections(adapter, decisions=adapter.ledger.read()['scientific_decisions'])) == [
        'missing_resource_lease', 'schema_invalid']
    shown = refreshed_context(adapter, evidence).task_context['previous_rejections']
    assert sorted((row['code'], row['subject_ref']['local_id']) for row in shown) == sorted([
        ('schema_invalid', second.candidate_id), ('missing_resource_lease', third.candidate_id)])

def test_wave_duplicate_launch_rejects_only_itself(campaign, structural_rules):
    from trex.execution.control_actions import apply_actions
    from trex.tests.fixtures.campaign_control import action, launch
    (adapter, evidence) = campaign
    (first, second) = _two_launches(evidence)
    apply_actions(adapter, evidence.task_context, [action(evidence, first)], [first], decision_id='start', selected_launches=[launch(first)])
    again = action(evidence, first)
    again['request_id'] = 'continue:again'
    result = apply_actions(adapter, evidence.task_context, [again, action(evidence, second)], [first, second], decision_id='again', selected_launches=[launch(first), launch(second)])
    assert list(result) == [second.candidate_id]
    assert [r.code for r in result.rejected] == ['duplicate_candidate']

def test_single_worker_reservation_across_decision_dispatch_and_extension(campaign, structural_rules, monkeypatch):
    from trex.execution import allocation_accounting as aa, control_actions
    from trex.tests.fixtures.campaign_control import action, launch

    adapter, evidence = campaign
    start = evidence.task_context["current_time_unix"]
    clock = [start]
    monkeypatch.setattr(aa.time, "time", lambda: clock[0])
    aa.begin(adapter, max_wall_h=1, worker_gpu_count=3, allocated_gpu_count=4,
             deadline=start + 1800, now=start, job_id="501",
             reader=lambda job: dict(job_id=job, start=start, end=None, allocated_gpu_count=4, state="RUNNING"))
    evidence = control_actions.refreshed_context(adapter, evidence)
    first, second = _two_launches(evidence)
    assert supervisor._candidate_for_prompt(first, evidence=evidence)["max_generation_gpu_h_now"] == 0.5
    limit = adapter.ledger.summary()["total_gpu_h"]
    first_action = action(evidence, first, budget=limit)
    sibling = action(evidence, second, budget=0.1)
    kwargs = dict(decision_id="paired", selected_launches=[launch(first), launch(second)], dispatch_slots=2)
    def admit():
        return control_actions.apply_actions(adapter, evidence.task_context, [first_action, sibling],
                                             [first, second], **kwargs)
    assert list(admit()) == [first.candidate_id, second.candidate_id]
    clock[0] += 180
    assert admit().replayed
    b = adapter.ledger.read()["batches"][first.candidate_id]
    assert b["approval_action"] == first_action and b["cap_gpu_h"] == 0.5
    adapter.ledger.dispatch_generation(first.candidate_id, token="claim-one-worker")
    assert adapter.ledger.read()["batches"][first.candidate_id]["cap_gpu_h"] == pytest.approx(0.45)
    clock[0] += 180
    updated = control_actions.refreshed_context(adapter, evidence)
    extension = action(updated, first, verb="extend", kind="batch", budget=1)
    extension["resource_increment"]["lease_expires_at"] = start + 1800
    result = control_actions.apply_actions(adapter, updated.task_context, [extension], [], decision_id="extend")
    assert result.responses[extension["request_id"]]["cap_gpu_h"] == pytest.approx(0.45)
    assert adapter.ledger.read()["batches"][second.candidate_id]["cap_gpu_h"] == 0.1


def test_wave_launches_are_priced_in_global_rank_order(campaign, structural_rules):
    from trex.execution.control_actions import apply_actions
    from trex.llm.context_packing import _candidates, _core_candidates
    from trex.supervisor import _candidate_for_prompt
    from trex.tests.fixtures.campaign_control import action, launch
    adapter, evidence = campaign
    first, second = _two_launches(evidence)
    snapshot = evidence.task_context
    cost_per_row = snapshot["decision_focus"]["affordable_options"]["canonical_evaluation_reservation_per_unique_sequence_gpu_h"]
    budget = adapter.ledger.summary()
    available = budget["total_gpu_h"] - budget["spent_gpu_h"] - budget["reserved_gpu_h"]
    evaluation = first.config_delta["num_sequences"] * cost_per_row
    headroom = available - evaluation
    display = {"candidates": [_candidate_for_prompt(c, evidence=evidence) for c in (first, second)]}
    for compact in (lambda x: x, _candidates, _core_candidates):
        compact(display)
        assert [c["max_generation_gpu_h_now"] for c in display["candidates"]] == pytest.approx([headroom] * 2)

    # Individually affordable at the same snapshot, jointly above the shared ledger ceiling.
    native = 0.6 * headroom
    total = native + evaluation
    result = apply_actions(adapter, snapshot, [action(evidence, c, budget=native) for c in (first, second)],
                           [first, second], decision_id="ranked", selected_launches=[launch(second), launch(first)])
    assert list(result) == [second.candidate_id]
    [rejected] = result.rejected
    assert (rejected.code, rejected.subject_ref["local_id"]) == ("resource_ceiling", first.candidate_id)
    assert f"generation {native:.6g} + evaluation {evaluation:.6g}" in rejected.reason
    assert f"available {available - total:.6g}, short {2 * total - available:.6g}" in rejected.reason
    assert first.candidate_id not in adapter.ledger.read()["batches"]

    from trex.execution.control_actions import record_rejections, rejection_rows, refreshed_context
    record_rejections(adapter, rejection_rows(adapter, snapshot, result.rejected, role="supervisor",
                      stage="transaction", decision_id="ranked", attempt=0))
    refreshed = refreshed_context(adapter, evidence)
    prompt = json.loads(supervisor.build_user_prompt(refreshed, [], [first]))
    assert any(row["reason"] == rejected.reason for row in prompt["task_context"]["previous_rejections"])
    # After the decision, the admitted launch's family has no strict success yet, so its first lease was
    # shortened (execution.first_lease) and only that shorter lease stays reserved.
    from trex.execution.first_lease import FIRST_LEASE_GPU_H
    kept = min(native, FIRST_LEASE_GPU_H) + evaluation
    assert adapter.ledger.read()["batches"][second.candidate_id]["cap_gpu_h"] == pytest.approx(min(native, FIRST_LEASE_GPU_H))
    assert prompt["candidates"][0]["max_generation_gpu_h_now"] == pytest.approx(headroom - kept)


def test_ranked_reservation_replay_preserves_order_and_does_not_duplicate_a_launch(campaign, structural_rules):
    from trex.execution.control_actions import ActionRejected, apply_actions
    from trex.tests.fixtures.campaign_control import action, launch
    adapter, evidence = campaign
    first, second = _two_launches(evidence)
    actions = [action(evidence, second), action(evidence, first, budget=100)]
    kwargs = dict(selected_launches=[launch(first), launch(second)], dispatch_slots=1, decision_id='ranked', attempt=1)
    def reserve(**changes):
        return apply_actions(adapter, evidence.task_context, actions, [second, first], **(kwargs | changes))
    result = reserve()
    assert list(result) == [second.candidate_id]
    original = adapter.ledger.read()
    replay = reserve()
    assert replay.replayed and list(replay) == [second.candidate_id]
    assert [item.view() for item in replay.rejected] == [item.view() for item in result.rejected]
    # The transaction landed before live_tick could write the rejection journal.
    from trex.execution.control_actions import load_rejections, refreshed_context
    from trex.execution.campaign_runtime import resolve_context_refs
    assert not (adapter.archive.root / "decision_rejections.json").exists()
    [receipt] = replay.rejection_receipts
    assert receipt["attempt"] == 1
    older = {"ranked": {**original["scientific_decisions"]["ranked"],
                        "rejections": [result.rejected[0].view()]}}
    [partial] = load_rejections(adapter, decisions=older)
    assert partial["reason"] == receipt["reason"] and partial["source_snapshot_id"] == receipt["source_snapshot_id"]
    assert partial["source_context_sha256"] is partial["attempt"] is partial["recorded_at"] is None
    assert not (adapter.archive.root / "decision_rejections.json").exists()
    for _ in range(2):
        ctx = refreshed_context(adapter, evidence).task_context
        [shown] = ctx["previous_rejections"]
        assert shown["code"] == "resource_ceiling" and shown["subject_ref"]["local_id"] == first.candidate_id
        assert resolve_context_refs(adapter, ctx, [shown["detail_ref"]])[0]["row"] == receipt
        assert load_rejections(adapter) == [receipt] and adapter.ledger.read() == original
        assert load_rejections(adapter, decisions=older) == [receipt]
    with pytest.raises(ActionRejected, match='different payload'):
        reserve(selected_launches=[launch(second), launch(first)])
    assert not list(reserve(decision_id='repeat-requests'))
    current = adapter.ledger.read()
    assert current['batches'] == original['batches'] and current['rounds'] == original['rounds']


def test_wave_schema_text_no_longer_promises_joint_reservation(structural_rules):
    from trex.execution.control_actions import action_schema
    text = action_schema()['rejections']
    assert 'reserved together' not in text and 'including its other launches' in text

def _compact_plan(campaign, monkeypatch, cards):
    from trex.tests.fixtures.output_contract_v2 import planner_call
    (_, evidence) = campaign
    return planner_call(profile(evidence), cards, monkeypatch)[0]

def test_cite_compact_profile_drops_only_the_invalid_string_with_a_reason(campaign, monkeypatch):
    """Under the compact profile only the invalid citation string is dropped, with a reason; a card left with no resolvable citation is rejected alone."""
    from trex.tests.fixtures.campaign_control import card
    (_, evidence) = campaign
    (annotated, keyed, lone) = (card(evidence), card(evidence), card(evidence))
    annotated['evidence_refs'] = ['evidence', 'task_context.input_rows[0] (best strict so far)']
    keyed['evidence_refs'] = ['evidence', 'evidence.routes[route::abc]']
    lone['evidence_refs'] = ['evidence.multi001']
    out = _compact_plan(campaign, monkeypatch, [annotated, keyed, lone])
    assert out.valid and len(out.cards) == 2, out.fail_reason
    assert [c.evidence_refs for c in out.cards] == [['evidence'], ['evidence']]
    codes = [[r['code'] for r in d['reasons']] for d in out.usage['evidence_reference_drops']]
    assert codes == [['annotated_citation'], ['unquoted_dict_key']]
    [rejected] = out.usage['card_rejections']
    assert rejected['index'] == 2 and 'no_resolvable_evidence_refs' in rejected['reason']
    assert '(unresolved_input_path)' in rejected['reason']

def test_cite_validator_only_invalid_string_is_dropped_and_typed_refs_stay_hash_checked(campaign, monkeypatch):
    from trex.tests.fixtures.campaign_control import card
    (_, evidence) = campaign
    (invented, typed) = (card(evidence), card(evidence))
    invented['evidence_refs'] = ['evidence', 'route::invented']
    bad_ref = dict(evidence.task_context['input_rows'][0]['ref'], row_sha256='0' * 64)
    typed['evidence_refs'] = ['evidence', bad_ref]
    out = _compact_plan(campaign, monkeypatch, [invented, typed])
    assert out.valid and len(out.cards) == 1 and (out.cards[0].evidence_refs == ['evidence'])
    assert out.usage['evidence_reference_drops'][0]['dropped'] == ['route::invented']
    [rejected] = out.usage['card_rejections']
    assert rejected['index'] == 1 and 'unresolved_typed_evidence_refs' in rejected['reason']

def test_invalid_citation_codes():
    from trex.evidence_refs import invalid_citation_code
    assert invalid_citation_code('routes[route::h]') == 'unquoted_dict_key'
    assert invalid_citation_code('items[family::rfdiffusion3]') == 'unquoted_dict_key'
    for annotated in ('evidence.run_su_count=0', 'evidence.run_su_count: 0', 'task_context.input_rows[0] (best)', 'evidence.state_label low_evidence'):
        assert invalid_citation_code(annotated) == 'annotated_citation', annotated
    for plain in ('evidence.multi001', 'routes["route::h"]', 'task_context.input_rows[3].metrics', 'route::fake'):
        assert invalid_citation_code(plain) == 'unresolved_input_path', plain

def test_cite_drop_receipt_is_shown_next_and_does_not_trigger_a_reask(campaign, monkeypatch, structural_rules):
    from trex import live_tick
    from trex.execution import campaign_runtime as runtime
    from trex.execution.control_actions import CITATION_DROP_CODE, load_rejections
    from trex.schemas import PlannerOutput, SupervisorOutput
    (adapter, evidence) = campaign
    drops = [{'card_index': 0, 'dropped': ['evidence.x (note)'], 'kept': 1, 'reasons': [{'ref': 'evidence.x (note)', 'code': 'annotated_citation'}]}]
    calls = []

    def planner(evidence, **kwargs):
        calls.append(kwargs.get('attempt', 0))
        return PlannerOutput(True, False,  None, [], 'fixture', '{}', {'resolved_model_status': 'verified', 'evidence_reference_drops': drops})
    monkeypatch.setattr(live_tick, 'call_planner', planner)
    monkeypatch.setattr(live_tick, 'call_supervisor', lambda *a, **k: SupervisorOutput(True, True,  'abstain', {}, [], '', '{}', {'resolved_model_status': 'verified'}))
    live_tick.run_live_tick(adapter.archive, adapter.target, tick_id='tick001', tick_id_int=1, elapsed_wall_h=0.01, remaining_wall_h=1, available_slots_override=1)
    assert calls == [0]
    [row] = load_rejections(adapter)
    assert row['code'] == CITATION_DROP_CODE and row['stage'] == 'schema' and (row['role'] == 'planner')
    assert "'evidence.x (note)' (annotated_citation)" in row['reason']
    from dataclasses import replace
    shown = runtime.project(adapter, replace(evidence, task_context={}), slots=1)['previous_rejections']
    assert [r['code'] for r in shown] == [CITATION_DROP_CODE]

def _two_decisions(candidates):
    obj = compact_output(candidates[0].candidate_id)
    second = copy.deepcopy(obj['candidate_decisions'][0])
    second.update(candidate_id=candidates[1].candidate_id, rank_in_mode=2, global_rank=2)
    obj['candidate_decisions'].append(second)
    return obj

def test_supcite_before_any_reask_only_the_citation_or_decision_is_removed(monkeypatch):
    """Before any re-ask, one unresolved decision citation removes only that citation or decision, not the whole output."""
    (evidence, hypotheses, candidates) = _trace_v2_supervisor_inputs(monkeypatch)
    assert len(candidates) >= 2
    obj = _two_decisions(candidates)
    obj['candidate_decisions'][0]['evidence_refs'] = ['evidence.invented_metric', 'evidence']
    obj['candidate_decisions'][1]['evidence_refs'] = ['evidence.also_invented (my note)']
    monkeypatch.setattr('trex.decision_rule_profiles.a5x_decision_rules', lambda : True)
    (out, client) = _supervise(monkeypatch, evidence, hypotheses, candidates, [obj, obj])
    assert client.chat.call_count == 1
    assert out.valid, out.fail_reason
    assert [(d.candidate_id, d.evidence_refs, d.global_rank) for d in out.candidate_decisions] == [(candidates[0].candidate_id, ['evidence'], 1)]
    assert out.usage['evidence_reference_drops'][0]['reasons'] == [{'ref': 'evidence.invented_metric', 'code': 'unresolved_input_path'}]
    [rejected] = out.usage['decision_citation_rejections']
    assert rejected['candidate_id'] == candidates[1].candidate_id and rejected['rejected']
    assert rejected['reasons'] == [{'ref': 'evidence.also_invented (my note)', 'code': 'annotated_citation'}]

def test_supcite_campaign_uses_the_same_local_rejection_without_shared_rules(monkeypatch):
    (evidence, hypotheses, candidates) = _trace_v2_supervisor_inputs(monkeypatch)
    obj = _two_decisions(candidates)
    obj['candidate_decisions'][0]['evidence_refs'] = ['evidence.invented_metric', 'evidence']
    monkeypatch.setattr('trex.decision_rule_profiles.a5x_decision_rules', lambda : False)
    (out, _) = _supervise(monkeypatch, evidence, hypotheses, candidates, [obj, obj])
    assert out.valid and out.usage['evidence_reference_drops']

def test_supcite_receipt_is_recorded_without_reinvocation(campaign, monkeypatch, structural_rules):
    from trex import live_tick
    from trex.execution.control_actions import CITATION_DROP_CODE, load_rejections
    from trex.schemas import SupervisorOutput
    (adapter, evidence) = campaign
    drops = [{'decision_index': 0, 'candidate_id': 'c1', 'dropped': ['evidence.x'], 'kept': 1, 'reasons': [{'ref': 'evidence.x', 'code': 'unresolved_input_path'}]}]
    sup = SupervisorOutput(True, True,  'abstain', {}, [], '', '{}', {'resolved_model_status': 'verified', 'evidence_reference_drops': drops}, [])
    result = live_tick._role_rejections(adapter, evidence, sup, decision_id='tick:t1', attempt=0, apply=lambda : pytest.fail('abstention applies nothing'))
    assert result == []
    [row] = load_rejections(adapter)
    assert (row['code'], row['role'], row['stage']) == (CITATION_DROP_CODE, 'supervisor', 'schema')
    assert "candidate_decisions[0]: 'evidence.x' (unresolved_input_path)" in row['reason']

@pytest.mark.parametrize('field,value,expected', [('comparison_refs', [{'ref': '["a","result","b"]'}], 'comparison_refs[0].ref must be a typed reference object'), ('primary_comparison_ref', '["a","result","b"]', 'comparison_refs[0].ref must be a typed reference object'), ('execution_parent_ref', {'archive_id': 'x'}, 'execution_parent_ref must have exactly')])
def test_typed_ref_errors_name_the_field(campaign, field, value, expected):
    """A typed-ref error names the field instead of raising 'RecordRef() argument after ** must be a mapping, not str'."""
    from trex import campaign_contract
    from trex.tests.fixtures.campaign_control import card
    (_, evidence) = campaign
    value_card = card(evidence)
    if field == 'primary_comparison_ref':
        value_card['comparison_refs'] = [{'ref': value, 'primary': True}]
    elif field == 'execution_parent_ref':
        value_card['proposals'][0]['execution_parent_ref'] = value
    else:
        value_card[field] = value
    with pytest.raises(ValueError) as error:
        campaign_contract.validate_intent(value_card)
    assert expected in str(error.value) and 'argument after' not in str(error.value)


def test_intent_build_reason_distinguishes_miscopied_hash_and_non_result_comparison(campaign):
    """The intent build reason distinguishes a row_sha256 miscopied after its first characters from the
    summary_ref (kind evidence) cited as a comparison, instead of reading 'absent' for both; the check is unchanged."""
    from dataclasses import replace
    from trex import campaign_contract
    from trex.tests.fixtures.campaign_control import built
    (_, evidence) = campaign
    (hypothesis, _) = built(evidence)
    from trex.schemas import hypothesis_comparison_refs
    ref = hypothesis_comparison_refs(hypothesis)[0]
    miscopied = {**ref, 'row_sha256': ref['row_sha256'][:8] + '0' * 56}
    summary = evidence.task_context['summary_ref']
    for (refs, expected) in (([miscopied], 'comparison_refs[0] (result ' + ref['local_id'] + '): its row_sha256 differs'), ([summary], "Comparison is not a measured result row: comparison_refs[0] has kind 'evidence'")):
        (built_now, rejected) = campaign_contract.build_with_rejections([replace(hypothesis, comparison_refs=[{'ref': r} for r in refs])], evidence)
        assert built_now == [] and expected in rejected[0].reason, rejected[0].reason

def test_custom_policy_target_frame_prompt_uses_the_configured_tranche_size(monkeypatch):
    from trex import campaign_contract
    from trex.evaluation_policy import resolve
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    context = {'evaluation_state': {'evaluation_tranche_size': 8}, 'resolved_evaluation_policy': resolve('canonical_af2_binder_aligned', {'pLDDT': 92.0}).document()}
    for role in ('planner', 'supervisor'):
        text = campaign_contract.system_prompt(role, campaign_context=context)
        assert '92' in text
        assert "min(16, that launch's unique finals)" not in text and "min(8, that launch's unique finals)" in text
        assert 'admits up to 8 unique sequences' in text and 'normally +8.' in text

def test_prompt_audit_records_only_seed_families_actually_sent(campaign):
    from trex.planner import PlannerCallConfig
    from trex.schemas import PlannerOutput
    from trex.tick.proposal import ProposalPhaseDependencies, ProposalPhaseRequest, run_proposal_phase
    (adapter, evidence) = campaign
    assert evidence.state_label == 'low_evidence'
    (audits, sent) = ([], [])

    def planner(evidence, **kwargs):
        from trex.planner import build_user_prompt
        sent.append(build_user_prompt(evidence, [], kwargs['seed_action_families']))
        return PlannerOutput(False, True,  'abstain', [], '', '{}', {'resolved_model_status': 'verified'})
    request = ProposalPhaseRequest(archive=adapter.archive, evidence=evidence, active_hypotheses=[], warmstart_missing_families=frozenset({'complexa_beam'}), warmstart_seen=False, unavailable_families=frozenset(), planner_config=PlannerCallConfig(), tick_id='t1', tick_number=1, reuse_prior_plan=False, bootstrap_seed_action_families=['complexa_beam'])
    run_proposal_phase(request, ProposalPhaseDependencies(call_planner=planner, build_llm_call_record=lambda *a, **kw: kw, build_prompt_audit_snapshot=lambda evidence, **kw: audits.append(kw) or {}))
    assert 'seed_action_families' not in sent[0]
    assert audits[0]['seed_action_families'] == []

@pytest.mark.parametrize('cap,expected', [(None, 1), (50.0, 2)])
def test_unknown_cost_counts_as_unresolved_only_under_a_monetary_cap(campaign, cap, expected):
    """Local serving never reports a cost, so an unknown cost counts as unresolved only under a monetary cap."""
    from dataclasses import replace
    from trex.execution import campaign_runtime as runtime
    from trex.execution.provider_budget import ProviderBudget
    (adapter, evidence) = campaign
    budget = ProviderBudget(adapter.archive.root)
    limits = {'max_attempts': 10, 'max_output_tokens_per_call': 100, 'max_prompt_bytes': 1000}
    budget.path.write_text(json.dumps({'schema': 'trex.provider-budget.v1', 'limits': {**limits, **({'max_cost_usd': cap} if cap else {})}, 'attempts': {'local': {'status': 'complete', 'usage': {'cost_usd': None, 'output_tokens': 3}}, 'paid': {'status': 'complete', 'usage': {'cost_usd': 0.25}}, 'flight': {'status': 'reserved', 'usage': None}}}))
    shown = runtime.project(adapter, replace(evidence, task_context={}), slots=1)['llm_budget']
    assert shown['unresolved_attempt_count'] == expected
    assert ProviderBudget._cost_state(json.loads(budget.path.read_text()))['unresolved_attempts'].__len__() == 2

def test_supervisor_sees_the_reask_attempts_own_rejections(campaign, monkeypatch):
    from trex import live_tick
    from trex.planner import _materialize_cards
    from trex.schemas import PlannerOutput, SupervisorOutput
    from trex.tests.fixtures.campaign_control import card
    (adapter, _) = campaign
    (attempts, shown) = ([], [])

    def planner(evidence, **kwargs):
        attempt = kwargs.get('attempt', 0)
        attempts.append(attempt)
        bad = card(evidence)
        bad['requested_observations'][0]['protocol_id'] = 'unregistered'
        cards = [bad] if attempt == 0 else [bad, card(evidence)]
        hypotheses = _materialize_cards({'cards': cards}, target_id=evidence.target_id, tick_id=1, attempt=attempt)
        return PlannerOutput(True, False,  None, hypotheses, 'fixture', '{}', {'resolved_model_status': 'verified'})

    def supervisor(evidence, hypotheses, candidates, **kwargs):
        shown.append([(r['code'], r['decision_id']) for r in evidence.task_context['previous_rejections']])
        return SupervisorOutput(True, True,  None, {'explore': 1.0, 'exploit': 0.0, 'rescue': 0.0}, [], 'abstain', '{}', {'resolved_model_status': 'verified'}, [])
    monkeypatch.setattr(live_tick, 'call_planner', planner)
    monkeypatch.setattr(live_tick, 'call_supervisor', supervisor)
    live_tick.run_live_tick(adapter.archive, adapter.target, tick_id='p1', tick_id_int=1, elapsed_wall_h=0.01, remaining_wall_h=1, available_slots_override=1)
    assert attempts == [0, 1]
    assert ('observation_unavailable', 'plan:p1:r1') in shown[0]
    assert ('observation_unavailable', 'plan:p1') in shown[0]
PROFILES = ('target_frame_campaign', 'structural_campaign')

def _prompt(monkeypatch, profile, role):
    from trex import campaign_contract
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', profile)
    return ' '.join(campaign_contract.system_prompt(role).split())

@pytest.mark.parametrize('citations,accepted', [([], False), (['task_context.summary_ref'], True), ('typed', True)])
def test_cold_start_card_citing_the_summary_ref_is_accepted(campaign, monkeypatch, citations, accepted):
    """A cold-start card citing the summary_ref is accepted; the summary_ref is always citable."""
    from trex import planner
    from trex.tests.fixtures.campaign_control import card
    (_, evidence) = campaign
    value = card(evidence)
    value.update(comparison_refs=[], evidence_refs=[evidence.task_context['summary_ref']] if citations == 'typed' else citations)
    raw = {'abstain': False, 'confidence': 0.5, 'cards': [value], 'rationale': 'cold start'}
    client = MagicMock()
    client.chat.return_value = response(raw)
    monkeypatch.setattr(planner, 'create_client', lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert bool(out.cards) == accepted, out.fail_reason
    if not accepted:
        # The only card is rejected, so the whole reply is rejected (and re-asked) with the card's reason.
        assert not out.valid and 'evidence_refs_empty' in out.fail_reason, out.fail_reason

@pytest.mark.parametrize('reason', ["card[0]:no_resolvable_evidence_refs:['evidence.multi001']", "card[0]:unresolved_typed_evidence_refs:['x']", 'card[0]:bad_evidence_ref_type', "card[0]:unknown_evidence_refs:['route::x']"])
def test_every_citation_error_gets_the_shared_block_outside_the_quote(reason):
    from trex.llm import planner_repair
    from trex.prompt_resources import text
    repair = planner_repair.repair_context(type('Out', (), {'raw_text': '{"cards":[]}'})(), [{'stage': 'schema', 'code': 'card_schema_invalid', 'reason': reason}], {'snapshot_id': 'old'})
    body = {'evidence': {'state_label': 'low_evidence', 'tick_id': 'multi001'}, 'task_context': {'summary_ref': {'archive_id': 'a', 'kind': 'evidence', 'local_id': 't', 'row_sha256': '0' * 64}}}
    system = planner_repair.pack_with_repair(body, 'system', repair)['system']
    quote_end = system.index(json.dumps(repair, ensure_ascii=True, sort_keys=True)) + len(json.dumps(repair, ensure_ascii=True, sort_keys=True))
    assert system.index('CITATION RULES (instruction') > quote_end
    assert text('campaign_contract.PLANNER_CITATION_RULES') in system
    assert '"copyable_evidence_ref_examples": ["evidence.state_label", "task_context.summary_ref"]' in system

@pytest.mark.parametrize('profile', PROFILES[1:])
def test_every_card_key_is_required_even_when_its_list_may_be_empty(monkeypatch, profile):
    """The prompt makes every card key required (empty lists written as []) and asks for no separate claim/rationale or predicted_metric_changes fields."""
    text = _prompt(monkeypatch, profile, 'planner')
    assert 'Every top-level key of this card form is required on every card; a list that may be empty is written [], never omitted.' in text
    assert 'primary:true' in text and 'At most one entry' in text
    assert 'Do not supply separate claim/rationale or primary_comparison_ref' in text
    assert '"predicted_metric_changes"' not in text
    assert '"evidence_refs":[...]' in text and '"evidence_refs":["evidence.state_label"]' not in text


def test_structural_prompt_has_a_campaign_goal_and_one_citation_section(monkeypatch):
    for role in ('planner', 'supervisor'):
        text = _prompt(monkeypatch, 'structural_campaign', role)
        assert 'justified by the campaign goal' in text
        assert 'For input-path citations' not in text and text.count('Serialized citation key') == 1
        assert 'rfdiffusion3' not in text
    assert 'For input-path citations' in _prompt(monkeypatch, 'target_frame_campaign', 'planner')

@pytest.mark.parametrize('profile', PROFILES)
def test_supervisor_is_told_the_packed_core_field_names(monkeypatch, profile):
    text = _prompt(monkeypatch, profile, 'supervisor')
    assert 'intent_contract.execution_parent_ref' in text
    assert 'intent_contract.primary_comparison_ref' in text
    assert 'core views retain these exact references' in text
    assert 'execution_parent_local_id' not in text
    assert 'primary_comparison_local_id' not in text

@pytest.mark.parametrize('profile', PROFILES)
def test_prompts_document_the_accepted_dict_key_spelling(monkeypatch, profile):
    text = _prompt(monkeypatch, profile, 'planner')
    assert 'routes["route::abc"]' in text and 'routes[route::abc]' in text

def test_label_selector_cost_labels_never_reach_the_campaign_supervisor(campaign):
    """In campaign runs the selector's deferred/demoted family labels are archived (selector_context)
    but are not part of the Supervisor input."""
    from trex import supervisor as sup
    from trex.tests.fixtures.campaign_control import built
    (_, evidence) = campaign
    (hypothesis, candidate) = built(evidence)
    context = {'cost_admission': {'deferred_families': ['pxdesign'], 'demoted_families': ['complexa_beam'], 'yield_deferred_families': ['pxdesign']}}
    payload = sup.build_user_prompt(evidence, [hypothesis], [candidate], selector_context=context)
    for label in ('cost_admission', 'deferred_families', 'demoted_families', 'yield_deferred_families'):
        assert label not in payload
