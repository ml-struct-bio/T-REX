"""Actual role dialogues: required evidence -> fresh response -> local deferral.

Synthetic providers and fixture parents; no scientific performance claims.
"""
import copy
import json
from dataclasses import replace
from unittest.mock import MagicMock
import pytest
from trex import campaign_contract, planner, supervisor
from trex import decision_dependencies as dep
from trex.context_profiles import SHARED_EVIDENCE
from trex.identity import digest
from trex.schemas import ResultRecord
from trex.execution import campaign_runtime as runtime
from trex.llm import lookup_dialogue as dialogue
from trex.tests.fixtures.campaign_control import bridge, campaign, card, action
from trex.tests.fixtures.output_contract_v2 import profile, response
from trex.tests.fixtures.output_compaction import compact_output

def gated(evidence, *, history=False):
    evidence = profile(evidence)
    context = copy.deepcopy(evidence.task_context)
    context['context_efficiency_profile'] = SHARED_EVIDENCE
    if history:
        context['input_rows'][0]['execution_history'] = {'dispatched_batches': 3, 'observation_status_counts': {'incomplete': 2, 'pending': 1}}
        context['parent_history_coverage'] = {'status': 'partial', 'missing_obligations': 1}
    context['context_sha256'] = digest({k: v for (k, v) in context.items() if k != 'context_sha256'})
    return replace(evidence, task_context=context)

def hide_rows(monkeypatch, module):
    original = module.build_user_prompt

    def prompt(*args, **kwargs):
        body = json.loads(original(*args, **kwargs))
        body['task_context']['input_rows'] = []
        body['task_context'].pop('input_row_index', None)
        return json.dumps(body)
    monkeypatch.setattr(module, 'build_user_prompt', prompt)

def final(value):
    return {'abstain': False, 'confidence': 0.8, 'cards': [value], 'rationale': ''}

def test_planner_reconsiders_partial_history_then_builds_new_choice(campaign, monkeypatch):
    (_, evidence) = campaign
    evidence = gated(evidence, history=True)
    hide_rows(monkeypatch, planner)
    initial = card(evidence)
    revised = copy.deepcopy(initial)
    revised['proposals'][0]['config_delta']['num_sequences'] = 3
    revised['description'] = 'Prior incomplete attempts do not resolve this question; use a different sample count.'
    client = MagicMock()
    client.chat.side_effect = [response(final(initial)), response(final(revised))]
    monkeypatch.setattr(planner, 'create_client', lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert out.valid and len(out.cards) == 1, out.fail_reason
    assert client.chat.call_count == 2
    assert json.loads(out.raw_text) == final(revised)
    assert campaign_contract.build_candidates(out.cards, evidence)[0].config_delta['num_sequences'] == 3
    calls = out.usage['context_calls']
    assert calls[0]['dependency_redecision_required']
    assert not calls[0]['decision_dependencies']['proposals'][0]['eligible']
    assert calls[1]['decision_dependencies']['proposals'][0]['eligible']
    second = json.loads(client.chat.call_args_list[1].args[0][0]['content'])
    assert second[dep.KEY]['history_coverage']['status'] == 'partial'
    assert second[dep.KEY]['rows'][0]['facts']['execution_history']['dispatched_batches'] == 3
    assert second['context_lookup_rounds_remaining'] == 1

def test_already_supplied_components_do_not_add_model_calls(campaign, monkeypatch):
    (_, evidence) = campaign
    evidence = gated(evidence)
    client = MagicMock()
    client.chat.return_value = response(final(card(evidence)))
    monkeypatch.setattr(planner, 'create_client', lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert out.valid and out.cards, out.fail_reason
    assert client.chat.call_count == 1
    assert out.usage['decision_dependencies']['proposals'][0]['eligible']

def test_missing_evidence_at_budget_end_defers_only_affected_card(campaign, monkeypatch):
    (adapter, evidence) = campaign
    original = next(adapter.archive.iter_records(ResultRecord))
    adapter.archive.append(replace(original, result_id='independent_parent'))
    evidence = gated(replace(evidence, task_context=runtime.project(adapter, evidence)))
    original_prompt = planner.build_user_prompt

    def prompt(*args, **kwargs):
        body = json.loads(original_prompt(*args, **kwargs))
        body['task_context']['input_rows'] = [r for r in body['task_context']['input_rows'] if r['ref']['local_id'] == 'independent_parent']
        body['task_context'].pop('input_row_index', None)
        return json.dumps(body)
    monkeypatch.setattr(planner, 'build_user_prompt', prompt)
    blocked = card(evidence)
    unrelated = copy.deepcopy(blocked)
    unrelated['comparison_refs'] = [{'ref': r['ref']} for r in evidence.task_context['input_rows'] if r['ref']['local_id'] == 'independent_parent']
    unrelated['proposals'][0]['execution_parent_ref'] = unrelated['comparison_refs'][0]['ref']
    obj = final(blocked)
    obj['cards'].append(unrelated)
    client = MagicMock()
    client.chat.return_value = response(obj)
    monkeypatch.setattr(planner, 'create_client', lambda *a, **kw: client)
    monkeypatch.setitem(dialogue.LIMITS, 'max_lookup_rounds', 0)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert out.valid and len(out.cards) == 1, out.fail_reason
    from trex.schemas import hypothesis_comparison_refs
    assert hypothesis_comparison_refs(out.cards[0]) == [entry['ref'] for entry in unrelated['comparison_refs']]
    assert campaign_contract.build_candidates(out.cards, evidence)[0].parent_result_id == 'independent_parent'
    assert client.chat.call_count == 1
    assert out.usage['dependency_deferrals']['reason'] == 'lookup_budget_exhausted'
    assert len(json.loads(out.raw_text)['cards']) == 2

def test_supervisor_has_own_evidence_and_fresh_allocation_response(campaign, monkeypatch):
    (adapter, evidence) = campaign
    evidence = gated(evidence, history=True)
    hypothesis = planner._materialize_cards(final(card(evidence)), target_id=evidence.target_id, tick_id=1)[0]
    candidates = campaign_contract.build_candidates([hypothesis], evidence)
    candidate = candidates[0]
    hide_rows(monkeypatch, supervisor)
    initial = compact_output(candidate.candidate_id)
    initial['actions'] = [action(evidence, candidate, budget=0.1)]
    revised = copy.deepcopy(initial)
    revised['actions'][0]['resource_increment']['gpu_h'] = 0.2
    client = MagicMock()
    client.chat.side_effect = [response(initial), response(revised)]
    monkeypatch.setattr(supervisor, 'create_client', lambda *a, **kw: client)
    out = supervisor.call_supervisor(evidence, [hypothesis], candidates, cfg=supervisor.SupervisorCallConfig())
    assert out.valid, out.fail_reason
    assert client.chat.call_count == 2
    assert out.actions[0]['resource_increment']['gpu_h'] == 0.2
    assert out.usage['decision_dependencies']['role'] == 'supervisor'
    assert all((p['eligible'] for p in out.usage['decision_dependencies']['proposals']))
    (launches, _) = campaign_contract.select_launches(evidence, candidates, out, tick_id='redecision', slots=1, fallback_reason=None)
    from trex.execution.control_actions import apply_actions
    apply_actions(adapter, evidence.task_context, out.actions, candidates, decision_id='redecision', selected_launches=launches)
    batch = adapter.ledger.read()['batches'][candidate.candidate_id]
    assert batch['cap_gpu_h'] == 0.2
    assert batch['dispatch_state'] == 'reserved'

def test_defer_preserves_remaining_rank_order_without_new_choice():
    obj = compact_output('blocked')
    other = copy.deepcopy(obj['candidate_decisions'][0])
    other.update(candidate_id='remaining', global_rank=2)
    obj['candidate_decisions'].append(other)
    result = dep.defer(obj, {'proposals': [{'proposal': 'candidate_decisions:0', 'eligible': False}]})
    assert result['candidate_decisions'][0]['candidate_id'] == 'remaining'
    assert result['candidate_decisions'][0]['global_rank'] == 1
    assert 'rank_in_mode' not in result['candidate_decisions'][0]
    assert obj['candidate_decisions'][1]['global_rank'] == 2

def test_unknown_measurement_is_not_required_to_be_positive(campaign):
    (_, evidence) = campaign
    evidence = gated(evidence)
    ctx = copy.deepcopy(evidence.task_context)
    ctx['input_rows'][0]['metrics'] = {}
    ctx['context_sha256'] = digest({k: v for (k, v) in ctx.items() if k != 'context_sha256'})
    body = {'task_context': {'input_rows': ctx['input_rows']}}
    result = dep.assess(final(card(evidence)), role='planner', context=ctx, payload=json.dumps(body))
    assert result['proposals'][0]['eligible']

def test_ranked_but_not_continued_candidate_does_not_trigger_dependency_lookup(campaign):
    (_, evidence) = campaign
    evidence = gated(evidence)
    h = planner._materialize_cards(final(card(evidence)), target_id=evidence.target_id, tick_id=1)[0]
    candidates = campaign_contract.build_candidates([h], evidence)
    result = dep.assess(compact_output(candidates[0].candidate_id), role='supervisor', context=evidence.task_context, payload='{}', candidates=candidates)
    assert result['proposals'] == []

def test_elapsed_redecision_budget_does_not_promote_old_proposal(campaign, monkeypatch):
    from types import SimpleNamespace
    import time
    (_, evidence) = campaign
    evidence = gated(evidence)
    hide_rows(monkeypatch, planner)
    clock = iter([0.0, 0.1, 0.1, 11.0])
    monkeypatch.setattr(dialogue, 'time', SimpleNamespace(monotonic=lambda : next(clock), time=time.time))
    client = MagicMock()
    client.chat.return_value = response(final(card(evidence)))
    monkeypatch.setattr(planner, 'create_client', lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1, cfg=planner.PlannerCallConfig(timeout_s=10))
    assert out.cards == []
    assert client.chat.call_count == 1
    assert out.usage['dependency_deferrals']['reason'] == 'role_time_budget_exhausted'

def test_field_pages_can_supply_components_without_a_full_row(campaign):
    from trex.evidence_pages import project_page
    (adapter, evidence) = campaign
    evidence = gated(evidence)
    ctx = evidence.task_context
    source = ctx['input_rows'][0]
    ref = source['ref']
    row = runtime.load_snapshot(adapter, ctx['snapshot_id']).resolve(runtime.RecordRef(**ref))
    pages = [project_page(ctx['snapshot_id'], {'ref': ref, 'field': field, 'offset': 0, 'limit': 16}, row) for field in ('metrics', 'bins')]
    body = {'task_context': {'snapshot_id': ctx['snapshot_id'], 'input_rows': [{'ref': ref, 'bins': source['bins']}]}, 'context_pages': pages}
    result = dep.assess(final(card(evidence)), role='planner', context=ctx, payload=json.dumps(body))
    assert result['proposals'][0]['eligible']
