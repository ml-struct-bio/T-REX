"""Dependency redecision keeps the actual admission boundary; no real provider calls."""
import json
from unittest.mock import MagicMock
import pytest
from trex import planner, supervisor, campaign_contract
from trex.execution.provider_budget import ProviderBudget
from trex.llm.claude_cli_client import ClaudeCLIError
from trex.tests.fixtures.campaign_control import bridge, campaign, action
from trex.tests.fixtures.dependency_local_failure import two_parents
from trex.tests.test_dependency_redecision import final
from trex.tests.fixtures.output_contract_v2 import response
from trex.tests.fixtures.output_compaction import compact_output

@pytest.mark.parametrize('role', ['planner', 'supervisor'])
@pytest.mark.parametrize('limit', ['cost', 'attempts', 'unknown_cost'])
def test_redecision_admission_exhausted_preserves_supported_proposal(campaign, monkeypatch, role, limit):
    import copy
    module = planner if role == 'planner' else supervisor
    adapter, evidence, blocked, good = two_parents(campaign, monkeypatch, module, False)
    obj = final(blocked)
    obj['cards'].append(good)
    hypotheses = planner._materialize_cards(obj, target_id=evidence.target_id, tick_id=1)
    candidates = campaign_contract.build_candidates(hypotheses, evidence)
    if role == 'supervisor':
        obj = compact_output(candidates[0].candidate_id)
        second = copy.deepcopy(obj['candidate_decisions'][0])
        second.update(candidate_id=candidates[1].candidate_id, rank_in_mode=2, global_rank=2)
        obj['candidate_decisions'].append(second)
        obj['actions'] = [action(evidence, c, budget=.1) for c in candidates]
    b = ProviderBudget(adapter.archive.root / ('review_'+role+'_'+limit))
    limits = dict(max_attempts=1 if limit=='attempts' else 8,
                  max_output_tokens_per_call=32768, max_prompt_bytes=1000000)
    if limit in ('cost', 'unknown_cost'): limits['max_cost_usd'] = .1
    b.initialize(limits)
    client = MagicMock()
    def reply(*args, **kwargs):
        try:
            token = b.reserve(prompt='frozen review fixture', max_output_tokens=100)
        except ValueError as exc:
            raise ClaudeCLIError(str(exc)) from exc
        cost = None if limit == 'unknown_cost' else .1
        b.finish(token, usage={'cost_usd': cost})
        out = response(obj)
        out.usage.update(cost_usd=cost, attempt_count=1)
        return out
    client.chat.side_effect = reply
    monkeypatch.setattr(module, 'create_client', lambda *a, **kw: client)
    if role == 'planner':
        out = planner.call_planner(evidence, [], [], tick_id_int=1)
        count = len(out.cards)
    else:
        out = supervisor.call_supervisor(evidence, hypotheses, candidates,
            cfg=supervisor.SupervisorCallConfig())
        count = len(out.actions)
    print(json.dumps({'role':role,'limit':limit,'valid':out.valid,'retained':count,
                      'failure':out.fail_reason,'cost':b.cost_state(),'calls':client.chat.call_count},default=str))
    assert out.valid and count == 1
    assert len(out.usage['context_calls']) == 1  # denied admission is not a paid attempt
    assert out.usage['context_calls'][0]['raw_response'] == out.raw_text
    assert out.usage['dependency_deferrals']['reason'] == 'redecision_provider_budget_exhausted'
    assert out.usage['dependency_redecision_admission']['status'] == 'not_admitted'
    assert b.exhausted()
    assert out.usage['cost_usd'] == (None if limit == 'unknown_cost' else .1)


def test_only_typed_admission_denials_are_recovered():
    from trex.llm.lookup_dialogue import _admission_denial
    from trex.execution.provider_budget import ProviderAdmissionDenied
    assert _admission_denial(ValueError('Provider monetary admission blocked')) is None
    assert _admission_denial(ClaudeCLIError('Provider monetary admission blocked')) is None
    denial = ProviderAdmissionDenied('ceiling', reason='cost_ceiling')
    wrapped = ClaudeCLIError('adapter wrapper')
    wrapped.__cause__ = denial
    assert _admission_denial(wrapped) is denial
