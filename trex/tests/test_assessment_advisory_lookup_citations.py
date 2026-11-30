import copy
import json
from dataclasses import replace
from functools import partial
from unittest.mock import MagicMock
import pytest
from trex import planner, campaign_contract, assessment_memory as memory
from trex.execution import campaign_runtime as runtime
from trex.identity import digest
from trex.tests.fixtures.campaign_control import campaign, bridge, card
from trex.tests.fixtures.assessment_memory import setup_question, update_for
from trex.tests.fixtures.output_contract_v2 import response

@pytest.mark.parametrize('aliases', [False, True])
@pytest.mark.parametrize('updates', ['absent', 'empty', 'revision'])
@pytest.mark.parametrize('goal', ['target_frame_campaign', 'structural_campaign'])
def test_real_lookup_then_advisory_keeps_action(campaign, monkeypatch, aliases, updates, goal):
    (adapter, evidence, hypothesis) = setup_question(campaign, monkeypatch)
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', goal)
    routed = copy.deepcopy(evidence.task_context)
    routed['profile'] = goal
    routed['context_sha256'] = digest({k: v for (k, v) in routed.items() if k != 'context_sha256'})
    evidence = replace(evidence, task_context=routed)
    if aliases:
        ctx = copy.deepcopy(evidence.task_context)
        ctx['reference_profile'] = 'aliases'
        ctx['context_sha256'] = digest({k: v for (k, v) in ctx.items() if k != 'context_sha256'})
        evidence = replace(evidence, task_context=ctx)
    client = MagicMock()
    calls = []

    def reply(messages, **kwargs):
        body = json.loads(messages[0]['content'])
        calls.append(body)
        if len(calls) == 1:
            ref = next((q for q in body['task_context']['active_question_memory'] if q['hypothesis_id'] == hypothesis.hypothesis_id))['detail_ref']
            obj = {'needs_context_refs': [ref], 'snapshot_id': evidence.task_context['snapshot_id'], 'rationale': 'Read the original question before interpreting its evidence.'}
        else:
            obj = {'abstain': False, 'confidence': 0.4, 'cards': [card(evidence)], 'rationale': 'Observe uncertainty.'}
            if updates != 'absent':
                obj['assessment_updates'] = [] if updates == 'empty' else [update_for(evidence, hypothesis)]
            if aliases:
                alias = body['task_context']['input_rows'][0]['ref']
                obj['cards'][0]['comparison_refs'] = [{'ref':alias,'primary':True}]
                for proposal in obj['cards'][0]['proposals']:
                    if 'execution_parent_ref' in proposal:
                        proposal['execution_parent_ref'] = alias
                if updates == 'revision':
                    obj['assessment_updates'][0]['evidence_refs'] = [alias]
        if aliases:
            obj['reference_view_id'] = body['reference_transport']['reference_view_id']
        return response(obj)
    client.chat.side_effect = reply
    monkeypatch.setattr(planner, 'create_client', lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=2, context_resolver=partial(runtime.resolve_context_refs, adapter, evidence.task_context))
    assert len(calls) == 2
    assert out.valid and len(out.cards) == 1, out.fail_reason
    assert len(campaign_contract.build_candidates(out.cards, evidence)) == 1
    if updates == 'revision':
        assert len(out.assessment_updates) == 1, out.usage.get('assessment_rejections')

def test_mixed_does_not_make_all_citations_contrary(campaign, monkeypatch):
    (adapter, evidence, hypothesis) = setup_question(campaign, monkeypatch)
    ref = evidence.task_context['input_rows'][0]['ref']
    supporting = {**ref, 'local_id': 'supporting'}
    contrary = {**ref, 'local_id': 'contrary'}
    history = [{'assessment_id': 'a', 'assessment': 'mixed', 'reason': 'supporting supports the claim; contrary conflicts with it.', 'evidence_refs': [supporting, contrary], 'evidence_signature': memory.evidence_signature(hypothesis, {})}]
    from trex.schemas import to_jsonable
    history[0]['scope_ref'] = {'archive_id':adapter.origin, 'kind':'hypothesis', 'local_id':hypothesis.hypothesis_id, 'row_sha256':digest(to_jsonable(hypothesis))}
    view = memory.view(hypothesis, {'archive_id':adapter.origin}, history=history)
    assert supporting not in view['scientific_assessment']['prior_contrary_refs']


