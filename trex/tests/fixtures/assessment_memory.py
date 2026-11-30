"""Fixtures and helpers that ``test_assessment_memory.py`` shares with other test modules."""

import copy
import json
from dataclasses import replace
from unittest.mock import MagicMock
from trex import assessment_memory as memory, campaign_contract, planner
from trex.execution import campaign_runtime as runtime
from trex.schemas import HypothesisCard, LLMCallRecord
from trex.tests.fixtures.campaign_control import campaign, card, built
from trex.tests.fixtures.output_contract_v2 import response, profile


def setup_question(campaign, monkeypatch):
    monkeypatch.setenv('TREX_ASSESSMENT_PROFILE', memory.PROFILE)
    (adapter, evidence) = campaign
    (hypothesis, _) = built(evidence)
    adapter.archive.append(hypothesis)
    context = runtime.project(adapter, evidence, slots=2)
    return (adapter, profile(replace(evidence, task_context=context)), hypothesis)


def update_for(evidence, hypothesis, state='unresolved', **changes):
    q = next((q for q in evidence.task_context['active_question_memory'] if q['hypothesis_id'] == hypothesis.hypothesis_id))
    previous = ((q.get('scientific_assessment') or {}).get('latest') or {}).get('assessment_id')
    return {'question_id': hypothesis.hypothesis_id, 'assessment': state, 'reason': 'The observations have limited scope; an independent comparison is needed.', 'evidence_refs': [evidence.task_context['input_rows'][0]['ref']], **({'supersedes_assessment_id': previous} if previous else {}), **changes}


def invoke(evidence, updates, monkeypatch, *, aliases=False):
    client = MagicMock()
    raw = {'abstain': False, 'confidence': 0.4, 'cards': [card(evidence)], 'rationale': 'Test the alternative.', 'assessment_updates': updates}

    def reply(messages, **kwargs):
        obj = copy.deepcopy(raw)
        if aliases:
            body = json.loads(messages[0]['content'])
            alias = body['task_context']['input_rows'][0]['ref']
            obj['reference_view_id'] = body['reference_transport']['reference_view_id']
            obj['cards'][0]['comparison_refs'] = [{'ref': alias, 'primary': True}]
            for proposal in obj['cards'][0]['proposals']:
                if 'execution_parent_ref' in proposal:
                    proposal['execution_parent_ref'] = alias
            if isinstance(obj['assessment_updates'], list):
                for update in obj['assessment_updates']:
                    if isinstance(update, dict) and isinstance(update.get('evidence_refs'), list):
                        update['evidence_refs'] = [alias]
                        if 'contrary_evidence_refs' in update:
                            update['contrary_evidence_refs'] = [alias]
                        update['reason'] = f'{alias} remains a limited observation, not a guarantee.'
        return response(obj)
    client.chat.side_effect = reply
    monkeypatch.setattr(planner, 'create_client', lambda *a, **kw: client)
    result = planner.call_planner(evidence, [], [], tick_id_int=2)
    assert result.valid and len(result.cards) == 1, (result.fail_reason, result.usage.get('card_rejections'))
    assert len(campaign_contract.build_candidates(result.cards, evidence)) == 1
    assert client.chat.call_count == 1
    assert result.raw_text and result.usage['input_artifact']
    return (result, client)


def save_assessments(adapter, updates, call_id, created_at):
    _, rows = memory.commit_updates(updates, adapter.archive.iter_records(HypothesisCard),
        calls=adapter.archive.iter_records(LLMCallRecord), archive_id=adapter.origin,
        author_call_id=call_id, created_at=created_at)
    call = LLMCallRecord(call_id, 'tick', 'planner', 'unit-test', None, 'hash',
        1.0, 1, 1, 'ok', .6, False, False,
        provider_usage={memory.COMMITTED_UPDATES: rows, 'resolved_model_status': 'verified'})
    adapter.archive.append(call)
    return rows
