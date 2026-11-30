"""Assessment lookup provenance, explicit citation polarity and scoped retention."""
import copy
import json
from dataclasses import replace
from functools import partial
from unittest.mock import MagicMock

import pytest

from trex import assessment_memory as memory, planner
from trex.decision_context import _protected_rows, prompt_view
from trex.execution import campaign_runtime as runtime
from trex.identity import digest
from trex.candidate_hypotheses import hypothesis_ref
from trex.decision_context import CAPS
from trex.tests.fixtures.campaign_control import campaign, bridge, card  # noqa: F401
from trex.tests.fixtures.assessment_memory import setup_question, update_for, invoke, save_assessments
from trex.tests.fixtures.output_contract_v2 import response


@pytest.mark.parametrize('aliases', [False, True])
def test_retired_question_index_then_exact_lookup_then_revision(campaign, monkeypatch, aliases):
    adapter, evidence, hypothesis = setup_question(campaign, monkeypatch)
    from trex.tests.fixtures.structural_goal import structural_goal
    structural_goal(monkeypatch, adapter.target.target_id)
    old = replace(hypothesis, hypothesis_id='old-question')
    adapter.archive.append(old)
    update = {'question_id': old.hypothesis_id, 'assessment': 'mixed',
        'reason': 'Old interpretation, unresolved polarity.', 'evidence_refs': [],
        'evidence_signature': 'old', 'scope_ref': hypothesis_ref(old, archive_id=adapter.origin).to_dict()}
    [prior_assessment] = save_assessments(adapter, [update], 'old-assessment-call', old.tick_created)
    # The recent-question window, not a card lifecycle flag,
    # places this immutable current question in the archive lookup index.
    for index in range(CAPS['questions']):
        adapter.archive.append(replace(hypothesis, hypothesis_id=f'recent-question-{index}'))
    context = runtime.project(adapter, evidence)
    context.update(profile='structural_campaign', context_efficiency_profile='shared_evidence')
    if aliases:
        context['reference_profile'] = 'aliases'
    context['context_sha256'] = digest({k: v for k, v in context.items() if k != 'context_sha256'})
    evidence = replace(evidence, task_context=context)
    client, calls = MagicMock(), []
    def reply(messages, **kwargs):
        body = json.loads(messages[0]['content'])
        calls.append(body)
        assert old.hypothesis_id not in [q['hypothesis_id'] for q in body['task_context']['active_question_memory']]
        if len(calls) == 1:
            ref = body['task_context']['presentation']['context_indexes']['active_questions']
            obj = {'needs_context_pages': [{'ref': ref, 'field': 'items', 'offset': 0, 'limit': 16}],
                   'snapshot_id': context['snapshot_id'], 'rationale': 'Find an archived question.'}
        elif len(calls) == 2:
            ref = next(q['detail_ref'] for q in body['context_pages'][0]['data'] if q['hypothesis_id'] == old.hypothesis_id)
            obj = {'needs_context_refs': [ref], 'snapshot_id': context['snapshot_id'],
                   'rationale': 'Read the original question and prior interpretation.'}
        else:
            assert body['context_expansions'][0]['row']['hypothesis_id'] == old.hypothesis_id
            update = update_for(evidence, old, 'supported')
            update['contrary_evidence_refs'] = update['evidence_refs'][:]
            obj = {'abstain': False, 'confidence': .4, 'cards': [card(evidence)],
                   'rationale': 'Observe uncertainty.', 'assessment_updates': [update]}
            if aliases:
                alias = body['task_context']['input_rows'][0]['ref']
                obj['cards'][0]['comparison_refs'] = [{'ref': alias, 'primary': True}]
                for proposal in obj['cards'][0]['proposals']:
                    if 'execution_parent_ref' in proposal:
                        proposal['execution_parent_ref'] = alias
                update['evidence_refs'] = update['contrary_evidence_refs'] = [alias]
        if aliases:
            obj['reference_view_id'] = body['reference_transport']['reference_view_id']
        return response(obj)
    client.chat.side_effect = reply
    monkeypatch.setattr(planner, 'create_client', lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=2,
        context_resolver=partial(runtime.resolve_context_refs, adapter, context))
    assert out.valid and len(out.cards) == 1, out.fail_reason
    assert len(calls) == 3 and len(out.assessment_updates) == 1, out.usage
    assert out.raw_text and len(out.usage['context_calls']) == 3
    accepted = out.assessment_updates[0]
    assert accepted['supersedes_assessment_id'] == prior_assessment['assessment_id']
    assert accepted['contrary_evidence_refs'] == accepted['evidence_refs']
    if aliases:
        assert accepted['reference_origin']['bindings']


@pytest.mark.parametrize('state', ['supported', 'mixed', 'contradicted', 'unresolved'])
def test_citation_polarity_is_explicit_and_provenance_survives(campaign, monkeypatch, state):
    adapter, evidence, hypothesis = setup_question(campaign, monkeypatch)
    ref = evidence.task_context['input_rows'][0]['ref']
    scope = hypothesis_ref(hypothesis, archive_id=adapter.origin).to_dict()
    other = {**ref, 'local_id': 'other-citation'}
    history = [{'assessment_id': 'a1', 'assessment': state, 'evidence_refs': [ref, other],
                'evidence_signature': 'old', 'scope_ref': scope}]
    implicit = memory.view(hypothesis, {'archive_id': adapter.origin}, history=history)['scientific_assessment']
    assert implicit['prior_contrary_refs'] == []
    assert {digest(c['ref']) for c in implicit['prior_citations']} == {digest(ref), digest(other)}
    assert all(c['assessment_ids'] == ['a1'] for c in implicit['prior_citations'])
    history[0]['contrary_evidence_refs'] = [other]
    explicit = memory.view(hypothesis, {'archive_id': adapter.origin}, history=history)['scientific_assessment']
    assert explicit['prior_contrary_refs'] == [other]
    # Supported interpretations may still explicitly record considered contrary observations.
    history.append({'assessment_id': 'a2', 'assessment': 'supported', 'evidence_refs': [ref],
                    'evidence_signature': 'new', 'scope_ref': scope})
    current = memory.view(hypothesis, {'archive_id': adapter.origin}, history=history)['scientific_assessment']
    assert current['prior_contrary_refs'] == [other]


@pytest.mark.parametrize('invalid', [7, [{'not': 'a cited ref'}]])
def test_invalid_polarity_is_advisory_local(campaign, monkeypatch, invalid):
    _, evidence, hypothesis = setup_question(campaign, monkeypatch)
    out, _ = invoke(evidence, [update_for(evidence, hypothesis, contrary_evidence_refs=invalid)], monkeypatch)
    assert out.assessment_updates == [] and out.usage['assessment_rejections']


@pytest.mark.parametrize('damage', ['malformed_expansion', 'tampered_manifest'])
def test_advisory_preparation_error_keeps_action_raw_and_usage(campaign, monkeypatch, damage):
    _, evidence, hypothesis = setup_question(campaign, monkeypatch)
    real = memory.prepare
    def damaged(value, *, context, user_payload, usage):
        if damage == 'malformed_expansion':
            body = json.loads(user_payload)
            body['context_expansions'] = [{'ref': 123, 'row': {}}]
            user_payload = json.dumps(body)
        else:
            usage = {**usage, 'reference_transport': {'manifest': {}, 'reference_view_id': 'forged'}}
        return real(value, context=context, user_payload=user_payload, usage=usage)
    monkeypatch.setattr(memory, 'prepare', damaged)
    out, _ = invoke(evidence, [update_for(evidence, hypothesis)], monkeypatch)
    assert not out.assessment_updates and out.usage['assessment_rejections']
    assert out.raw_text and out.usage['input_artifact']


def test_active_and_pending_dependencies_and_explicit_contrary_stay_protected():
    active, pending, archived, contrary = ({'id': value} for value in ('active', 'pending', 'archived', 'contrary'))
    questions = [
        {'retention_reason': 'active_question', 'dependencies': [active],
         'scientific_assessment': {'prior_contrary_refs': [contrary]}},
        {'retention_reason': 'pending_execution', 'recorded_lifecycle_status': 'retired', 'dependencies': [pending]},
        {'retention_reason': 'archived_assessment', 'dependencies': [archived]}]
    assert set(_protected_rows(questions, [])) == {digest(ref) for ref in (active, pending, contrary)}
    # An archived-only comparator is still protected if current unresolved work needs it.
    assert digest(archived) in _protected_rows(questions, [{'status': 'unresolved', 'dependencies': [archived]}])
