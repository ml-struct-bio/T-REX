"""Assessment provenance, explicit citation polarity and scoped retention."""
import copy

import pytest

from trex import assessment_memory as memory
from trex.decision_context import _protected_rows, prompt_view
from trex.identity import digest
from trex.candidate_hypotheses import hypothesis_ref
from trex.tests.fixtures.campaign_control import campaign, bridge, card  # noqa: F401
from trex.tests.fixtures.assessment_memory import setup_question, update_for, invoke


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


@pytest.mark.parametrize('damage', ['tampered_manifest'])
def test_advisory_preparation_error_keeps_action_raw_and_usage(campaign, monkeypatch, damage):
    _, evidence, hypothesis = setup_question(campaign, monkeypatch)
    real = memory.prepare
    def damaged(value, *, context, user_payload, usage):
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
