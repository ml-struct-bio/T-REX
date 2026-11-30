"""Unverified role prose may persist as prose, never as measured support.

This verifies software boundaries, not the scientific truth of model inference.
The fixture represents an observed comparison overstatement.
"""

from trex.tests.fixtures.campaign_control import bridge
from dataclasses import replace
import pytest
from trex.archive import Archive
from trex.decision_context import prompt_view
from trex.execution import campaign_runtime as runtime
from trex.schemas import HypothesisCard, ResultRecord
from trex.supervisor import _hypothesis_for_prompt
from trex.tests.fixtures.campaign_control import campaign, built
OVERCLAIM = 'This conditioning comparison is unrecoverable later.'

@pytest.mark.parametrize('intent', ['evidence_acquisition', 'mechanism_test'])
@pytest.mark.parametrize('complete', [False, True])
def test_confident_prose_and_request_completion_do_not_create_support(campaign, monkeypatch, intent, complete):
    (_, evidence) = campaign
    (hypothesis, _) = built(evidence)
    hypothesis = replace(hypothesis, intent=intent, description=OVERCLAIM)
    receipts = [{'request_id': 'q1', 'status': 'complete'}] if complete else []
    monkeypatch.setattr(runtime, 'question_receipts', lambda *_, **kwargs: receipts)
    for tick in (2, 3, 4):
        assert not any((hasattr(hypothesis, key) for key in ('support_points', 'contradiction_points', 'status', 'question_status')))
        derived = runtime.derived_request_completion(None, hypothesis)
        assert derived['observation_request_status'] == ('observed' if complete else 'unobserved')
        assert hypothesis.description == OVERCLAIM

def test_strengthened_narrative_survives_restart_only_as_narrative(campaign):
    (adapter, evidence) = campaign
    (hypothesis, _) = built(evidence)
    adapter.archive.append(hypothesis)
    before = prompt_view(runtime.project(adapter, evidence))
    measured = list(adapter.archive.iter_records(ResultRecord))
    stronger = replace(hypothesis, description=OVERCLAIM)
    adapter.archive.append(stronger)
    adapter.archive = Archive(adapter.archive.root)
    restored = list(adapter.archive.iter_records(HypothesisCard))[-1]
    after = prompt_view(runtime.project(adapter, evidence))
    assert list(adapter.archive.iter_records(ResultRecord)) == measured
    assert after['input_rows'] == before['input_rows']
    assert after['active_question_memory'][0]['observation_request_status'] == 'unobserved'
    role = _hypothesis_for_prompt(restored)
    assert role['description'] == OVERCLAIM
    assert not {'claim', 'rationale'} & role.keys()
    assert 'reasoning_trace' not in role
    assert not {'support_points', 'contradiction_points', 'status', 'question_status'} & role.keys()
