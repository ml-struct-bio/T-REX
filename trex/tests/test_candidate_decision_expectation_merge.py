"""One review explanation carries rationale and anticipated information."""

from trex.tests.fixtures.campaign_control import bridge
from copy import deepcopy
from dataclasses import fields, replace
import json
from unittest.mock import MagicMock
import pytest
from trex import campaign_contract, supervisor
from trex.archive import Archive
from trex.decision_memory import outcome_contexts
from trex.execution.control_actions import apply_actions
from trex.identity import RecordRef, digest
from trex.record_reconstruction import _reconstruct
from trex.reporting.decisions import decision_view
from trex.schemas import CandidateDecision, SupervisorDecision, to_jsonable
from trex.tests.fixtures.candidate_decision_rank_schema import current
from trex.tests.fixtures.campaign_control import campaign, built, action
from trex.tests.fixtures.output_contract_v2 import response

def test_current_fields_keep_original_explanation_without_signal_alias_or_null():
    text = 'Evidence motivates this probe; measure whether retention changes. '
    record = current(reasoning_trace=text)
    assert [f.name for f in fields(record)] == ['candidate_id', 'mode', 'evidence_refs', 'global_rank', 'reasoning_trace', 'startup_grant']
    assert to_jsonable(record)['reasoning_trace'] == text and (not hasattr(record, 'expected_signal'))
    with pytest.raises(TypeError, match='expected_signal'):
        CandidateDecision(**to_jsonable(record), expected_signal=None)

@pytest.mark.parametrize('profile', ['structural_campaign', 'target_frame_campaign'])
def test_new_contract_requires_explanation_but_no_forecast_key_or_forecast_template(monkeypatch, profile):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', profile)
    for text in ['Compare the observed weakness with this candidate.', 'No measurements yet; use this probe to establish a baseline.']:
        raw = {'abstain': False, 'actions': [], 'rationale': '', 'candidate_decisions': [to_jsonable(current(reasoning_trace=text))]}
        before = deepcopy(raw)
        assert supervisor._validate_schema(raw, {'C1'}, allowed_evidence_refs={'evidence'}) == (True, '')
        [record] = supervisor._materialize_decisions(raw)
        assert record.reasoning_trace == text and 'expected_signal' not in to_jsonable(record) and (raw == before)
    for compact in [False, True]:
        prompt = supervisor.supervisor_system_prompt(compact_output=compact, output_profile='explicit_explanation')
        assert 'Do not emit a separate expected_signal field.' in prompt
        assert 'CandidateDecision.expected_signal states' not in prompt
        assert 'Keep candidate choices, expected_signal' not in prompt

def test_actual_call_retains_original_merged_text_in_archive_launch_ledger_and_feedback(campaign, monkeypatch):
    from trex.decision_context import BATCH_CONDITIONS, core_view, prompt_view
    from trex.llm import context_packing
    from trex.tests.fixtures.simple_controller_batch_conditions import _context
    (adapter, evidence) = campaign
    (h, c) = built(evidence)
    for item in (h, c):
        adapter.archive.append(item)
    text = '  Past results motivate this probe; check whether a different setting retains quality and adds diversity.\n' + 'Ωμ kept. ' * 100
    review = to_jsonable(current(c.candidate_id, reasoning_trace=text))
    obj = {'abstain': False, 'candidate_decisions': [review], 'actions': [action(evidence, c)], 'rationale': ''}
    before = deepcopy(obj)
    client = MagicMock()
    client.chat.return_value = response(obj)
    monkeypatch.setattr(supervisor, 'create_client', lambda *a, **k: client)
    out = supervisor.call_supervisor(evidence, [h], [c])
    assert out.valid, out.fail_reason
    assert client.chat.call_count == 1 and json.loads(out.raw_text) == before and (obj == before)
    assert to_jsonable(out.candidate_decisions[0]) == review
    owner = SupervisorDecision('merge', {}, out.candidate_decisions, [], False, '')
    adapter.archive.append(owner)
    [resumed] = list(Archive(adapter.archive.root).iter_records(SupervisorDecision))
    assert to_jsonable(resumed) == to_jsonable(owner)
    ([launch], _) = campaign_contract.select_launches(evidence, [c], out, slots=1, tick_id='merge', fallback_reason=None)
    assert launch.system_reason is None
    apply_actions(adapter, evidence.task_context, out.actions, [c], decision_id='merge', selected_launches=[launch], candidate_decisions=out.candidate_decisions, ranked_candidate_ids=[c.candidate_id])
    state = adapter.ledger.read()
    stored = state['scientific_decisions']['merge']
    expected = {'reasoning_trace': text, 'evidence_refs': review['evidence_refs']}
    assert stored['launch_expectations'] == {c.candidate_id: expected}
    episode = {'decision_id': 'merge', 'source_decision': stored}
    ref = RecordRef(adapter.origin, 'receipt', 'merge', digest(episode))
    (by_batch, _) = outcome_contexts(state, [(ref, episode)])
    ctx = _context(campaign)
    for row in ctx['input_rows']:
        row['batch_id'] = c.candidate_id
        row['requested_interpretation'] = by_batch[c.candidate_id]
    view = prompt_view(ctx)
    for actual in [view, core_view(view, supervisor=True)]:
        body = {'task_context': deepcopy(actual)}
        context_packing._recount_transmitted(body)
        assert body['task_context'][BATCH_CONDITIONS][c.candidate_id][0]['launch_expectation'] == expected
