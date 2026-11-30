"""One exact public explanation, with lossless historical trace objects."""

from trex.tests.fixtures.campaign_control import bridge
from copy import deepcopy
from dataclasses import fields, replace
import json
from unittest.mock import MagicMock
import pytest
from trex import campaign_contract, supervisor
from trex.archive import Archive
from trex.archive_schema import archive_layout
from trex.decision_memory import outcome_contexts
from trex.execution.control_actions import apply_actions
from trex.identity import RecordRef, digest
from trex.record_reconstruction import _reconstruct
from trex.schemas import CandidateDecision, to_jsonable
from trex.tests.fixtures.decision_views import decision_reason
from trex.tests.fixtures.candidate_decision_rank_schema import current
from trex.tests.fixtures.campaign_control import campaign, built, action
from trex.tests.fixtures.output_contract_v2 import response

def test_current_fields_use_one_original_string_with_no_new_alias():
    text = '  Existing evidence supports this priority; uncertainty remains.\n' + 'Ωμ explanation. ' * 100
    record = current(reasoning_trace=text)
    assert [f.name for f in fields(CandidateDecision)] == ['candidate_id', 'mode', 'evidence_refs', 'global_rank', 'reasoning_trace', 'startup_grant']
    assert record.reasoning_trace == text and to_jsonable(record)['reasoning_trace'] == text
    assert decision_reason(record) == text and decision_reason(to_jsonable(record)) == text
    assert not hasattr(record, 'explanation') and (not hasattr(record, 'why'))
    assert isinstance(record.reasoning_trace, str)

@pytest.mark.parametrize('profile', ['structural_campaign', 'target_frame_campaign'])
@pytest.mark.parametrize('trace', [None, False, True, 0, [], {}, '', ' \n ', {'observed_signal': 'Old facts', 'inference': 'Old inference', 'action_implication': 'Old action'}])
def test_live_contract_requires_one_nonblank_string_not_a_synthesized_trace(monkeypatch, profile, trace):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', profile)
    row = to_jsonable(current())
    row['reasoning_trace'] = trace
    obj = {'abstain': False, 'candidate_decisions': [row], 'actions': [], 'rationale': ''}
    before = deepcopy(obj)
    assert supervisor._validate_schema(obj, {'C1'}) == (False, 'dec[0]:explicit_reasoning_trace_required')
    assert obj == before

def test_absent_bad_trace_does_not_remove_valid_original_rank_or_invent_explanation(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    bad = to_jsonable(current('bad'))
    bad.pop('reasoning_trace')
    good = to_jsonable(current('good', global_rank=2))
    obj = {'abstain': False, 'candidate_decisions': [bad, good], 'actions': [], 'rationale': ''}
    before = deepcopy(obj)
    (kept, audit, status) = supervisor._independent_decisions(obj, {'bad', 'good'}, payload=json.dumps({'evidence': {}}), allowed_refs={'evidence'}, candidate_by_id={}, hypothesis_by_id={})
    assert status == (True, '') and kept['candidate_decisions'] == [good] and (obj == before)
    assert audit['decision_unit_rejections'] == [{'decision_index': 0, 'candidate_id': 'bad', 'reason': 'dec[0]:explicit_reasoning_trace_required'}]

def test_exact_text_reaches_model_result_launch_ledger_and_packed_feedback(campaign, monkeypatch):
    from trex.decision_context import BATCH_CONDITIONS, core_view, prompt_view
    from trex.llm import context_packing
    from trex.tests.fixtures.simple_controller_batch_conditions import _context
    (adapter, evidence) = campaign
    (h, c) = built(evidence)
    for item in (h, c):
        adapter.archive.append(item)
    text = '  New evidence supports this candidate; keep uncertainty explicit.\n' + 'Ωμ retained. ' * 90
    decision = to_jsonable(current(c.candidate_id, reasoning_trace=text))
    obj = {'abstain': False, 'confidence': 0.8, 'candidate_decisions': [decision], 'actions': [action(evidence, c)], 'rationale': ''}
    before = deepcopy(obj)
    client = MagicMock()
    client.chat.return_value = response(obj)
    monkeypatch.setattr(supervisor, 'create_client', lambda *a, **k: client)
    out = supervisor.call_supervisor(evidence, [h], [c])
    assert out.valid, out.fail_reason
    assert out.candidate_decisions[0].reasoning_trace == text and json.loads(out.raw_text) == before
    assert client.chat.call_count == 1 and obj == before
    ([launch], _) = campaign_contract.select_launches(evidence, [c], out, slots=1, tick_id='one-trace', fallback_reason=None)
    assert launch.system_reason is None
    apply_actions(adapter, evidence.task_context, out.actions, [c], selected_launches=[launch], decision_id='one-trace', candidate_decisions=out.candidate_decisions, ranked_candidate_ids=[c.candidate_id])
    state = adapter.ledger.read()
    stored = state['scientific_decisions']['one-trace']
    expectation = stored['launch_expectations'][c.candidate_id]
    assert expectation == {'reasoning_trace': text, 'evidence_refs': decision['evidence_refs']}
    episode = {'decision_id': 'one-trace', 'source_decision': stored}
    ref = RecordRef(adapter.origin, 'receipt', 'episode:one-trace', digest(episode))
    (by_batch, _) = outcome_contexts(state, [(ref, episode)])
    assert by_batch[c.candidate_id][0]['launch_expectation'] == expectation
    context = _context(campaign)
    for row in context['input_rows']:
        row['batch_id'] = c.candidate_id
        row['requested_interpretation'] = by_batch[c.candidate_id]
    view = prompt_view(context)
    for actual in (view, core_view(view, supervisor=True)):
        body = {'task_context': deepcopy(actual)}
        context_packing._recount_transmitted(body)
        assert body['task_context'][BATCH_CONDITIONS][c.candidate_id][0]['launch_expectation'] == expectation
