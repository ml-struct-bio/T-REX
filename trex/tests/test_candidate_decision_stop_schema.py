"""Current decisions keep outcome feedback without a separate future-stop field."""

from trex.tests.fixtures.campaign_control import bridge
from copy import deepcopy
from dataclasses import fields, replace
import json
import pytest
from trex import campaign_contract, supervisor
from trex.archive import Archive, RECORD_FILES
from trex.archive_schema import archive_layout
from trex.decision_memory import outcome_contexts
from trex.execution.control_actions import apply_actions
from trex.identity import RecordRef, digest
from trex.record_reconstruction import _reconstruct
from trex.schemas import CandidateDecision, SupervisorOutput, to_jsonable
from trex.tests.fixtures.candidate_decision_rank_schema import current
from trex.tests.fixtures.campaign_control import campaign, built, action

def test_current_has_no_stop_alias_null_or_replacement():
    row = current()
    names = [f.name for f in fields(CandidateDecision)]
    assert names == ['candidate_id', 'mode', 'evidence_refs', 'global_rank', 'reasoning_trace', 'startup_grant']
    assert not hasattr(row, 'stop_or_downgrade_if')
    assert 'stop_or_downgrade_if' not in to_jsonable(row)
    with pytest.raises(TypeError, match='stop_or_downgrade_if'):
        CandidateDecision(**to_jsonable(row), stop_or_downgrade_if=None)

@pytest.mark.parametrize('profile', ['structural_campaign', 'target_frame_campaign'])
def test_current_validation_and_materialization_need_real_explanation_but_not_stop(monkeypatch, profile):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', profile)
    payload = {'abstain': False, 'confidence': 0.8, 'candidate_decisions': [to_jsonable(current())], 'actions': [], 'rationale': ''}
    assert supervisor._validate_schema(deepcopy(payload), {'C1'}, allowed_evidence_refs={'evidence'}) == (True, '')
    before = deepcopy(payload)
    [record] = supervisor._materialize_decisions(payload)
    assert to_jsonable(record) == payload['candidate_decisions'][0] and payload == before
    extra = deepcopy(payload)
    extra['candidate_decisions'][0]['stop_or_downgrade_if'] = 'Raw old text'
    untouched = deepcopy(extra)
    [restored] = supervisor._materialize_decisions(extra)
    assert to_jsonable(restored) == to_jsonable(record) and extra == untouched
    assert 'expected_signal' not in payload['candidate_decisions'][0]
    missing = deepcopy(payload)
    missing['candidate_decisions'][0].pop('reasoning_trace')
    assert 'explicit_reasoning_trace_required' in supervisor._validate_schema(missing, {'C1'})[1]

def test_real_launch_ledger_outcome_join_and_packed_views_keep_expectation_trace_refs(campaign):
    from trex.decision_context import BATCH_CONDITIONS, core_view, prompt_view
    from trex.llm import context_packing
    from trex.tests.fixtures.simple_controller_batch_conditions import _context
    (adapter, evidence) = campaign
    (h, c) = built(evidence)
    for item in (h, c):
        adapter.archive.append(item)
    decision = current(c.candidate_id)
    out = SupervisorOutput(True, False,  None, {}, [decision], 'Existing review', '{}', {'resolved_model_status': 'verified'}, [action(evidence, c)])
    ([launch], _) = campaign_contract.select_launches(evidence, [c], out, slots=1, tick_id='stop-test', fallback_reason=None)
    increment = deepcopy(out.actions[0]['resource_increment'])
    apply_actions(adapter, evidence.task_context, out.actions, [c], decision_id='stop-test', selected_launches=[launch], candidate_decisions=[decision], ranked_candidate_ids=[c.candidate_id])
    state = adapter.ledger.read()
    stored = state['scientific_decisions']['stop-test']
    expected = {**{}, 'reasoning_trace': to_jsonable(decision.reasoning_trace), 'evidence_refs': decision.evidence_refs}
    assert stored['launch_expectations'] == {c.candidate_id: expected}
    batch = state['batches'][c.candidate_id]
    assert batch['approval_action']['resource_increment'] == increment
    assert batch['cap_gpu_h'] == increment['gpu_h']
    assert launch.system_reason is None
    episode = {'decision_id': 'stop-test', 'source_decision': stored}
    ref = RecordRef(adapter.origin, 'receipt', 'episode:stop-test', digest(episode))
    (by_batch, _) = outcome_contexts(state, [(ref, episode)])
    assert list(by_batch) == [c.candidate_id]
    assert by_batch[c.candidate_id][0]['launch_expectation'] == expected
    context = _context(campaign)
    for row in context['input_rows']:
        row['batch_id'] = c.candidate_id
        row['requested_interpretation'] = by_batch[c.candidate_id]
    view = prompt_view(context)
    core = core_view(view, supervisor=True)
    for actual in (view, core):
        assert actual[BATCH_CONDITIONS] == {c.candidate_id: by_batch[c.candidate_id]}
        body = {'task_context': deepcopy(actual)}
        context_packing._recount_transmitted(body)
        assert body['task_context'][BATCH_CONDITIONS][c.candidate_id][0]['launch_expectation'] == expected
