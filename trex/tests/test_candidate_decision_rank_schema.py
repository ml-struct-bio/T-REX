"""One current rank, with exact historical two-rank replay and selection authority."""

from trex.tests.fixtures.campaign_control import bridge
from dataclasses import fields, replace
import json
import pytest
from trex import campaign_contract, supervisor
from trex.archive import Archive
from trex.archive_schema import archive_layout
from trex.decision_dependencies import defer
from trex.identity import digest
from trex.record_reconstruction import _reconstruct
from trex.schemas import CandidateDecision, SupervisorOutput, to_jsonable
from trex.tests.fixtures.campaign_control import campaign, built, action

from trex.tests.fixtures.candidate_decision_rank_schema import current  # noqa: F401


def test_current_has_no_rank_field_or_property_and_only_one_stored_order():
    new = current()
    assert [f.name for f in fields(CandidateDecision)] == ['candidate_id', 'mode', 'evidence_refs', 'global_rank', 'reasoning_trace', 'startup_grant']
    assert not hasattr(new, 'rank_in_mode') and 'rank_in_mode' not in to_jsonable(new)
    assert new.global_rank == 1 and new.mode == 'explore'
    with pytest.raises(TypeError, match='rank_in_mode'):
        CandidateDecision(**to_jsonable(new), rank_in_mode=None)

def test_actual_current_selection_and_ledger_admission_use_overall_priority(campaign):
    from trex.execution.control_actions import apply_actions
    (adapter, evidence) = campaign
    (h1, c1) = built(evidence)
    h2 = replace(h1, hypothesis_id='other-choice')
    c2 = campaign_contract.build_candidates([h2], evidence)[0]
    for record in (h1, h2, c1, c2):
        adapter.archive.append(record)
    obj = {'candidate_decisions': [to_jsonable(current(c1.candidate_id, mode='exploit', global_rank=2)), to_jsonable(current(c2.candidate_id, mode='explore', global_rank=1))]}
    decisions = supervisor._materialize_decisions(obj)
    out = SupervisorOutput(True, False,  None, {}, decisions, 'Measured choice', '{}', {'resolved_model_status': 'verified'}, [action(evidence, c1), action(evidence, c2)])
    (launches, _) = campaign_contract.select_launches(evidence, [c1, c2], out, slots=1, tick_id='rank-test', fallback_reason=None)
    assert [x.candidate_id for x in launches] == [c2.candidate_id]
    assert launches[0].mode == 'explore'
    selected_actions = [a for a in out.actions if a['subject_ref']['local_id'] == c2.candidate_id]
    apply_actions(adapter, evidence.task_context, selected_actions, [c2], decision_id='rank-test', selected_launches=launches, candidate_decisions=decisions, ranked_candidate_ids=[c1.candidate_id, c2.candidate_id])
    state = adapter.ledger.read()
    assert c2.candidate_id in state['batches'] and c1.candidate_id not in state['batches']
    stored = state['batches'][c2.candidate_id]['approved_candidate']
    assert stored['candidate_id'] == c2.candidate_id
    assert campaign_contract.select_launches(evidence, [c1], replace(out, actions=[]), slots=1, tick_id='none', fallback_reason=None)[0] == []

def test_deferred_current_ranking_does_not_create_a_second_rank():
    obj = {'candidate_decisions': [to_jsonable(current('A', global_rank=1)), to_jsonable(current('B', global_rank=2))]}
    before = json.loads(json.dumps(obj))
    out = defer(obj, {'proposals': [{'proposal': 'candidate_decisions:0', 'eligible': False}]})
    assert obj == before
    assert [d['candidate_id'] for d in out['candidate_decisions']] == ['B']
    assert out['candidate_decisions'][0]['global_rank'] == 1
    assert 'rank_in_mode' not in out['candidate_decisions'][0]
