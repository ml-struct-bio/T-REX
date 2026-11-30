"""Public strategy and feedback text survives the simplified hypothesis narrative."""

from trex.tests.fixtures.campaign_control import bridge
from trex.schemas import ActionCandidate
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import pytest
from trex import assessment_memory
from trex.archive import Archive
from trex.decision_context import compact_episode, compact_question, hypothesis_stub, question_stub
from trex.execution import campaign_runtime
from trex.llm.context_packing import _core_hypotheses, _hypotheses
from trex.schemas import ActionCandidate, HypothesisCard, PlannerOutput, ResultRecord, to_jsonable
from trex.supervisor import _contract_for_prompt, _hypothesis_for_prompt
from trex.tests.fixtures.campaign_control import campaign
CLAIM = 'Would lower backbone sharpening yield additional distinct strict designs?'
RATIONALE = 'The previous high-confidence outputs reused the same scaffold. Compare a lower backbone sharpening setting while retaining the evaluation protocol. If distinct strict clusters do not increase, redirect effort to another family; model confidence alone does not establish an experimental improvement. ' * 4
DESCRIPTION = CLAIM + '\n' + RATIONALE
OLD_FIELDS = {'claim', 'rationale', 'primary_comparison_ref', 'reasoning_trace', 'decision_question', 'expected_information', 'outcomes'}

def current_card():
    return HypothesisCard(hypothesis_id='strategy-question', tick_created=1, description=DESCRIPTION, evidence_refs=['evidence'], proposals=[{'method_family': 'rfd4_proteina', 'config_delta': {}}], intent='evidence_acquisition')

@pytest.mark.parametrize('profile', ['structural_campaign', 'target_frame_campaign'])
def test_strategy_and_feedback_survive_supervisor_and_both_compaction_levels(monkeypatch, profile):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', profile)
    hypothesis = current_card()
    full = _hypothesis_for_prompt(hypothesis)
    assert full['description'] == DESCRIPTION
    assert not OLD_FIELDS & full.keys()
    payload = {'hypotheses': [full], 'task_context': {'profile': profile}}
    _hypotheses(payload)
    assert payload['hypotheses'][0]['description'] == DESCRIPTION
    _core_hypotheses(payload)
    core = payload['hypotheses'][0]
    assert core['description'] == DESCRIPTION
    assert not OLD_FIELDS & core.keys()
    assert core['proposals'] == hypothesis.proposals
    contract = _contract_for_prompt({'execution_parent_ref': None, 'intent': hypothesis.intent})
    assert not {'description', 'claim', 'rationale'} & contract.keys()
    assert contract['intent'] == hypothesis.intent

def test_current_card_and_question_stubs_keep_rationale_without_old_empty_keys():
    hypothesis = current_card()
    card = to_jsonable(hypothesis)
    stub = hypothesis_stub(card)
    question = {'hypothesis_id': hypothesis.hypothesis_id, 'description': DESCRIPTION, 'intent': hypothesis.intent}
    for view in (stub, compact_question(question), question_stub(question)):
        assert view['description'] == DESCRIPTION
        assert not OLD_FIELDS & view.keys()

def test_current_question_description_is_part_of_its_evidence_signature():
    question=current_card()
    signature=assessment_memory.evidence_signature(question,{})
    revised=replace(question,description='A revised research question and its evidence.')
    assert assessment_memory.evidence_signature(revised,{})!=signature
    assert question.description==DESCRIPTION

def test_active_question_memory_preserves_current_strategy_and_feedback(campaign):
    (adapter, evidence) = campaign
    hypothesis = current_card()
    adapter.archive.append(hypothesis)
    measurements = list(adapter.archive.iter_records(ResultRecord))
    projected = campaign_runtime.project(adapter, evidence)
    question = next((q for q in projected['active_question_memory'] if q['hypothesis_id'] == hypothesis.hypothesis_id))
    assert question['description'] == DESCRIPTION
    assert not OLD_FIELDS & question.keys()
    assert list(adapter.archive.iter_records(ResultRecord)) == measurements
    restored = list(Archive(adapter.archive.root, target_id=evidence.target_id).iter_records(HypothesisCard))[-1]
    assert restored.description == DESCRIPTION
    assert not hasattr(restored, 'support_points') and (not hasattr(restored, 'contradiction_points'))

def test_decision_episode_and_compaction_keep_the_exact_current_source_narrative():
    from trex.tests.fixtures.decision_memory import fixture,project
    from trex.identity import RecordRef,digest
    state,summary,entries=fixture();before=project(state,summary,entries)[0][0]
    modern=deepcopy(state);current_entries=[]
    for ref,row in entries:
        if ref.kind=='hypothesis':
            row={**row,'description':DESCRIPTION}
            ref=RecordRef(ref.archive_id,ref.kind,ref.local_id,digest(row))
            modern['batches']['b']['approved_candidate']['hypothesis_refs']=[ref.to_dict()]
        current_entries.append((ref,row))
    capsule=project(modern,summary,current_entries)[0][0]
    for question in (capsule['questions'][0],compact_episode(capsule)['questions'][0]):
        assert question['description']==DESCRIPTION and not OLD_FIELDS & question.keys()
    assert capsule['status']==before['status'] and capsule['batch_coverage']==before['batch_coverage']

def test_core_minimum_preserves_the_current_long_question_description():
    from trex.llm.context_packing import _core_minimum
    description=CLAIM*6+'\n'+RATIONALE
    item={'hypothesis_id':'long-question','description':description}
    payload={'task_context':{'profile':'structural_campaign','presentation':{'form':'packed_core'}},
        'active_hypotheses':{'items':[item],'total':1,'shown':1,'omitted':0}}
    receipt=_core_minimum(payload)
    assert receipt['form']=='packed_core_minimum'
    shown=payload['active_hypotheses']['items'][0]
    assert shown['description']==description and not OLD_FIELDS & shown.keys()
