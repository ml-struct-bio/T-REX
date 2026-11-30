"""Known archive scope protects source-derived diagnosis, retaining valid lineage.

These tests call the actual diagnosis entry point. Identical Hypothesis content in
another archive is deliberately used; no hash collision or native work is involved.
"""
from copy import deepcopy
from dataclasses import fields, replace
import pytest
from trex.candidate_comparisons import result_ref
from trex.candidate_hypotheses import hypothesis_ref
from trex.diagnosis_outcome import compute_diagnosis_outcomes
from trex.schemas import ActionCandidate, HypothesisCard, to_jsonable
from trex.tests.fixtures.prototypes import _action, _card, _rec
LOCAL = '11111111-1111-4111-8111-111111111111'
FOREIGN = '22222222-2222-4222-8222-222222222222'

def _candidate(refs, *, parent=None, comparison=None):
    return ActionCandidate(candidate_id='remediation-action', hypothesis_refs=refs, parent_result_id=parent, method_family='complexa_beam', config_delta={}, intent_contract={'snapshot_id': 'a' * 64, 'execution_parent_ref': None, 'primary_comparison_ref': comparison})

def _evidence_case(*, origin=LOCAL):
    source = HypothesisCard(hypothesis_id='same-H', tick_created=1, description='Try another route to improve the earlier interface.', evidence_refs=['baseline-p'], proposals=[{'method_family': 'complexa_beam', 'config_delta': {}}])
    action = _candidate([hypothesis_ref(source, archive_id=origin)])
    parent = _rec('baseline-p', [], pLDDT=92.0, iPAE=0.2, binder_scRMSD=1.0, complexa_native_ipTM=0.65)
    child = _rec('child-c', [action.candidate_id], pLDDT=95.0, iPAE=0.18, binder_scRMSD=1.0, complexa_native_ipTM=0.85)
    return (source, action, [parent, child])

def _lineage_case(*,origin=LOCAL):
    source=HypothesisCard('same-H',1,'Compare the real parent interface after redesign.',[],proposals=[{'method_family':'complexa_beam','config_delta':{}}])
    parent=_rec('baseline-p',[],pLDDT=70.0,iPAE=.2,binder_scRMSD=1.0,complexa_native_ipTM=.65)
    child=_rec('child-c',['remediation-action'],pLDDT=95.0,iPAE=.18,binder_scRMSD=1.0,complexa_native_ipTM=.85)
    action=_candidate([hypothesis_ref(source,archive_id=origin)],parent=parent.result_id)
    return source,action,[parent,child]

def _outcome(action, cards, records, *, scope=LOCAL):
    return compute_diagnosis_outcomes(records, spawning_actions={'child-c': action}, hypotheses=cards, archive_id=scope)

def _assert_one_improvement(outcome, axis):
    assert outcome[axis]['attempts'] == outcome[axis]['improved'] == 1
    assert outcome[axis]['strict'] == outcome[axis]['unique_su'] == 1



def test_same_archive_evidence_retains_the_original_remediation_feedback():
    (source, action, records) = _evidence_case()
    outcome = _outcome(action, [source], records)
    assert set(outcome) == {'ipTM'}
    _assert_one_improvement(outcome, 'ipTM')

def test_foreign_source_evidence_cannot_borrow_an_identical_local_card():
    (source, action, records) = _evidence_case(origin=FOREIGN)
    assert _outcome(action, [], records) == {}
    assert _outcome(action, [source], records) == {}



@pytest.mark.parametrize('baseline_kind', ['execution-parent', 'selected-comparison', 'result-parent'])
def test_foreign_source_does_not_discard_valid_parent_feedback(baseline_kind):
    (source, action, records) = _lineage_case(origin=FOREIGN)
    (parent, child) = records
    if baseline_kind == 'selected-comparison':
        action = replace(action, parent_result_id=None, intent_contract={**action.intent_contract, 'primary_comparison_ref': result_ref(parent, archive_id=LOCAL).to_dict()})
    elif baseline_kind == 'result-parent':
        action = replace(action, parent_result_id=None)
        records = [parent, replace(child, parent_ids=[action.candidate_id, parent.result_id])]
    expected = _outcome(action, [], records)
    assert set(expected) == {'ipTM'}
    _assert_one_improvement(expected, 'ipTM')
    assert _outcome(action, [source], records) == expected

def test_mixed_source_evidence_keeps_local_baselines_and_excludes_foreign_ones():
    (local, action, records) = _evidence_case()
    foreign = replace(local, hypothesis_id='another-H', evidence_refs=['foreign-baseline'])
    other_parent = replace(records[0], result_id='foreign-baseline')
    records = [records[0], other_parent, records[1]]
    mixed = replace(action, hypothesis_refs=[hypothesis_ref(foreign, archive_id=FOREIGN), *action.hypothesis_refs])
    expected = _outcome(action, [local, foreign], records)
    _assert_one_improvement(expected, 'ipTM')
    assert _outcome(mixed, [local, foreign], records) == expected



@pytest.mark.parametrize('path', ['evidence', 'execution-parent'])
@pytest.mark.parametrize('availability', ['absent', 'same-id-newer-hash'])
def test_unavailable_exact_sources_do_not_borrow_newer_local_facts(path, availability):
    (source, action, records) = _evidence_case() if path == 'evidence' else _lineage_case()
    if availability == 'absent':
        supplied = []
    elif path == 'evidence':
        supplied = [replace(source, description='A different revision still cites a baseline.')]
    else:
        supplied = [replace(source, description='A different current revision retains the parent comparison.')]
    expected = _outcome(action, [], records)
    assert set(expected) == (set() if path == 'evidence' else {'ipTM'})
    assert _outcome(action, supplied, records) == expected

@pytest.mark.parametrize('path', ['evidence', 'execution-parent'])
def test_exact_old_revision_stays_available_beside_a_newer_same_id_card(path):
    (source, action, records) = _evidence_case() if path == 'evidence' else _lineage_case()
    newer = replace(source, description='Later unrelated revision', evidence_refs=[]) if path == 'evidence' else replace(source, description='Later unrelated revision', evidence_refs=[])
    expected = _outcome(action, [source], records)
    assert expected
    assert _outcome(action, [source, newer], records) == expected

@pytest.mark.parametrize('path', ['evidence', 'execution-parent'])
def test_explicit_typed_content_lookup_remains_read_only_when_scope_is_unspecified(path):
    (source, action, records) = _evidence_case(origin=FOREIGN) if path == 'evidence' else _lineage_case(origin=FOREIGN)
    local = replace(action, hypothesis_refs=[hypothesis_ref(source, archive_id=LOCAL)])
    expected = _outcome(local, [source], records)
    assert expected
    assert _outcome(action, [source], records, scope=None) == expected







def test_source_free_action_keeps_its_actual_parent_diagnosis():
    (_, action, records) = _lineage_case()
    action = replace(action, hypothesis_refs=[])
    outcome = _outcome(action, [], records)
    assert set(outcome) == {'ipTM'}
    _assert_one_improvement(outcome, 'ipTM')

def test_diagnosis_scoping_does_not_mutate_candidate_sources_or_measurements():
    (source, action, records) = _lineage_case(origin=FOREIGN)
    before = deepcopy([to_jsonable(row) for row in [source, action, *records]])
    _outcome(action, [source], records)
    assert [to_jsonable(row) for row in [source, action, *records]] == before
