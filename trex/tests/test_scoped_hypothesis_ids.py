"""Known-origin grouping uses current exact references only."""
from copy import deepcopy
import pytest
from trex.candidate_hypotheses import candidate_hypothesis_ids
from trex.identity import RecordRef, digest
from trex.schemas import ActionCandidate, to_jsonable
LOCAL = '11111111-1111-4111-8111-111111111111'
FOREIGN = '22222222-2222-4222-8222-222222222222'
ABSENT = '33333333-3333-4333-8333-333333333333'
FORMS = ('json-row', 'ref-row', 'candidate')

def _ref(archive_id, local_id, revision='a'):
    return RecordRef(archive_id, 'hypothesis', local_id, revision * 64)

def _mixed_refs():
    return [_ref(FOREIGN, 'Q1'), _ref(LOCAL, 'Q2'), _ref(LOCAL, 'Q1'), _ref(LOCAL, 'Q2', 'b'), _ref(FOREIGN, 'Q3')]

def _candidate(refs, form):
    if form == 'json-row':
        return {'hypothesis_refs': [ref.to_dict() for ref in refs]}
    if form == 'ref-row':
        return {'hypothesis_refs': list(refs)}
    return ActionCandidate(candidate_id='scope-test', hypothesis_refs=list(refs), parent_result_id=None, method_family='complexa_beam', config_delta={})



@pytest.mark.parametrize('form', FORMS)
def test_unscoped_projection_retains_existing_cross_archive_grouping(form):
    candidate = _candidate(_mixed_refs(), form)
    assert candidate_hypothesis_ids(candidate) == ['Q1', 'Q2', 'Q3']

@pytest.mark.parametrize('form', FORMS)
def test_unknown_scope_retains_existing_cross_archive_grouping(form):
    candidate = _candidate(_mixed_refs(), form)
    assert candidate_hypothesis_ids(candidate, archive_id=None) == ['Q1', 'Q2', 'Q3']

@pytest.mark.parametrize('form', FORMS)
def test_known_scope_filters_before_local_id_deduplication(form):
    candidate = _candidate(_mixed_refs(), form)
    before = deepcopy(to_jsonable(candidate))
    assert candidate_hypothesis_ids(candidate, archive_id=LOCAL) == ['Q2', 'Q1']
    assert to_jsonable(candidate) == before

def test_foreign_scope_selects_its_own_ordered_logical_ids():
    candidate = _candidate(_mixed_refs(), 'candidate')
    assert candidate_hypothesis_ids(candidate, archive_id=FOREIGN) == ['Q1', 'Q3']

def test_known_scope_without_matching_refs_returns_no_ids():
    candidate = _candidate(_mixed_refs(), 'json-row')
    assert candidate_hypothesis_ids(candidate, archive_id=ABSENT) == []

def test_same_archive_revisions_group_without_resolving_a_current_hash():
    candidate = _candidate([_ref(LOCAL, 'Q1', 'a'), _ref(LOCAL, 'Q1', 'b'), _ref(LOCAL, 'Q2', 'c'), _ref(LOCAL, 'Q1', 'a')], 'ref-row')
    assert candidate_hypothesis_ids(candidate, archive_id=LOCAL) == ['Q1', 'Q2']

@pytest.mark.parametrize('form', ('row', 'candidate'))
def test_source_free_candidates_remain_source_free_with_known_scope(form):
    candidate = {'hypothesis_refs':[]} if form == 'row' else _candidate([], 'candidate')
    assert candidate_hypothesis_ids(candidate, archive_id=LOCAL) == []

@pytest.mark.parametrize('row',[{}, {'hypothesis_ids':['Q2','Q1','Q2']}])
def test_missing_or_retired_source_identity_is_rejected(row):
    before=deepcopy(row)
    with pytest.raises(ValueError):candidate_hypothesis_ids(row,archive_id=LOCAL)
    assert row==before


def test_projection_does_not_rewrite_raw_refs_or_return_a_shared_source_list():
    row = _candidate(_mixed_refs(), 'json-row')
    before = deepcopy(row)
    before_hash = digest(row)
    projected = candidate_hypothesis_ids(row, archive_id=LOCAL)
    projected.append('unrecorded')
    assert row == before
    assert digest(row) == before_hash
    assert candidate_hypothesis_ids(row) == ['Q1', 'Q2', 'Q3']
    assert candidate_hypothesis_ids(row, archive_id=LOCAL) == ['Q2', 'Q1']

def test_mixed_exact_and_historical_provenance_is_still_rejected():
    row = {'hypothesis_refs': [_ref(LOCAL, 'Q1').to_dict()], 'hypothesis_ids': ['Q1']}
    with pytest.raises(ValueError, match='exact hypothesis_refs'):
        candidate_hypothesis_ids(row)
