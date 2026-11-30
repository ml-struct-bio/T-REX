"""Offline launch validation distinguishes contradictions from partial history."""
from copy import deepcopy
import json
import pytest
from trex.analysis import validate_archive
from trex.schemas import ActionCandidate, DispatchRecord, LaunchDecision, to_jsonable
SHAPES = ('current',)

from trex.tests.fixtures.launch_validation_integrity import _launch, _dispatch, _validate  # noqa: F401


@pytest.mark.parametrize('shape', SHAPES)
@pytest.mark.parametrize('status', ('selected', 'rejected'))
def test_declared_launch_statuses_remain_readable_for_every_shape(tmp_path, shape, status):
    report = _validate(tmp_path, [_launch(shape, status)])
    assert report['ok'], report['errors']
    assert report['typed_record_counts']['launch_decisions.jsonl'] == 1

@pytest.mark.parametrize('shape', SHAPES)
@pytest.mark.parametrize('status', (True, 1, 'made_up', 'launched'))
def test_invalid_launch_status_is_reported_for_every_shape(tmp_path, shape, status):
    report = _validate(tmp_path, [_launch(shape, status)])
    assert not report['ok']
    assert any(('launch_decisions.jsonl:record 1' in error and "field 'status' expected one of" in error for error in report['errors']))

@pytest.mark.parametrize('status', ('selected',))
@pytest.mark.parametrize('dispatch_status', ('started', 'parse_failed', 'dispatch_failed'))
def test_matching_selected_or_historical_launch_keeps_valid_dispatch(tmp_path, status, dispatch_status):
    report = _validate(tmp_path, [_launch(status=status)], [_dispatch(status=dispatch_status)])
    assert report['ok'], report['errors']

@pytest.mark.parametrize('dispatch_status', ('started', 'parse_failed', 'dispatch_failed'))
def test_present_foreign_candidate_link_is_a_contradiction(tmp_path, dispatch_status):
    report = _validate(tmp_path, [_launch()], [_dispatch(candidate='C2', status=dispatch_status)])
    assert not report['ok']
    assert any(("candidate_id 'C2' disagrees with launch 'L1' candidate_id 'C1'" in error for error in report['errors']))

@pytest.mark.parametrize('dispatch_status', ('started', 'parse_failed'))
def test_observed_execution_cannot_reference_a_rejected_launch(tmp_path, dispatch_status):
    report = _validate(tmp_path, [_launch(status='rejected')], [_dispatch(status=dispatch_status)])
    assert not report['ok']
    assert any(('requires a selected launch' in error and "'rejected'" in error for error in report['errors']))

def test_prestart_failure_may_reference_rejected_selection_without_claiming_a_start(tmp_path):
    report = _validate(tmp_path, [_launch(status='rejected')], [_dispatch(status='dispatch_failed')])
    assert report['ok'], report['errors']

@pytest.mark.parametrize('identity', ('omitted', None, '', 'L-unknown'))
def test_partial_historical_dispatch_identity_keeps_existing_warning_behavior(tmp_path, identity):
    dispatch = _dispatch(launch_id=identity)
    if identity == 'omitted':
        dispatch.pop('launch_id')
    report = _validate(tmp_path, [_launch()], [dispatch])
    assert report['ok'], report['errors']
    assert any(('unknown launch_id values' in warning for warning in report['warnings'])) == (identity == 'L-unknown')

@pytest.mark.parametrize('change', ({}, {'candidate_id': 'C2'}, {'status': 'rejected'}))
def test_duplicate_launch_id_is_rejected_without_choosing_an_arbitrary_source(tmp_path, change):
    launch = _launch()
    report = _validate(tmp_path, [launch, {**launch, **change}], [_dispatch()])
    assert not report['ok']
    assert any(('duplicate launch_id' in error for error in report['errors']))
    assert not any(('disagrees with launch' in error or 'requires a selected launch' in error for error in report['errors']))

@pytest.mark.parametrize('identity', (True, 1, [], {}))
@pytest.mark.parametrize('owner', ('launch', 'dispatch'))
def test_malformed_identity_is_rejected_without_crashing_link_index(tmp_path, owner, identity):
    (launch, dispatch) = (_launch(), _dispatch())
    (launch if owner == 'launch' else dispatch)['launch_id'] = identity
    report = _validate(tmp_path, [launch], [dispatch])
    assert not report['ok']
    stream = 'launch_decisions.jsonl' if owner == 'launch' else 'dispatch_records.jsonl'
    assert any((stream in error and "field 'launch_id'" in error for error in report['errors']))
