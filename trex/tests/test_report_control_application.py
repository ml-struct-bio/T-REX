import copy
import json

import pytest

from trex.reporting.control import application
from trex.reporting.decisions import decision_view


def fixture():
    call = {'role': 'supervisor', 'tick_id': 'tick834_control'}
    action = {'action': 'stop', 'request_id': 'stop_px', 'snapshot_id': 'original',
              'subject_ref': {'archive_id': 'archive', 'kind': 'batch', 'local_id': 'px'},
              'reason': 'Use the remaining budget elsewhere'}
    record = {'snapshot_id': 'original', 'actions': [action],
              'responses': {'stop_px': {'batch_id': 'px', 'stop_requested': True}}}
    return call, action, {'control:tick834_control': record}


def test_exact_control_application_is_visible_without_new_active_work_input():
    call, action, decisions = fixture()
    before = copy.deepcopy(decisions)
    call['response_text'] = json.dumps({'actions': [action]})
    report = decision_view(call, {}, [], control_decisions=decisions, archive_id='archive')
    applied = report['proposals'][0]['control_application']
    assert applied['status'] == 'recorded_response'
    assert applied['response'] == {'batch_id': 'px', 'stop_requested': True}
    assert decisions == before


@pytest.mark.parametrize('damage', ['tick', 'snapshot', 'request', 'reason', 'archive', 'alias', 'planner'])
def test_control_does_not_join_by_subject_or_time_alone(damage):
    call, action, decisions = fixture()
    action = copy.deepcopy(action)
    if damage == 'tick': call['tick_id'] = 'other'
    if damage == 'snapshot': action['snapshot_id'] = 'new'
    if damage == 'request': action['request_id'] = 'new'
    if damage == 'reason': action['reason'] = 'Different proposal'
    if damage == 'archive': action['subject_ref']['archive_id'] = 'foreign'
    if damage == 'alias': action['subject_ref'] = 'R17'
    if damage == 'planner': call['role'] = 'planner'
    assert application(call, action, decisions, 'archive')['status'] == 'unavailable'


def test_duplicate_request_does_not_inherit_accepted_extensions_response():
    call, first, decisions = fixture()
    first.update(action="extend", request_id="extend_px")
    second = {**first, "reason": "Rejected duplicate extension"}
    record = next(iter(decisions.values()))
    record.update(actions=[first, second], responses={"extend_px": {"lease_revision": 2}},
                  rejections=[{"code": "duplicate_request_id", "details": {"action_index": 1}}])
    assert application(call, first, decisions, "archive")["response"] == {"lease_revision": 2}
    rejected = application(call, second, decisions, "archive")
    assert rejected["status"] == "no_applied_response" and rejected["response"] is None
    del record["rejections"][0]["details"]["action_index"]
    assert application(call, first, decisions, "archive")["status"] == "ambiguous"
    assert application(call, second, decisions, "archive")["status"] == "ambiguous"


def test_rejected_or_ambiguous_actions_are_not_shown_as_applied():
    call, action, decisions = fixture()
    record = decisions['control:tick834_control']
    record['responses'] = {}
    assert application(call, action, decisions, 'archive')['status'] == 'no_applied_response'
    decisions['tick:tick834_control'] = copy.deepcopy(record)
    assert application(call, action, decisions, 'archive')['status'] == 'ambiguous'


@pytest.mark.parametrize('suffix', [':r1', ':r2', ':r10'])
def test_exact_reasked_control_application_is_visible(suffix):
    call, action, decisions = fixture()
    key = next(iter(decisions))
    decisions[key+suffix] = decisions.pop(key)
    result = application(call, action, decisions, 'archive')
    assert result['status'] == 'recorded_response'
    assert result['decision_id'] == key+suffix


@pytest.mark.parametrize('suffix', [':r0', ':r1extra', ':r1:other', '_other:r1'])
def test_reasked_control_does_not_accept_prefix_or_malformed_attempt_matches(suffix):
    call, action, decisions = fixture()
    key = next(iter(decisions))
    decisions[key+suffix] = decisions.pop(key)
    assert application(call, action, decisions, 'archive')['status'] == 'unavailable'


@pytest.mark.parametrize('tick', [None, 17, [], {}])
def test_malformed_tick_does_not_crash_report_projection(tick):
    call, action, decisions = fixture()
    call['tick_id'] = tick
    assert application(call, action, decisions, 'archive')['status'] == 'unavailable'
