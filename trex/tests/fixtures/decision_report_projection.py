"""Fixtures and helpers that ``test_decision_report_projection.py`` shares with other test modules."""

import json


def example():
    call = {'tick_id': 'middle', 'role': 'supervisor', 'call_id': 'call1',
            'input_rounds': [{'snapshot_id': 'old-view'}],
            'response_text': json.dumps({'candidate_decisions': [{
                'candidate_id': 'c1', 'evidence_refs': ['R17'],
                'reasoning_trace': 'Only interface deficit; sequence change may help. Try one batch and inspect whether iPAE becomes lower.'}]})}
    launch = {'tick_id': 'middle', 'candidate_id': 'c1', 'launch_id': 'launch1', 'status': 'selected'}
    actions = {'launch_decisions.jsonl': [launch],
               'dispatch_records.jsonl': [{**launch, 'status': 'started'}]}
    batches = [{'candidate_id': 'c1', 'approved_launch': launch, 'approved_candidate': {'config_delta': {'n': 8}},
                'charged_gpu_h': .2, 'batch_sealed': False,
                'observations': [{'status': 'pending', 'result_join': 'not_recorded', 'metrics': None}]}]
    return call, actions, batches
