"""Fixtures and helpers that ``test_live_campaign_view.py`` shares with other test modules."""

import hashlib
import json
import pytest


def rows(root, filename, values):
    (root/filename).write_text(''.join(json.dumps(row)+'\n' for row in values))


@pytest.fixture
def archive(tmp_path):
    root = tmp_path/'archive'; root.mkdir()
    artifact = root/'original-input.json'; artifact.write_text('{"evidence":"then"}')
    sha = hashlib.sha256(artifact.read_bytes()).hexdigest()
    rows(root, 'evidence_summaries.jsonl', [
        {'tick_id':'early', 'strict_count':0, 'run_su_count':0},
        {'tick_id':'late', 'strict_count':3, 'run_su_count':1,
         'allocated_worker_gpu_h_total':2, 'family_route_accounting':{'mpnn':{
             'native_gpu_h':0.1, 'canonical_evaluation_gpu_h':1.3, 'strict_rows':3,
             'owned_su':1, 'root_credit':{'su':0}}}}])
    rows(root, 'llm_call_records.jsonl', [
        {'tick_id':t, 'call_id':t, 'role':'supervisor',
         'response_text':'<script>bad()</script> '+t, 'abstain':t=='control',
         'fallback_triggered':t=='control', 'provider_usage':{'context_calls':[
             {'input_artifact':{'path':str(artifact),'sha256':sha}}]}}
        for t in ('early','middle','late','control')])
    rows(root, 'dispatch_records.jsonl', [{'tick_id':'control','status':'started','method_family':'mpnn'}])
    (root/'scheduler_observations.json').write_text(json.dumps({
        'idle_by_cause_gpu_h':{'awaiting_llm':0.25},'allocated_observed_gpu_h':2,
        'intervals':[{'end':100,'idle_cause':'awaiting_llm'}]}))
    return root
