"""Report-only integrity boundaries; no scheduler/model behavior changes."""
import copy
import hashlib
import json
from pathlib import Path

import pytest
from trex.identity import digest
from trex.reporting import allocation as report


@pytest.fixture
def case(tmp_path, monkeypatch):
    root=tmp_path/'archive';root.mkdir()
    row={'result_id':'same-local-id','metrics':{'pLDDT':95},'bins':{'canonical_evaluation_class':'strict'}}
    (root/'archive_identity.json').write_text(json.dumps({'archive_id':'origin'}))
    (root/'result_records.jsonl').write_text(json.dumps(row)+'\n')
    ref={'archive_id':'origin','kind':'result','local_id':row['result_id'],'row_sha256':digest(row)}
    obs={'status':'complete','canonical_primary':True,'receipt_ref':ref,
         'result_join':'hash_verified','metrics':row['metrics']}
    batch={'candidate_id':'batch','method_family':'method','charged_gpu_h':1.0,'observations':[obs]}
    monkeypatch.setattr(report,'campaign_summary',lambda root: {'existing_summary':True})
    monkeypatch.setattr(report,'decision_trace',lambda root,**kwargs: [{'tick_id':'middle','launches':[{'candidate_id':'batch'}]}])
    monkeypatch.setattr(report,'execution_outcomes',lambda root: {'batches':[copy.deepcopy(batch)]})
    return root,row,obs


def test_exact_join_keeps_cost_scope_and_does_not_write_archive(case,tmp_path):
    root,_,_=case
    before=report.fingerprint(root)
    value=report.write_report(root,tmp_path/'report',tick='middle')
    assert report.fingerprint(root)==before
    assert value['families']['method']['recorded_strict_observations']==1
    assert value['families']['method']['native_batch_charged_gpu_h']==1
    assert value['requested_tick']=='middle'


@pytest.mark.parametrize('damage',['other_archive','wrong_hash','duplicate_id','pending'])
def test_untrusted_or_pending_results_do_not_become_verified_strict(case,damage):
    root,row,obs=case
    if damage=='other_archive':obs['receipt_ref']['archive_id']='other'
    if damage=='wrong_hash':obs['receipt_ref']['row_sha256']='0'*64
    if damage=='duplicate_id':(root/'result_records.jsonl').write_text((json.dumps(row)+'\n')*2)
    if damage=='pending':obs['status']='pending'
    value=report.collect_report(root,tick='middle')
    assert value['families']['method']['recorded_strict_observations']==0
    if damage!='pending':assert value['selected_eventual_batches'][0]['observations'][0]['metrics'] is None


def test_inside_archive_output_and_symlink_are_rejected(case,tmp_path):
    root,_,_=case
    link=tmp_path/'alias';link.symlink_to(root,target_is_directory=True)
    for output in (root/'report',link/'report'):
        with pytest.raises(ValueError,match='outside'):report.write_report(root,output)
    assert not (root/'report').exists()


def test_change_during_read_does_not_publish_report(case,tmp_path,monkeypatch):
    root,_,_=case
    def changed(root):
        (root/'new.json').write_text('{}')
        return {}
    monkeypatch.setattr(report,'campaign_summary',changed)
    output=tmp_path/'report'
    with pytest.raises(ValueError,match='changed'):report.write_report(root,output)
    assert not output.exists()


def test_missing_tick_is_not_replaced_with_a_recent_decision(case):
    value=report.collect_report(case[0],tick='absent')
    assert value['selected_decision_overview']==[]
    assert value['selected_eventual_batches']==[]


@pytest.mark.parametrize('relative', [False, True])
def test_role_input_paths_resolve_against_the_original_archive(case, tmp_path, relative):
    root, _, _ = case
    artifact = root/'input.json'
    artifact.write_text('{"evidence":"then"}')
    call = {'tick_id':'middle', 'provider_usage':{'context_calls':[
        {'input_artifact':{'path': artifact.name if relative else str(artifact),
                           'sha256':hashlib.sha256(artifact.read_bytes()).hexdigest()}}]}}
    (root/'llm_call_records.jsonl').write_text(json.dumps(call)+'\n')
    value = report.collect_report(root, tick='middle')
    check = value['exact_role_input_checks'][0]['input_artifacts'][0]
    assert check['status'] == 'verified'
    assert check['path'] == str(artifact)
