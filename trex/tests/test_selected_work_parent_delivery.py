"""One selected work list and exact shared parent context; no new allocation policy."""
from dataclasses import replace
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
from trex import planner,supervisor
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import refreshed_context
from trex.identity import RecordRef,digest
from trex.llm import context_packing as packing
from trex.schemas import ResultRecord,DispatchRecord,to_jsonable
from trex.work_records import capture
from trex.execution.worker_accounting import launch_key
from trex.tests.fixtures.current_role_record_delivery import ready_current_campaign


from trex.tests.fixtures.selected_work_parent_delivery import add_parent_run  # noqa: F401


@pytest.mark.parametrize('role',['planner','supervisor'])
def test_parent_and_selected_child_are_shared_once_through_source_refresh_and_packing(ready_current_campaign,role):
    adapter,_,hypothesis,_=ready_current_campaign
    evidence,parent_ref,results,actions,spawning=add_parent_run(ready_current_campaign,children=2,current=True)
    records=evidence.execution_realization['work_records']
    children=[r for r in records['entries'] if r.get('family')=='proteinmpnn_redesign']
    assert len(children)==2
    assert all(r['current_status']=='running' and r['execution_parent_refs']==[parent_ref] for r in children)
    assert len(records['parents'])==1
    parent=next(iter(records['parents'].values()))
    assert parent['ref']==parent_ref and parent['family']=='complexa_beam'
    assert parent['recorded_result_gpu_h']==2.
    assert parent['generating_setup']['requested_config']=={'beam_width':4,'nsteps':200}
    assert not any(r.get('candidate_id','').startswith('unexecuted-') for r in records['entries'])
    assert all('examples' not in v for v in records['selection_by_family'].values())
    original=deepcopy(records)
    evidence=refreshed_context(adapter,evidence,classified_results=results,spawning_actions=spawning)
    assert evidence.execution_realization['work_records']==original
    snapshot=runtime.load_snapshot(adapter,evidence.task_context['snapshot_id'])
    source=snapshot.resolve(RecordRef(**evidence.task_context['summary_ref']))
    assert source['execution_realization']['work_records']==original
    resolved=snapshot.resolve(RecordRef(**parent_ref))
    assert resolved['result_id']=='parent-R'
    body=json.loads(planner.build_user_prompt(evidence,[to_jsonable(hypothesis)],[])
        if role=='planner' else supervisor.build_user_prompt(evidence,[hypothesis],[]))
    # execution_realization is report-only: the summary row above keeps parent and children;
    # the parent's own input row keeps its family and is never a reference into the summary.
    row=next(r for r in body['task_context']['input_rows'] if r.get('ref')==parent_ref)
    assert row['family']==parent['family'] and 'parent_facts_ref' not in row
    for name,step in [('initial',lambda body:None),*packing.STEPS]:
        step(body)
        assert 'execution_realization' not in body['evidence'],name
        assert 'execution_examples' not in body['task_context']


def test_stale_parent_revision_is_explicitly_unavailable(ready_current_campaign):
    evidence,ref,_,_,_=add_parent_run(ready_current_campaign,stale=True)
    parents=evidence.execution_realization['work_records']['parents']
    stale=[p for p in parents.values() if p['ref']['row_sha256']!=ref['row_sha256']]
    assert stale and all(p=={'ref':p['ref'],'status':'unavailable_recorded_revision'} for p in stale)


def test_result_and_start_failures_keep_their_existing_separate_display_counts(ready_current_campaign):
    adapter,evidence,_,first=ready_current_campaign
    actions=[];results=[];dispatches=[];spawning={}
    for i in range(6):
        candidate=replace(first,candidate_id='result-fail-'+str(i));adapter.archive.append(candidate);actions.append(candidate)
        record=ResultRecord('fail-R-'+str(i),[candidate.candidate_id],adapter.target.target_id,candidate.method_family,
            {},.2,'nonzero_exit',bins={'worker_launch_key':'failed-worker-'+str(i),'failure_category':'oom'})
        adapter.archive.append(record);results.append(record);spawning[record.result_id]=candidate
        failed=replace(first,candidate_id='start-fail-'+str(i));adapter.archive.append(failed);actions.append(failed)
        event=DispatchRecord('D-failed-'+str(i),'T',failed.candidate_id,'dispatch_failed',
            method_family=failed.method_family,system_reason='missing executable')
        adapter.archive.append(event);dispatches.append(event)
    observed=runtime.project_evidence(adapter,evidence,actions=actions,classified_results=results,
        spawning_actions=spawning,dispatch_records=dispatches,current_work=capture([],[],{}))
    records=observed.execution_realization['work_records']
    states=records['selection_by_family'][first.method_family]
    assert states['counts']['failure']==4
    assert states['dispatch_failure']=={'shown':4,'available':6}
    event_ids={r['dispatch_id'] for r in records['entries'] if r.get('dispatch_id')}
    assert event_ids=={'D-failed-'+str(i) for i in range(2,6)}
    examples=[r for r in records['entries'] if r.get('outcomes')]
    assert len(examples)==4 and all(r['failure']['category']=='oom' for r in examples)


def test_retry_of_same_candidate_does_not_merge_different_workers(ready_current_campaign):
    adapter,evidence,_,candidate=ready_current_campaign
    old=ResultRecord('old-worker-result',[candidate.candidate_id],adapter.target.target_id,candidate.method_family,
        {},.1,'ok',bins={'worker_launch_key':'old-worker'})
    adapter.archive.append(old)
    snapshot={'observed_at':200.,'items':{candidate.candidate_id:{'status':'running',
        'family':candidate.method_family,'worker_launch_key':'new-worker','dispatch_id':'D-new'}}}
    observed=runtime.project_evidence(adapter,evidence,actions=[candidate],classified_results=[old],
        spawning_actions={old.result_id:candidate},current_work=snapshot)
    rows=[r for r in observed.execution_realization['work_records']['entries'] if r.get('candidate_id')==candidate.candidate_id]
    assert len(rows)==2 and sum('current_status' in r for r in rows)==1
    assert {(r.get('execution') or {}).get('worker_launch_key') for r in rows}=={'old-worker','new-worker'}
