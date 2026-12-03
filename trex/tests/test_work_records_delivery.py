"""Current work is included once with recent history, exact identity and shared sources."""
from dataclasses import fields,replace
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from trex import controller,planner,supervisor
from trex.archive import Archive
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import refreshed_context
from trex.llm import context_packing as packing
from trex.schemas import ActionCandidate,DispatchRecord,EvidenceSummary,LaunchDecision,to_jsonable
from trex.tick.archive_snapshot import build_work_records
from trex.work_records import capture,captured_from_evidence,family_load
from trex.tests.fixtures.current_role_record_delivery import ready_current_campaign


def test_empty_current_observation_differs_from_no_observation():
    known=build_work_records([],[],current_work=capture([],[],{}))
    unknown=build_work_records([],[])
    assert known['entries']==unknown['entries']==[]
    assert known['current_observed_at'] is not None
    assert unknown['current_observed_at'] is None
    assert 'pending_family_load' not in {f.name for f in fields(EvidenceSummary)}


def test_current_ids_are_pinned_deduplicated_and_grouped_without_family_storage():
    first=ActionCandidate('C17',[],None,'complexa_beam',{'beam_width':4})
    second=replace(first,candidate_id='C18',config_delta={'beam_width':8})
    evaluator=replace(first,candidate_id='E1',method_family='structure_refilter')
    cpu=replace(first,candidate_id='P1',method_family='proton_pottsmpnn')
    later=[replace(first,candidate_id='later-'+str(i)) for i in range(33)]
    actions=[first,second,evaluator,cpu,*later]
    candidates={c.candidate_id:c for c in actions}
    snapshot=capture([SimpleNamespace(busy=True,cand=c) for c in (first,evaluator,cpu)],
                     ['C17','C18','C18'],candidates)
    records=build_work_records(actions,[],current_work=snapshot, selected_candidate_ids=[])
    entries=records['entries'];ids=[r['candidate_id'] for r in entries]
    assert ids[:4]==['C17','E1','P1','C18']
    assert len(ids)==len(set(ids))==4 and records['omitted_actions']==33
    assert entries[0]['current_status']=='running' and entries[3]['current_status']=='queued'
    assert family_load(SimpleNamespace(execution_realization={'work_records':records}))=={
        'complexa_beam':{'running':1,'queued':1},
        'structure_refilter':{'running':1,'queued':0},'proton_pottsmpnn':{'running':1,'queued':0}}
    assert not any('current_status' in r for r in entries[4:])
    assert records['entries'][0]['requested_config']=={'beam_width':4}
    assert records['entries'][3]['requested_config']=={'beam_width':8}


def test_current_dispatch_uses_only_its_exact_id():
    candidate=ActionCandidate('C',[],None,'complexa_beam',{})
    actual=DispatchRecord('D-actual','T','C','started',worker_started_at=100.)
    other=DispatchRecord('D-other','T','C','dispatch_failed')
    snapshot={'observed_at':200.,'items':{'C':{'status':'running','dispatch_id':'D-actual'}}}
    row,=build_work_records([candidate],iter([actual,other]),current_work=snapshot)['entries']
    assert row['dispatch_id']=='D-actual' and row['state']=='started_completion_unknown'
    row,=build_work_records([candidate],[other],current_work=snapshot)['entries']
    assert row['dispatch_id']=='D-actual' and row['state']=='dispatch_record_unavailable'
    assert row['current_status']=='running'


@pytest.mark.parametrize('role',['planner','supervisor'])
def test_current_rows_survive_archive_source_refresh_and_all_packing(ready_current_campaign,role):
    adapter,evidence,hypothesis,first=ready_current_campaign
    second=replace(first,candidate_id='C18',config_delta={'beam_width':8,'nsteps':200})
    later=[replace(first,candidate_id='later-'+str(i)) for i in range(33)]
    for candidate in [second,*later]:adapter.archive.append(candidate)
    actions=[first,second,*later]
    snapshot=capture([SimpleNamespace(busy=True,cand=first), SimpleNamespace(busy=False,gpu_id='cpu')],['C18'],{c.candidate_id:c for c in actions})
    observed=runtime.project_evidence(adapter,evidence,actions=actions,classified_results=[],
        spawning_actions={},slots=1,current_work=snapshot)
    expected=deepcopy(observed.execution_realization['work_records'])
    assert expected['entries'][0]['candidate_id']==first.candidate_id
    assert expected['entries'][1]['candidate_id']=='C18'
    assert captured_from_evidence(observed)==snapshot
    fresh=refreshed_context(adapter,observed,classified_results=[],spawning_actions={})
    assert fresh.execution_realization['work_records']==expected
    adapter.archive.append(fresh)
    restored,=Archive(adapter.archive.root).iter_records(EvidenceSummary)
    assert restored.execution_realization['work_records']==expected
    reference=fresh.task_context['summary_ref']
    source=runtime.load_snapshot(adapter,fresh.task_context['snapshot_id']).resolve(runtime.RecordRef(**reference))
    assert source['execution_realization']['work_records']==expected
    body=json.loads(planner.build_user_prompt(fresh,[to_jsonable(hypothesis)],[])
        if role=='planner' else supervisor.build_user_prompt(fresh,[hypothesis],[]))
    assert 'pending_family_load' not in body['evidence']
    # execution_realization is report-only: the current rows stay in the summary row bound by summary_ref.
    for name,step in [('initial',lambda body:None),*packing.STEPS]:
        step(body)
        assert 'execution_realization' not in body['evidence'],name
        assert body['task_context']['summary_ref']==reference
        assert body['task_context']['idle_worker_gpus']==0,name


def test_operational_progress_and_review_scope_are_not_configuration_copies():
    from trex.execution.active_work import project
    row=project({'C17':{'dispatch_state':'claimed','cap_gpu_h':1.,'lease_expires_at':4000.}},
        [{'candidate_id':'C17','status':'started','worker_started_at':100.,'method_family':'complexa_beam'}],
        review_batch_ids=('C17',),now=160.)
    assert row['review_due_batch_ids']==['C17']
    item=row['items']['C17']
    assert item['elapsed_s']==60. and item['elapsed_worker_gpu_h']==pytest.approx(1/60)
    assert item['cap_gpu_h']==1. and 'native_progress' in item
    assert 'requested_config' not in item and 'effective_config' not in item


def test_unavailable_candidate_keeps_captured_identity_without_inventing_config():
    snapshot={'observed_at':200.,'items':{'C-missing':{
        'status':'running','family':'complexa_beam','dispatch_id':'D-exact'}}}
    records=build_work_records([],[],current_work=snapshot)
    row,=records['entries']
    assert row['dispatch_id']=='D-exact' and row['requested_config'] is None
    assert row['state']=='source_unavailable'
    evidence=SimpleNamespace(execution_realization={'work_records':records})
    assert captured_from_evidence(evidence)==snapshot
    assert family_load(evidence)=={'complexa_beam':{'running':1,'queued':0}}
