"""Exact observation windows and existing route/role ownership; CPU fixtures only."""
from dataclasses import replace
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
from trex import planner,supervisor
from trex.archive import Archive
from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE
from trex.evidence import route_ledger as routes
from trex.evidence.recent_window import bounds,select,new_su,route_counts
from trex.evaluation_policy import record_binding
from trex.execution import allocation_accounting as aa,campaign_runtime as runtime
from trex.execution.control_actions import refreshed_context
from trex.identity import digest
from trex.llm import context_packing as packing
from trex.schemas import ActionCandidate,ResultRecord,EvidenceSummary,TargetConstraint,to_jsonable
from trex.tick.evidence import EvidenceAssemblyRequest,assemble_tick_evidence
from trex.tick.evidence_clustering import ResultClusteringResult
from trex.work_records import capture
from trex.tests.fixtures.current_role_record_delivery import ready_current_campaign

def counts(recent):
    """The three recent counters (recent cost and its ratio: test_route_ledger_recent_cost)."""
    return {key: recent[key] for key in ('evaluated','strict','new_su')}


from trex.tests.fixtures.exact_recent_routes import NOW, WINDOW, pair, built  # noqa: F401


def test_exact_boundaries_and_noncontiguous_archive_membership(monkeypatch):
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE',STRUCTURAL_BINDER_PROFILE)
    cases=[pair('inside',NOW-30,cluster='x'),pair('outside',WINDOW['start']-1,cluster='y'),
           pair('boundary',WINDOW['start'],cluster='z'),pair('future',NOW+1,cluster='f')]
    data,results,spawning=built(*cases)
    assert [r.result_id for r in select(results,WINDOW,spawning)]==['E-inside','E-boundary']
    row=next(iter(data['route_ledger']['routes']))
    assert counts(routes.ledger_row(data['route_ledger'],row)['recent'])=={'evaluated':2,'strict':2,'new_su':2}
    assert new_su(results,WINDOW,spawning,su_status='ok')==2


def test_strict_duplicates_do_not_become_new_su_and_sources_stay_unchanged():
    cases=[pair('old',NOW-4000,cluster='same'),pair('duplicate',NOW-50,cluster='same'),
           pair('nonstrict',NOW-40,strict=False),pair('new',NOW-20,cluster='new')]
    data,results,spawning=built(*cases)
    before=deepcopy(results)
    row=routes.ledger_row(data['route_ledger'],next(iter(data['route_ledger']['routes'])))
    assert counts(row['recent'])=={'evaluated':3,'strict':2,'new_su':1}
    assert row['owned_su']==2 and row['route_gpu_h']==pytest.approx(.48)
    assert results==before


def test_replay_does_not_renew_collection_time_or_double_count():
    action,root,old=pair('old',NOW-4000,cluster='same')
    replay=replace(old,result_id='replayed',bins={**old.bins,'worker_observed_at':str(NOW-10)})
    rows=[root,old,replay,replace(old,bins={**old.bins,'worker_observed_at':str(NOW-5)})]
    data=routes.build(rows,{root.result_id:action},{action.candidate_id:action},{},recent_window=WINDOW)
    assert not select(rows,WINDOW,{root.result_id:action})
    assert counts(routes.ledger_row(data['route_ledger'],next(iter(data['route_ledger']['routes'])))['recent'])=={'evaluated':0,'strict':0,'new_su':0}


@pytest.mark.parametrize('missing',['time','identity','clustering'])
def test_missing_evidence_is_null_not_false_zero(missing):
    action,root,measured=pair('missing',None if missing=='time' else NOW-10,cluster='s')
    if missing=='identity':measured=replace(measured,bins={k:v for k,v in measured.bins.items() if k!='evaluation_key'})
    data,_,_=built((action,root,measured),status='failed' if missing=='clustering' else 'ok')
    recent=routes.ledger_row(data['route_ledger'],next(iter(data['route_ledger']['routes'])))['recent']
    if missing in {'time','identity'}:assert recent['evaluated'] is None and recent['strict'] is None
    else:assert recent['evaluated']==recent['strict']==1
    assert recent['new_su'] is None


def test_exact_parent_scopes_stay_separate():
    first=pair('P1',NOW-30,cluster='s1',parent='parent-1')
    second=pair('P2',NOW-20,strict=False,parent='parent-2')
    data,_,_=built(first,second)
    rows=data['route_ledger'];assert len(rows['routes'])==2
    assert counts(routes.ledger_row(rows,routes.candidate_route_id(first[0]))['recent'])=={'evaluated':1,'strict':1,'new_su':1}
    assert counts(routes.ledger_row(rows,routes.candidate_route_id(second[0]))['recent'])=={'evaluated':1,'strict':0,'new_su':0}
    capped=routes.view(rows,1)
    assert capped['recent_window']==WINDOW
    assert counts(capped['omitted_routes']['recent'])=={'evaluated':1,'strict':0,'new_su':0}


def allocation_state():
    return {'allocation_accounting':{'current':'new','status':'active','worker_gpu_count':3,
        'allocations':{'old':{'start':NOW-4000,'end':NOW-1400,'allocated_gpu_count':4},
                       'new':{'start':NOW-600,'end':None,'allocated_gpu_count':4}}}}


def test_actual_allocations_exclude_pause_and_local_serving_gpu():
    state=allocation_state();before=deepcopy(state)
    # 400 old seconds +600 new seconds, excluding the800second unallocated gap.
    assert aa.recent_gpu_h(state,WINDOW)=={'worker':pytest.approx(1000/3600*3),'allocated':pytest.approx(1000/3600*4)}
    assert state==before
    assert aa.recent_gpu_h({},WINDOW)=={'worker':None,'allocated':None}


def assembly(results,spawning,denominator):
    return assemble_tick_evidence(EvidenceAssemblyRequest(target=TargetConstraint('t','test'),tick_id='tick-1',tick_id_int=1,
        elapsed_wall_h=2.,remaining_wall_h=10.,pending_children=0,inflight_gpu_h=0.,results=results,hypotheses=[],
        spawning_actions=spawning,prior_evidence=[],clustering=ResultClusteringResult(
            strict_result_ids=frozenset(r.result_id for r in results if r.bins.get('canonical_evaluation_class')=='strict'),
            foldseek_su_status='ok',foldseek_su_coverage=1.),window_size=2,worker_wall_gpu_count=3,enable_exemplars=False,
        charged_gpu_count=4.,charged_gpu_h_total=8.,charged_gpu_h_recent=1.,charged_gpu_h_scope='fixture',
        recent_ticks_history=[],execution_realization={},recent_window_h=.5,recent_window=WINDOW,
        recent_allocated_worker_gpu_h=denominator)).evidence


def test_global_and_routes_share_exact_membership_without_changing_lifetime():
    data,results,spawning=built(pair('new',NOW-20,cluster='new'),pair('outside',NOW-4000,cluster='old'),pair('dup',NOW-10,cluster='old'))
    ev=assembly(results,spawning,1.5)
    assert ev.run_su_count==2 and ev.run_su_count_delta==1 and ev.strict_count==3
    assert ev.recent_window_records==2 and ev.su_per_gpu_h_recent==pytest.approx(1/1.5)
    assert ev.route_ledger['recent_window']==data['route_ledger']['recent_window']==WINDOW
    missing=assembly(results,spawning,None)
    assert missing.recent_allocated_worker_gpu_h is None and missing.su_per_gpu_h_recent is None


@pytest.mark.parametrize('role',['planner','supervisor'])
def test_counts_survive_source_refresh_query_reopen_and_all_packing(ready_current_campaign,role):
    adapter,evidence,hypothesis,seed=ready_current_campaign
    cases=[pair('A-old',NOW-4000,cluster='old',policy=adapter.evaluation_policy,target=adapter.target.target_id),
           pair('A-fail',NOW-30,strict=False,policy=adapter.evaluation_policy,target=adapter.target.target_id),
           pair('B-new',NOW-20,beam=8,cluster='new',policy=adapter.evaluation_policy,target=adapter.target.target_id)]
    actions=[];results=[];spawning={}
    for action,root,measured in cases:
        action=replace(action,hypothesis_refs=seed.hypothesis_refs)
        adapter.archive.append(action);adapter.archive.append(root);adapter.archive.append(measured)
        actions.append(action);results.extend([root,measured]);spawning[root.result_id]=action
    evidence=replace(evidence,recent_window_h=.5,route_ledger={'recent_window':WINDOW},foldseek_su_status='ok')
    observed=runtime.project_evidence(adapter,evidence,actions=actions,classified_results=results,spawning_actions=spawning,current_work=capture([],[],{}))
    expected=deepcopy(observed.route_ledger)
    fresh=refreshed_context(adapter,observed,classified_results=results,spawning_actions=spawning)
    assert fresh.route_ledger==expected
    source,=runtime.resolve_context_refs(adapter,fresh.task_context,[fresh.task_context['summary_ref']])
    assert source['row']['route_ledger']==expected
    query={'collection':'routes','where':{'family':'complexa_beam','config':actions[0].config_delta},'offset':0,'limit':1}
    found,=runtime.resolve_context_refs(adapter,fresh.task_context,[query])
    assert counts(found['rows'][0]['row']['recent'])=={'evaluated':1,'strict':0,'new_su':0}
    adapter.archive.append(fresh)
    restored,=Archive(adapter.archive.root).iter_records(EvidenceSummary)
    assert restored.route_ledger==expected
    body=json.loads(planner.build_user_prompt(fresh,[to_jsonable(hypothesis)],[]) if role=='planner' else supervisor.build_user_prompt(fresh,[hypothesis],[]))
    for name,step in packing.STEPS:
        step(body)
        table=body['evidence']['route_ledger']
        assert table['recent_window']==WINDOW,name
        for rid in table.get('routes',{}):
            assert routes.ledger_row(table,rid)['recent']==routes.ledger_row(expected,rid)['recent'],name


@pytest.mark.parametrize('change',[{'canonical_primary':'false'},{'evaluation_status':'incomplete'},
                                    {'observation_profile':'advisory_only'}])
def test_advisory_or_incomplete_observations_do_not_add_recent_counts(change):
    action,root,measured=pair('advisory',NOW-10,cluster='s')
    measured=replace(measured,bins={**measured.bins,**change})
    data,_,_=built((action,root,measured))
    assert counts(routes.ledger_row(data['route_ledger'],next(iter(data['route_ledger']['routes'])))['recent'])=={'evaluated':0,'strict':0,'new_su':0}


def test_real_tick_uses_collection_time_and_authoritative_allocation_then_advances(ready_current_campaign,monkeypatch):
    from trex import live_tick
    from trex.tests.fixtures.evidence_quality import _record_evidence_tick
    from trex.tests.fixtures.provided_clusters import provided_clustering
    adapter,_,_,seed=ready_current_campaign
    clock=[NOW]
    monkeypatch.setattr(live_tick.time,'time',lambda:clock[0])
    for name,stamp in [('old',NOW-2000),('new',NOW-10)]:
        action,root,measured=pair(name,stamp,cluster=name,policy=adapter.evaluation_policy,target=adapter.target.target_id)
        adapter.archive.append(replace(action,hypothesis_refs=seed.hypothesis_refs))
        adapter.archive.append(root);adapter.archive.append(measured)
    aa.begin(adapter,max_wall_h=2.5,worker_gpu_count=4,allocated_gpu_count=4,deadline=NOW+9000,now=NOW,
        reader=lambda identity:{'job_id':identity,'start':NOW-1200,'end':None,'allocated_gpu_count':4,'state':'RUNNING'},job_id='991')
    monkeypatch.setattr(live_tick,'cluster_evidence_results',provided_clustering)
    cfg=live_tick.LiveTickConfig(recent_window_h=.5,worker_wall_gpu_count=4,enable_exemplars=False)
    _record_evidence_tick(adapter.archive,adapter.target,tick_id='tick001',tick_id_int=1,elapsed_wall_h=1/3,
        remaining_wall_h=2.,cfg=cfg)
    first=list(adapter.archive.iter_records(EvidenceSummary))[-1]
    assert first.run_su_count==first.strict_count==2 and first.run_su_count_delta==1
    assert first.recent_allocated_worker_gpu_h==pytest.approx(4/3)
    assert first.su_per_gpu_h_recent==pytest.approx(.75)
    assert first.route_ledger['recent_window']==WINDOW
    clock[0]=NOW+2000
    _record_evidence_tick(adapter.archive,adapter.target,tick_id='tick002',tick_id_int=2,elapsed_wall_h=3200/3600,
        remaining_wall_h=1.5,cfg=cfg)
    second=list(adapter.archive.iter_records(EvidenceSummary))[-1]
    assert second.run_su_count==2 and second.run_su_count_delta==0
    assert second.recent_allocated_worker_gpu_h==pytest.approx(2.) and second.su_per_gpu_h_recent==0.
    assert second.route_ledger['recent_window']==bounds(clock[0],.5)


def test_obligation_only_replay_cannot_substitute_for_verified_evaluation_identity():
    action,root,old=pair('original',NOW-4000,cluster='same')
    old=replace(old,bins={**old.bins,'tranche_obligation_id':'O1'})
    replay=replace(old,result_id='replay',bins={k:v for k,v in old.bins.items() if k!='evaluation_key'})
    replay=replace(replay,bins={**replay.bins,'worker_observed_at':str(NOW-10)})
    data=routes.build([root,old,replay],{root.result_id:action},{action.candidate_id:action},{},recent_window=WINDOW)
    recent=routes.ledger_row(data['route_ledger'],next(iter(data['route_ledger']['routes'])))['recent']
    assert recent['evaluated'] is None and recent['strict'] is None and recent['new_su'] is None
