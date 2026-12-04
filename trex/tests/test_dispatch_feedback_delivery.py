"""No-result dispatch facts reach both roles without changing execution policy."""
from copy import deepcopy
from dataclasses import replace
import json,socket
from types import SimpleNamespace
import pytest
from trex import live_tick,planner,supervisor,campaign_contract
from trex.archive import Archive
from trex.decision_context import core_view
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import refreshed_context
from trex.execution.tranche_controller import TrancheController
from trex.identity import digest
from trex.llm import context_packing as packing
from trex.llm.retention_policy import unclassified
from trex.record_reconstruction import _reconstruct
from trex.schemas import ActionCandidate,DispatchRecord,EvidenceSummary,LaunchDecision,PlannerOutput,SupervisorOutput,to_jsonable
from trex.tick.archive_snapshot import build_work_records
from trex.tests.fixtures.campaign_control import campaign,bridge
from trex.tests.fixtures.target_neutral_campaign import target_campaign
from trex.tests.fixtures.route_snapshot_consistency import _capture,_config
from trex.tests.fixtures.dispatch_attempt_writers import _parse_fixture
from trex.tests.fixtures.planner_reply import planner_reply
from trex.evidence.route_ledger import candidate_route_id
from trex.execution_diagnostics import FAILURE_COLUMNS,failure_summary

REASONS=[None,'',False,0,'FileNotFoundError: backend executable unavailable','high_cost_inflight_cap: active=1']

@pytest.fixture(autouse=True)
def offline(monkeypatch):
 def deny(*a,**k):raise AssertionError('Dispatch feedback probes must not call the network')
 monkeypatch.setattr(socket.socket,'connect',deny);monkeypatch.setattr(socket,'create_connection',deny)


def records(status='dispatch_failed',reason='fixture_backend_missing: executable_not_found'):
 candidate=ActionCandidate('C-feedback',[],None,'complexa_beam',{'beam_width':16,'nsteps':200})
 launch=LaunchDecision('L-feedback','T-selected',candidate.candidate_id,'selected','explore',None)
 dispatch=DispatchRecord('D-feedback','T-dispatch',candidate.candidate_id,status,launch_id=launch.launch_id,method_family=candidate.method_family,system_reason=reason)
 return candidate,launch,dispatch


def add(adapter,status='dispatch_failed',reason='fixture_backend_missing: executable_not_found'):
 candidate,launch,dispatch=records(status,reason)
 for row in (candidate,launch,dispatch):adapter.archive.append(row)
 return candidate,launch,dispatch


@pytest.mark.parametrize('reason',REASONS,ids=['null','empty','false','zero','missing-backend','capacity'])
def test_exact_event_reason_is_joined_with_requested_config_without_fallback(reason):
 candidate,launch,dispatch=records(reason=reason)
 raw=to_jsonable(dispatch)
 before=deepcopy(to_jsonable([candidate,launch,dispatch]))
 history=build_work_records([candidate],[dispatch],[launch],now=1000)
 row,=history['entries']
 assert row['dispatch_id']==dispatch.dispatch_id and 'system_reason' in row
 assert type(row['system_reason']) is type(reason) and row['system_reason']==reason
 assert row['requested_config']==candidate.config_delta
 assert row['state']=='failed'
 assert 'effective_config' not in row
 assert to_jsonable([candidate,launch,dispatch])==before
 row['requested_config']['beam_width']=2
 assert candidate.config_delta['beam_width']==16


@pytest.mark.parametrize('status,expected',[('selected','selected_not_started'),('rejected','proposed')])
def test_only_actual_selected_launches_label_an_unstarted_proposal(status,expected):
 candidate,launch,_=records();launch=replace(launch,status=status)
 assert build_work_records([candidate],[],[launch])['entries'][0]['state']==expected


def test_same_candidate_new_dispatch_does_not_inherit_prior_reason_or_identity():
 candidate,launch,failed=records()
 history=build_work_records([candidate],[failed],[launch]);before=deepcopy(history)
 started=replace(failed,dispatch_id='D-restart',status='started',system_reason='worker started')
 current=build_work_records([candidate],[failed,started],[launch])
 assert history==before and history['entries'][0]['dispatch_id']==failed.dispatch_id
 row,=current['entries'];assert row['dispatch_id']==started.dispatch_id
 assert row['system_reason']=='worker started' and row['state']=='started_completion_unknown'


def test_explicit_candidate_selection_and_missing_dispatch_semantics_stay():
 actions=[ActionCandidate('C'+str(i),[],None,'complexa_beam',{'beam_width':i+1}) for i in range(40)]
 history=build_work_records(actions,[],selected_candidate_ids=[a.candidate_id for a in actions[8:]])
 assert len(history['entries'])==32 and history['omitted_actions']==8 and history['total_actions']==40
 assert history['entries'][0]['candidate_id']=='C8'
 assert all('dispatch_id' not in row and 'system_reason' not in row and row['state']=='proposed' for row in history['entries'])


def prepare(campaign,target_campaign,*,goals=False,status='dispatch_failed'):
 adapter,evidence=campaign
 target_campaign(adapter.target.target_id,goals=[{'id':'fixture_goal','description':'Observe target preference without changing structural SU.'}] if goals else [])
 candidate,launch,dispatch=add(adapter,status)
 current=({'observed_at':1000.,'items':{candidate.candidate_id:{'status':'running' if status=='started' else 'queued',
     'family':candidate.method_family,**({'dispatch_id':dispatch.dispatch_id} if status=='started' else {})}}}
     if status in {'started','dispatch_deferred'} else None)
 evidence=runtime.project_evidence(adapter,evidence,actions=[candidate],dispatch_records=[dispatch],classified_results=[],slots=2,current_work=current)
 return adapter,evidence,candidate,dispatch


def _frozen(adapter,context):
 """The exact frozen summary row of the bound snapshot, as {ref,row}."""
 ref=context['summary_ref']
 return [{'ref':ref,'row':runtime.load_snapshot(adapter,context['snapshot_id']).resolve(runtime.RecordRef(**ref))}]


def line(body,candidate,dispatch,state):
 """The failure-summary line of this no-result dispatch (execution_realization itself is report-only)."""
 summary=body['evidence'].get('execution_failure_summary')
 if summary is None:
  return False
 recent=summary['recent']
 assert recent['columns']==list(FAILURE_COLUMNS)
 return [candidate.method_family,state,dispatch.system_reason,candidate_route_id(candidate),None,None,None,None] in recent['rows']


def both(adapter,evidence):
 source,=_frozen(adapter,evidence.task_context)
 assert digest(source['row'])==source['ref']['row_sha256']
 expected=evidence.execution_realization['work_records']
 assert source['row']['execution_realization']['work_records']==expected
 for role,module in [('planner',planner),('supervisor',supervisor)]:
  body=json.loads(module.build_user_prompt(evidence,[],[]))
  # The frozen summary row keeps the whole history; the role view shows its compact failure summary.
  assert 'execution_realization' not in body['evidence']
  assert body['evidence'].get('execution_failure_summary')==failure_summary(evidence.execution_realization)
  assert 'dispatch_realization' not in body['evidence']
  assert 'work_records' not in body['evidence'] and 'execution_realization' not in body['task_context']
  assert not unclassified(body)
  yield role,body,expected,source


@pytest.mark.parametrize('goals',[False,True],ids=['su-only','goals'])
@pytest.mark.parametrize('status,expected',[('dispatch_failed','failed'),('dispatch_deferred','dispatch_deferred'),('parse_failed','failed'),('started','started_completion_unknown')])
def test_actual_both_role_builders_and_source_share_exact_no_result_feedback(campaign,target_campaign,goals,status,expected):
 adapter,evidence,candidate,dispatch=prepare(campaign,target_campaign,goals=goals,status=status)
 for role,body,history,source in both(adapter,evidence):
  row=next(r for r in history['entries'] if r.get('dispatch_id')==dispatch.dispatch_id);assert row['state']==expected
  assert row['system_reason']==dispatch.system_reason and row['requested_config']==candidate.config_delta
  # Running or queued work (prepare marks started and deferred dispatches as current) is not a failure line.
  assert line(body,candidate,dispatch,expected) is (status not in {'started','dispatch_deferred'})
  assert not any(r.parent_ids==[candidate.candidate_id] for r in adapter.archive.iter_records(__import__('trex.schemas',fromlist=['ResultRecord']).ResultRecord))


@pytest.mark.parametrize('role',['planner','supervisor'])
def test_actual_packing_and_emergency_preserve_whole_selected_feedback(campaign,target_campaign,role):
 adapter,evidence,candidate,dispatch=prepare(campaign,target_campaign)
 _,body,expected,_=next(item for item in both(adapter,evidence) if item[0]==role)
 summary=deepcopy(body['evidence']['execution_failure_summary'])
 assert line(body,candidate,dispatch,'failed')
 original=deepcopy(body)
 source_before=deepcopy(_frozen(adapter,evidence.task_context))
 packed=packing.pack_request(body,campaign_contract.system_prompt(role),role=role,max_bytes=270000)
 from trex.evidence_exposure import inventory
 assert inventory(packed)['inventory_valid']
 assert json.loads(packed['validation_payload'])['evidence']['execution_failure_summary']==summary
 body['task_context']=core_view(body['task_context'],supervisor=role=='supervisor')
 for stage in (packing._core_evidence,packing._core_minimum,packing._core_emergency):
  stage(body)
  assert body['evidence']['execution_failure_summary']==summary
 assert body['task_context']['presentation']['emergency']
 assert _frozen(adapter,evidence.task_context)==source_before
 assert _frozen(adapter,evidence.task_context)[0]['row']['execution_realization']['work_records']==expected
 assert original['evidence']['execution_failure_summary']==summary


def test_refresh_rebuilds_current_feedback_but_old_snapshot_stays_exact(campaign,target_campaign):
 adapter,evidence,candidate,failed=prepare(campaign,target_campaign)
 before=deepcopy(evidence.execution_realization);old_context=deepcopy(evidence.task_context)
 old_source,=_frozen(adapter,old_context)
 started=replace(failed,dispatch_id='D-restart',status='started',system_reason='new worker started')
 adapter.archive.append(started)
 current={'observed_at':1001.,'items':{candidate.candidate_id:{'status':'running',
     'family':candidate.method_family,'dispatch_id':started.dispatch_id}}}
 next_tick=runtime.project_evidence(adapter,evidence,classified_results=[],spawning_actions={},current_work=current)
 refreshed=refreshed_context(adapter,next_tick,classified_results=[],spawning_actions={})
 assert evidence.execution_realization==before
 assert _frozen(adapter,old_context)==[old_source]
 assert any(r.get('dispatch_id')==failed.dispatch_id for r in old_source['row']['execution_realization']['work_records']['entries'])
 for role,body,history,source in both(adapter,refreshed):
  row=next(row for row in history['entries'] if row.get('candidate_id')==candidate.candidate_id)
  assert row['dispatch_id']==started.dispatch_id and row['system_reason']==started.system_reason
  assert not line(body,candidate,started,'started_completion_unknown')  # running work is not a failure line
  assert source['ref']['row_sha256']!=old_context['summary_ref']['row_sha256']


@pytest.mark.parametrize('reopen',[False,True],ids=['initial','reopened'])
def test_live_tick_delivers_current_history_once_before_frozen_summary_source(campaign,target_campaign,monkeypatch,reopen):
 adapter,original=campaign;target_campaign(adapter.target.target_id)
 candidate,launch,dispatch=add(adapter)
 if reopen:
  frozen=adapter.archive.root/'tranche_controller_config.json';before=frozen.read_bytes()
  adapter=TrancheController(Archive(adapter.archive.root),target=adapter.target,target_pdb=adapter.target_pdb,config=json.loads(before))
  assert frozen.read_bytes()==before
 from trex.tick import archive_snapshot
 from trex import work_records as work_module
 calls=[];real_history=work_module.merge
 def counted(*args,**kwargs):
  calls.append(1);return real_history(*args,**kwargs)
 monkeypatch.setattr(work_module,'merge',counted)
 seen=[]
 def planner_answer(evidence,**kwargs):
  seen.append(_capture('planner',adapter,evidence,kwargs))
  return PlannerOutput(True,True,None,[],'Offline dispatch feedback fixture.','{}',{'resolved_model_status':'verified'})
 def supervisor_answer(evidence,hypotheses,candidates,**kwargs):
  seen.append(_capture('supervisor',adapter,evidence,kwargs,hypotheses,candidates))
  return SupervisorOutput(True,True,None,{},[],'Offline dispatch feedback fixture.','{}',{'resolved_model_status':'verified'},[])
 monkeypatch.setattr(live_tick,'call_planner',planner_answer);monkeypatch.setattr(live_tick,'call_supervisor',supervisor_answer)
 live_tick.run_live_tick(adapter.archive,adapter.target,tick_id='feedback-source',tick_id_int=2,elapsed_wall_h=.01,remaining_wall_h=1.,available_slots_override=1,cfg=_config())
 assert [item['role'] for item in seen]==['planner','supervisor']
 assert len(calls)==1
 archived=list(adapter.archive.iter_records(EvidenceSummary))[-1]
 for item in seen:
  expected=item['source']['execution_realization']['work_records']
  assert 'execution_realization' not in item['body']['evidence']
  assert item['body']['evidence']['execution_failure_summary']==failure_summary(item['source']['execution_realization'])
  assert line(item['body'],candidate,dispatch,'failed')
  row=next(r for r in expected['entries'] if r.get('candidate_id')==candidate.candidate_id)
  assert row['dispatch_id']==dispatch.dispatch_id and row['system_reason']==dispatch.system_reason
  assert archived.execution_realization['work_records']==expected


@pytest.mark.parametrize('role',['planner','supervisor'])
def test_actual_provider_boundary_receives_exact_feedback_once(campaign,target_campaign,monkeypatch,tmp_path,role):
 from unittest.mock import MagicMock
 from trex.tests.fixtures.role_dialogue import reply
 from trex.llm.decision_sharing import expand
 adapter,evidence,candidate,dispatch=prepare(campaign,target_campaign)
 expected=failure_summary(evidence.execution_realization)
 client=MagicMock()
 def respond(messages,**kwargs):
  shown=json.loads(messages[0]['content']);shown=expand(shown)
  assert 'execution_realization' not in shown['evidence']
  assert shown['evidence']['execution_failure_summary']==expected and line(shown,candidate,dispatch,'failed')
  assert 'dispatch_realization' not in shown['evidence']
  value={'abstain':True,'confidence':.7,'rationale':'Offline no-result dispatch feedback fixture.'}
  if role=='planner':value=planner_reply(**value)
  else:value.update(candidate_decisions=[],actions=[],mode_mixture={'exploit':0,'rescue':0,'explore':1})
  if 'reference_transport' in shown:value['reference_view_id']=shown['reference_transport']['reference_view_id']
  return reply(value)
 client.chat.side_effect=respond
 module=planner if role=='planner' else supervisor
 monkeypatch.setenv('TREX_LLM_AUDIT_DIR',str(tmp_path/'feedback-input'))
 monkeypatch.setattr(module,'create_client',lambda *a,**k:client)
 output=planner.call_planner(evidence,[],[],tick_id_int=2) if role=='planner' else supervisor.call_supervisor(evidence,[],[])
 assert output.valid,output.fail_reason
 assert client.chat.call_count==1


def test_single_use_source_iterators_do_not_lose_execution_or_config_facts(campaign,target_campaign):
 adapter,evidence=campaign;target_campaign(adapter.target.target_id)
 candidate,launch,dispatch=add(adapter)
 evidence=runtime.project_evidence(adapter,evidence,actions=iter([candidate]),dispatch_records=iter([dispatch]),launch_records=iter([launch]),classified_results=iter([]),slots=2)
 for role,body,history,source in both(adapter,evidence):
  row=next(r for r in history['entries'] if r.get('candidate_id')==candidate.candidate_id);assert row['candidate_id']==candidate.candidate_id
  assert row['dispatch_id']==dispatch.dispatch_id and row['system_reason']==dispatch.system_reason
  assert line(body,candidate,dispatch,'failed')
