"""Selected goal observations replace pooled summaries; no native/provider qualification."""
from trex.tests.fixtures.archive_views import append_all
from copy import deepcopy
from dataclasses import replace,fields
from pathlib import Path
from functools import partial
import hashlib,json,os
from unittest.mock import MagicMock
import pytest
from trex import target_diagnostics as td,planner,supervisor
from trex.execution import campaign_runtime as runtime
from trex.identity import RecordRef,digest
from trex.schemas import EvidenceSummary,ResultRecord,to_jsonable
from trex.tests.fixtures.campaign_control import campaign,bridge
from trex.tests.fixtures.route_snapshot_consistency import _record_settled_parent_route
from trex.tests.fixtures.lookup_dialogue import reply
from trex.tests.fixtures.reference_transport_runtime import wire_reply
from trex.tests.fixtures.unified_target_delivery import _force_stage
from trex.reference_transport import PROFILE
from trex.tests.fixtures.planner_reply import planner_reply

@pytest.fixture
def observed(campaign,monkeypatch,tmp_path):
 adapter,candidate,_=_record_settled_parent_route(campaign)
 adapter.config['campaign']['context_profile']='shared_evidence'
 context_path=tmp_path/'goals.json';sequence='A'
 context={'schema':'trex.target-context','target':{'sequence':sequence,'sequence_sha256':hashlib.sha256(sequence.encode()).hexdigest(),'residue_start':1},'sources':{},'claims':[],
  'objectives':{'allocation':{'profile':'su_per_worker_gpu_hour'},'secondary_goals':[{'id':'operator_endpoint','description':'Compare configured conditions and constructs.'}]},
  'diagnostics':{'enabled_groups':['ph_geometry','mouse_conservation'],'mouse_sequence':'A','mouse_sequence_sha256':hashlib.sha256(b'A').hexdigest()}}
 context_path.write_text(json.dumps(context));context_sha=td.sha256(context_path)
 monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE','structural_campaign');monkeypatch.setenv('TREX_TARGET_CONTEXT',str(context_path));monkeypatch.setenv('TREX_TARGET_CONTEXT_SHA256',context_sha);monkeypatch.setenv('TREX_TARGET_CONTEXT_TARGET_ID',adapter.target.target_id)
 directory=tmp_path/'diagnostics';directory.mkdir();monkeypatch.setenv('TREX_TARGET_DIAGNOSTICS_DIR',str(directory))
 raw=list(adapter.archive.iter_records(ResultRecord));paths={}
 for i,record in enumerate(raw):
  path=td._path(record,context_sha,directory);paths[record.result_id]=path
  report={'schema':td.PROTOCOL['schema'],'parent_result_id':record.result_id,'target_id':record.target_id,'target_context_sha256':context_sha,'input_structure_sha256':td.sha256(record.artifacts['pdb_path']),
   'protocol_sha256':digest(td.PROTOCOL),'pose_source':record.method_family,'status':'computed','metrics':{'binder_interface_his_count':i+2,'human_mouse_interface_identity':.75},'detail':{}}
  path.write_text(json.dumps(report));path.with_suffix('.propka.json').write_text(json.dumps({'base_report_sha256':td.sha256(path),'input_structure_sha256':report['input_structure_sha256'],'status':'computed','example_energy':1.25,'groups':[{'position':1,'pka':6.2}]}))
 evidence=replace(campaign[1],task_context={})
 return adapter,evidence,raw,paths,context_path


def prepare(observed,**options):
 adapter,evidence,records,*_=observed
 return runtime.project_evidence(adapter,evidence,classified_results=records,slots=1,**options)


def goals_from(context,evidence):
 parent_views=[v for p in evidence.execution_realization['work_records']['parents'].values() for v in p.get('advisory',[]) if v.get('kind')=='goal_diagnostics']
 result_views=[v for row in context['input_rows'] for v in row.get('advisory',[]) if v.get('kind')=='goal_diagnostics']
 return parent_views+result_views


def test_retired_fields_are_gone_and_parent_values_are_single_owned(observed,monkeypatch):
 adapter,evidence,records,paths,_=observed;raw=deepcopy([to_jsonable(r) for r in records]);calls=[];reader=td.read_report
 def counted(record,*a,**kw):calls.append(record.result_id);return reader(record,*a,**kw)
 monkeypatch.setattr(td,'read_report',counted)
 evidence=prepare(observed);context=evidence.task_context;views=goals_from(context,evidence)
 assert views and len(calls)==len(set(calls))
 assert not {'objective_diagnostics','target_diagnostics'} & {f.name for f in fields(EvidenceSummary)}
 assert 'objective_diagnostics' not in json.dumps(to_jsonable(evidence))
 assert [to_jsonable(r) for r in adapter.archive.iter_records(ResultRecord)]==raw
 parents=evidence.execution_realization['work_records']['parents'];assert parents
 parent_refs={digest(p['ref']) for p in parents.values() if p.get('advisory')}
 assert parent_refs
 assert all(not any(v.get('kind')=='goal_diagnostics' for v in row.get('advisory',[])) for row in context['input_rows'] if digest(row['ref']) in parent_refs)
 for view in views:
  ref=view['detail_ref'];expanded,=runtime.resolve_context_refs(adapter,context,[ref]);body=expanded['row']
  assert digest(body)==ref['row_sha256'] and body['result_ref']['local_id'] in paths
  assert body['metrics']==view['metrics'] and body['propka']['groups']==[{'position':1,'pka':6.2}]
  assert 'groups' not in view['propka'] and body['propka_artifact_sha256']
 # Exactly one snapshot write per projection, with every receipt in that snapshot.
 assert list((adapter.archive.root/'evidence_snapshots').glob(context['snapshot_id']+'.json'))


@pytest.mark.parametrize('mode',['suonly','inactive','mouse'])
def test_goal_scope_controls_reads_and_values(observed,monkeypatch,mode):
 _,_,_,paths,ctxpath=observed;context=json.loads(ctxpath.read_text())
 if mode=='suonly':context['objectives']['secondary_goals']=[]
 elif mode=='inactive':context['diagnostics']['enabled_groups']=[]
 else:context['diagnostics']['enabled_groups']=['mouse_conservation']
 ctxpath.write_text(json.dumps(context));context_sha=td.sha256(ctxpath);monkeypatch.setenv('TREX_TARGET_CONTEXT_SHA256',context_sha)
 # Preserve valid report bindings while testing a different authored goal selection.
 for path in paths.values():
  report=json.loads(path.read_text());report['target_context_sha256']=context_sha
  newpath=td._path(next(r for r in observed[2] if r.result_id==report['parent_result_id']),context_sha,path.parent)
  newpath.write_text(json.dumps(report));newpath.with_suffix('.propka.json').write_text('{invalid unselected pH data')
 reader=td.read_report
 def checked(record,*a,**kw):
  assert mode=='mouse';assert kw.get('include_propka') is False
  return reader(record,*a,**kw)
 monkeypatch.setattr(td,'read_report',checked)
 evidence=prepare(observed);views=goals_from(evidence.task_context,evidence)
 if mode=='mouse':
  assert views
  for view in views:assert view['metrics']=={'human_mouse_interface_identity':.75} and 'propka' not in view
 else:assert views==[]


@pytest.mark.parametrize('damage',['missing','changed_pose','corrupt_sidecar'])
def test_failed_observations_are_not_zero_and_do_not_block_projection(observed,damage):
 _,_,records,paths,_=observed
 for record in records:
  path=paths[record.result_id]
  if damage=='missing':path.unlink()
  elif damage=='changed_pose':Path(record.artifacts['pdb_path']).write_text('changed synthetic pose')
  else:path.with_suffix('.propka.json').write_text('{bad')
 evidence=prepare(observed);views=goals_from(evidence.task_context,evidence)
 assert views and all(v['status']=='unavailable' and 'metrics' not in v and v['failure_reason'] for v in views)


@pytest.mark.parametrize('role',['planner','supervisor'])
@pytest.mark.parametrize('transport',['full_refs',PROFILE])
@pytest.mark.parametrize('packing',['full','emergency'])
def test_role_page_lookup_and_packing_reuse_frozen_observation(observed,monkeypatch,role,transport,packing):
 adapter,*_=observed;evidence=prepare(observed);context=evidence.task_context
 context['reference_profile']=transport;context['context_sha256']=digest({k:v for k,v in context.items() if k!='context_sha256'})
 evidence=replace(evidence,task_context=context);views=goals_from(context,evidence);assert views
 ref=views[0]['detail_ref'];request={'ref':ref,'field':['propka','groups'],'offset':0,'limit':16}
 original=runtime.resolve_context_refs(adapter,context,[ref])[0]
 # Later sidecar changes do not rewrite this captured observation.
 for path in observed[3].values():path.with_suffix('.propka.json').write_text('{later replacement')
 assert runtime.resolve_context_refs(adapter,context,[ref])[0]==original
 module=planner if role=='planner' else supervisor;_force_stage(monkeypatch,module,role,packing)
 client=MagicMock();seen=[]
 def provider(messages,**kwargs):
  body=json.loads(messages[0]['content']);seen.append(body)
  assert 'objective_diagnostics' not in json.dumps(body) and 'target_diagnostics' not in body['evidence']
  assert 'axis_stats' not in body['evidence']
  if len(seen)==1:obj={'snapshot_id':context['snapshot_id'],'needs_context_pages':[request],'rationale':'Read the captured per-result pKa groups.'}
  else:
   assert body['context_pages'][0]['data']==[{'position':1,'pka':6.2}]
   obj=planner_reply(rationale='Use the recorded observation.') if role=='planner' else {'abstain':True,'mode_mixture':{},'candidate_decisions':[],'actions':[],'rationale':'Use the recorded observation.'}
  return wire_reply(obj,messages,context,role) if transport==PROFILE else reply(obj)
 client.chat.side_effect=provider;monkeypatch.setattr(module,'create_client',lambda *a,**kw:client)
 resolver=partial(runtime.resolve_context_refs,adapter,context)
 out=module.call_planner(evidence,[],[],tick_id_int=1,context_resolver=resolver) if role=='planner' else module.call_supervisor(evidence,[],[],context_resolver=resolver)
 assert out.valid and (len(out.cards)==1 if role=='planner' else out.abstain) and client.chat.call_count==2,out.fail_reason
 assert out.usage['evidence_exposure']['inventory_valid']


def rewrite_report(path,changes):
 report=json.loads(path.read_text());report.update(changes);path.write_text(json.dumps(report))
 sidecar=path.with_suffix('.propka.json');body=json.loads(sidecar.read_text());body['base_report_sha256']=td.sha256(path);sidecar.write_text(json.dumps(body))


def test_zero_unknown_and_protocol_identity_remain_per_result(observed):
 for i,path in enumerate(observed[3].values()):
  rewrite_report(path,{'metrics':{'binder_interface_his_count':0,'human_mouse_interface_identity':None},'protocol_sha256':digest({'protocol':i})})
 evidence=prepare(observed);views=goals_from(evidence.task_context,evidence)
 assert views and all(v['status']=='computed' and v['metrics']=={'binder_interface_his_count':0,'human_mouse_interface_identity':None} for v in views)
 assert len({v['protocol_sha256'] for v in views})==len(views)


def test_more_than_192_results_read_only_existing_selected_union(observed,monkeypatch):
 from trex.decision_context import prompt_view
 adapter,evidence,records,paths,ctxpath=observed
 extra=[replace(records[0],result_id=f'bulk-{i}',parent_ids=[]) for i in range(220)]
 append_all(adapter.archive, extra);all_records=records+extra;calls=[];reader=td.read_report
 def counted(record,*a,**kw):calls.append(record.result_id);return reader(record,*a,**kw)
 monkeypatch.setattr(td,'read_report',counted)
 evidence=runtime.project_evidence(adapter,evidence,classified_results=all_records,slots=1)
 expected={r['ref']['local_id'] for r in prompt_view(evidence.task_context)['input_rows']}
 expected.update(p['ref']['local_id'] for p in evidence.execution_realization['work_records']['parents'].values() if p['status']=='recorded')
 assert set(calls)==expected and len(calls)==len(set(calls))
 assert len(calls)<len(all_records)


def test_reopen_refresh_and_unselected_receipts_preserve_original_snapshot(observed):
 from trex.execution.control_actions import refreshed_context
 from trex.execution.tranche_controller import TrancheController
 from trex.archive import Archive
 adapter,*_=observed;evidence=prepare(observed);context=deepcopy(evidence.task_context)
 view=goals_from(context,evidence)[0];ref=view['detail_ref'];old=runtime.resolve_context_refs(adapter,context,[ref])
 archive=Archive(adapter.archive.root);frozen_config=(adapter.archive.root/'tranche_controller_config.json').read_bytes()
 reopened=TrancheController(archive,target=adapter.target,target_pdb=adapter.target_pdb,config=json.loads(frozen_config))
 assert (adapter.archive.root/'tranche_controller_config.json').read_bytes()==frozen_config
 assert runtime.resolve_context_refs(reopened,context,[ref])==old
 refreshed=refreshed_context(reopened,evidence,classified_results=observed[2])
 assert goals_from(refreshed.task_context,refreshed)
 assert runtime.resolve_context_refs(reopened,context,[ref])==old
 assert refreshed.task_context['context_sha256']==digest({k:v for k,v in refreshed.task_context.items() if k!='context_sha256'})


def test_receipt_lookup_restores_same_goal_values_for_dependency_reader(observed):
 from trex.decision_dependencies import _receipt_advisory
 adapter,*_=observed;evidence=prepare(observed)
 for view in goals_from(evidence.task_context,evidence):
  expanded,=runtime.resolve_context_refs(adapter,evidence.task_context,[view['detail_ref']])
  assert _receipt_advisory(expanded['ref'],expanded['row'])==view


@pytest.mark.parametrize('damage',['metrics_not_object','non_finite','wrong_protocol'])
def test_malformed_goal_report_is_unavailable_not_a_campaign_veto(observed,damage):
 for path in observed[3].values():
  change=({'metrics':None} if damage=='metrics_not_object' else
          {'metrics':{'binder_interface_his_count':float('nan')}} if damage=='non_finite' else
          {'protocol_sha256':None})
  rewrite_report(path,change)
 evidence=prepare(observed);views=goals_from(evidence.task_context,evidence)
 assert views and all(v['status']=='unavailable' and 'metrics' not in v and 'ValueError' in v['failure_reason'] for v in views)
