"""Exact, goal-scoped diagnostic artifact pages; no native or provider claims."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import hashlib,json,uuid
import pytest
from trex import target_diagnostics as td
from trex.evidence_pages import verify_page
from trex.execution import campaign_runtime as runtime
from trex.identity import RecordRef,EvidenceSnapshot,digest,ContextIntegrityError
from trex.schemas import ResultRecord,to_jsonable
from trex.reference_transport import AliasDialogue,restore,PROFILE
from trex.tests.fixtures.target_diagnostics_multichain import _context,_complex
from trex.tests.fixtures.planner_reply import planner_reply

@pytest.fixture
def bound(tmp_path,monkeypatch):
 monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE','structural_campaign')
 _context(tmp_path)
 context_path=tmp_path/'context.json';context_sha=hashlib.sha256(context_path.read_bytes()).hexdigest()
 monkeypatch.setenv('TREX_TARGET_CONTEXT',str(context_path));monkeypatch.setenv('TREX_TARGET_CONTEXT_SHA256',context_sha);monkeypatch.setenv('TREX_TARGET_CONTEXT_TARGET_ID','T')
 pdb=_complex(tmp_path/'pose.pdb');path=tmp_path/'diagnostics.json'
 report={'schema':td.PROTOCOL['schema'],'parent_result_id':'R17','target_id':'T','target_context_sha256':context_sha,'input_structure_sha256':td.sha256(pdb),'protocol_sha256':digest(td.PROTOCOL),'pose_source':'complexa_beam','status':'computed','metrics':{'binder_interface_his_count':2,'human_mouse_interface_identity':.75}}
 path.write_text(json.dumps(report));record=ResultRecord('R17',[],'T','complexa_beam',{},.1,'ok',artifacts={'pdb_path':str(pdb),'target_diagnostics':str(path),'target_diagnostics_sha256':td.sha256(path)})
 origin=str(uuid.uuid4());row=to_jsonable(record);ref=RecordRef(origin,'result','R17',digest(row));snapshot=EvidenceSnapshot([(ref,row)])
 directory=tmp_path/'archive/evidence_snapshots';directory.mkdir(parents=True)
 saved=directory/(snapshot.snapshot_id+'.json');saved.write_text(json.dumps({'schema':'trex.evidence-snapshot','snapshot_id':snapshot.snapshot_id,'entries':[{'ref':ref.to_dict(),'row':row}]}))
 context={'archive_id':origin,'snapshot_id':snapshot.snapshot_id};context['context_sha256']=digest(context)
 adapter=SimpleNamespace(origin=origin,archive=SimpleNamespace(root=directory.parent))
 return SimpleNamespace(adapter=adapter,context=context,ref=ref.to_dict(),record=record,report=report,path=path,pdb=pdb,saved=saved)


def test_ordinary_result_and_artifact_pages_still_return_metadata_only(bound,monkeypatch):
 def deny(*args,**kwargs):pytest.fail('Current lookup dereferenced a diagnostic artifact')
 monkeypatch.setattr(td,'read_report',deny)
 expanded,=runtime.resolve_context_refs(bound.adapter,bound.context,[bound.ref])
 assert expanded['row']==to_jsonable(bound.record)
 request={'ref':bound.ref,'field':['artifacts','target_diagnostics'],'offset':0,'limit':1}
 page,=runtime.resolve_context_refs(bound.adapter,bound.context,[request]);verify_page(page,bound.context['snapshot_id'],request)
 assert page['data']==str(bound.path) and 'binder_interface_his_count' not in json.dumps(expanded)

@pytest.mark.parametrize('kind',['ref','context','snapshot'])
def test_existing_lookup_rejects_identity_mismatch(bound,kind):
 ref=dict(bound.ref);context=dict(bound.context)
 if kind=='ref':ref['row_sha256']='f'*64
 elif kind=='context':context['archive_id']=str(uuid.uuid4())
 else:
  data=json.loads(bound.saved.read_text());data['entries'][0]['row']['metrics']={'unexpected':1};bound.saved.write_text(json.dumps(data))
 with pytest.raises(ValueError):runtime.resolve_context_refs(bound.adapter,context,[ref])

@pytest.mark.parametrize('kind',['artifact','parent','target','pose','context','sidecar'])
def test_current_report_reader_checks_known_bindings(bound,kind):
 assert td.read_report(bound.record)['metrics']==bound.report['metrics']
 record=bound.record;report=dict(bound.report)
 if kind=='artifact':bound.path.write_text(bound.path.read_text()+' ')
 elif kind=='pose':bound.pdb.write_text(bound.pdb.read_text()+'\n')
 elif kind=='sidecar':bound.path.with_suffix('.propka.json').write_text(json.dumps({'base_report_sha256':'f'*64,'input_structure_sha256':report['input_structure_sha256']}))
 else:
  key={'parent':'parent_result_id','target':'target_id','context':'target_context_sha256'}[kind];report[key]='OTHER' if kind!='context' else 'f'*64
  bound.path.write_text(json.dumps(report));record=replace(record,artifacts={**record.artifacts,'target_diagnostics_sha256':td.sha256(bound.path)})
 with pytest.raises(ValueError):td.read_report(record)


def test_current_reader_missing_report_is_absent_not_zero(bound):
 bound.path.unlink();assert td.read_report(bound.record) is None


def test_current_reader_permits_no_recorded_hash(bound):
 record=replace(bound.record,artifacts={k:v for k,v in bound.record.artifacts.items() if k!='target_diagnostics_sha256'})
 assert td.read_report(record)['metrics']==bound.report['metrics']


def test_current_reader_can_be_used_without_active_target_context(bound,monkeypatch):
 monkeypatch.setattr(td,'active_context',lambda *a:None)
 assert td.read_report(bound.record)['metrics']==bound.report['metrics']


def test_reader_hashes_and_parses_the_same_captured_bytes(bound,monkeypatch):
 original=Path.read_bytes; reads=[]
 def racing_read(path):
  raw=original(path)
  if path==bound.path:
   reads.append(path)
   updated={**bound.report,'metrics':{'binder_interface_his_count':99}}
   bound.path.write_text(json.dumps(updated))
  return raw
 monkeypatch.setattr(Path,'read_bytes',racing_read)
 report=td.read_report(bound.record)
 assert len(reads)==1 and report['metrics']['binder_interface_his_count']==2
 assert report['artifact_sha256']==bound.record.artifacts['target_diagnostics_sha256']
 with pytest.raises(ValueError,match='artifact changed'):td.read_report(bound.record)


def test_current_reader_adds_later_sidecar_without_result_revision(bound):
 before=td.read_report(bound.record);row_hash=digest(to_jsonable(bound.record))
 assert 'propka' not in before
 bound.path.with_suffix('.propka.json').write_text(json.dumps({'base_report_sha256':bound.record.artifacts['target_diagnostics_sha256'],'input_structure_sha256':bound.report['input_structure_sha256'],'status':'computed','example_energy':1.25}))
 after=td.read_report(bound.record)
 assert after['metrics']==before['metrics'] and after['propka']['example_energy']==1.25
 assert digest(to_jsonable(bound.record))==row_hash and after['artifact_sha256']==before['artifact_sha256']

@pytest.mark.parametrize('role',['planner','supervisor'])
def test_existing_alias_grammar_restores_exact_nested_artifact_request(bound,role):
 context={'snapshot_id':bound.context['snapshot_id'],'reference_profile':PROFILE,'detail_refs':[bound.ref]}
 body={'task_context':{'input_rows':[{'ref':bound.ref,'metrics':{}}]}}
 dialogue=AliasDialogue(context,role,call_id='diagnostic-audit')
 wire=dialogue.encode({'system':'Read-only audit','payload':json.dumps(body),'validation_payload':json.dumps(body)})
 receipt=wire['reference_transport'];alias=dialogue.by_ref[digest(bound.ref)]
 request={'ref':alias,'field':['artifacts','target_diagnostics','metrics','binder_interface_his_count'],'offset':0,'limit':1}
 raw,audit=restore({'reference_view_id':receipt['reference_view_id'],'needs_context_pages':[request],'rationale':'Read only the recorded count.'},receipt,role=role)
 assert audit['rejections']==[] and raw['needs_context_pages'][0]=={**request,'ref':bound.ref}


def freeze(bound,record):
 row=to_jsonable(record);ref=RecordRef(bound.adapter.origin,'result',record.result_id,digest(row))
 snapshot=EvidenceSnapshot([(ref,row)])
 saved=bound.adapter.archive.root/'evidence_snapshots'/(snapshot.snapshot_id+'.json')
 saved.write_text(json.dumps({'schema':'trex.evidence-snapshot','snapshot_id':snapshot.snapshot_id,'entries':[{'ref':ref.to_dict(),'row':row}]}))
 context={'archive_id':bound.adapter.origin,'snapshot_id':snapshot.snapshot_id};context['context_sha256']=digest(context)
 bound.record=record;bound.ref=ref.to_dict();bound.context=context;bound.saved=saved


def request(bound,key=None,offset=0,limit=1):
 field=['artifacts','target_diagnostics','metrics']
 if key is not None:field.append(key)
 return {'ref':bound.ref,'field':field,'offset':offset,'limit':limit}


def test_scalar_and_object_pages_are_exact_and_keep_raw_identity(bound):
 before=bound.saved.read_bytes();row=to_jsonable(bound.record)
 req=request(bound,'binder_interface_his_count')
 page,=runtime.resolve_context_refs(bound.adapter,bound.context,[req])
 verify_page(page,bound.context['snapshot_id'],req)
 assert page['data']==2 and page['artifact_sha256']==bound.record.artifacts['target_diagnostics_sha256']
 assert page['request']['ref']==bound.ref and not page['complete_record']
 whole,=runtime.resolve_context_refs(bound.adapter,bound.context,[request(bound,limit=16)])
 assert whole['data']==bound.report['metrics']
 assert bound.saved.read_bytes()==before and to_jsonable(bound.record)==row
 full,=runtime.resolve_context_refs(bound.adapter,bound.context,[bound.ref]);assert full['row']==row


@pytest.mark.parametrize('groups',[[],['ph_geometry'],['mouse_conservation']])
def test_active_groups_control_values_and_inactive_lookup_does_not_read(bound,monkeypatch,groups):
 from trex.campaign_objective import diagnostic_groups
 context,_=td.active_context('T');context['diagnostics']['enabled_groups']=groups
 monkeypatch.setattr(td,'active_context',lambda *a:(context,bound.report['target_context_sha256']))
 from trex import target_context
 monkeypatch.setattr(target_context,'active_context',td.active_context)
 if not groups:
  monkeypatch.setattr(td,'read_report',lambda *a,**kw:pytest.fail('inactive diagnostics read a report'))
  with pytest.raises(ValueError,match='no diagnostic group selected'):runtime.resolve_context_refs(bound.adapter,bound.context,[request(bound)])
 else:
  page,=runtime.resolve_context_refs(bound.adapter,bound.context,[request(bound,limit=16)])
  assert page['data']==td.selected_metrics(bound.report['metrics'],diagnostic_groups(context))
  excluded='human_mouse_interface_identity' if groups==['ph_geometry'] else 'binder_interface_his_count'
  with pytest.raises(ValueError,match='field is absent'):runtime.resolve_context_refs(bound.adapter,bound.context,[request(bound,excluded)])


@pytest.mark.parametrize('damage',['missing_path','missing_hash','missing_file','changed_bytes','wrong_parent','failed','no_metrics','pose','context'])
def test_unavailable_or_unbound_report_is_not_returned_as_zero(bound,damage):
 record=bound.record;report=dict(bound.report)
 if damage=='missing_path':record=replace(record,artifacts={k:v for k,v in record.artifacts.items() if k!='target_diagnostics'})
 elif damage=='missing_hash':record=replace(record,artifacts={k:v for k,v in record.artifacts.items() if k!='target_diagnostics_sha256'})
 elif damage=='missing_file':bound.path.unlink()
 elif damage=='changed_bytes':bound.path.write_text(bound.path.read_text()+' ')
 elif damage=='pose':bound.pdb.write_text(bound.pdb.read_text()+'\n')
 else:
  if damage=='wrong_parent':report['parent_result_id']='another_result'
  elif damage=='failed':report['status']='failed'
  elif damage=='no_metrics':report['metrics']=None
  else:report['target_context_sha256']='f'*64
  bound.path.write_text(json.dumps(report));record=replace(record,artifacts={**record.artifacts,'target_diagnostics_sha256':td.sha256(bound.path)})
 freeze(bound,record)
 with pytest.raises((ValueError,OSError,KeyError,TypeError)):runtime.resolve_context_refs(bound.adapter,bound.context,[request(bound,'binder_interface_his_count')])
 raw,=runtime.resolve_context_refs(bound.adapter,bound.context,[bound.ref]);assert raw['row']==to_jsonable(record)


def test_base_page_ignores_later_corrupt_sidecar_and_default_reader_still_checks_it(bound):
 bound.path.with_suffix('.propka.json').write_text('{corrupt later overlay')
 page,=runtime.resolve_context_refs(bound.adapter,bound.context,[request(bound,'binder_interface_his_count')])
 assert page['data']==2 and 'propka' not in json.dumps(page)
 with pytest.raises(ValueError):td.read_report(bound.record)


def test_dictionary_paging_and_zero_null_use_existing_format(bound):
 metrics={f'common_metric_{i:02}':i for i in range(25)};metrics.update(zero=0,unknown=None)
 bound.path.write_text(json.dumps({**bound.report,'metrics':metrics}))
 freeze(bound,replace(bound.record,artifacts={**bound.record.artifacts,'target_diagnostics_sha256':td.sha256(bound.path)}))
 first,second=runtime.resolve_context_refs(bound.adapter,bound.context,[request(bound,offset=0,limit=16),request(bound,offset=16,limit=16)])
 assert first['total_items']==second['total_items']==27 and first['next_offset']==16 and second['next_offset'] is None
 assert {**first['data'],**second['data']}==metrics
 for key,expected in [('zero',0),('unknown',None)]:
  req=request(bound,key);page,=runtime.resolve_context_refs(bound.adapter,bound.context,[req]);verify_page(page,bound.context['snapshot_id'],req)
  assert page['data']==expected


def test_artifact_page_cannot_be_rebound_to_other_result_revision(bound):
 from trex.evidence_pages import project_page
 report=td.read_report(bound.record,include_propka=False);report['artifact_sha256']='f'*64
 with pytest.raises(ValueError,match='not bound'):project_page(bound.context['snapshot_id'],request(bound),to_jsonable(bound.record),diagnostic_report=report)


from trex.tests.fixtures.campaign_control import campaign,bridge

@pytest.mark.parametrize('bridge',['canonical_af2_binder_aligned'],indirect=True)
@pytest.mark.parametrize('role',['planner','supervisor'])
@pytest.mark.parametrize('transport',['full_refs',PROFILE])
@pytest.mark.parametrize('packing',['full','emergency'])
def test_real_role_lookup_reaches_next_input_and_shared_role(campaign,monkeypatch,role,transport,packing):
 from functools import partial
 from unittest.mock import MagicMock
 import os
 from trex import planner,supervisor
 from trex.context_profiles import SHARED_EVIDENCE
 from trex.tests.fixtures.lookup_dialogue import reply
 from trex.tests.fixtures.reference_transport_runtime import wire_reply
 from trex.tests.fixtures.unified_target_delivery import _force_stage
 from trex.llm.lookup_dialogue import _shared_facts
 adapter,evidence=campaign
 ctxpath=Path(os.environ['TREX_TARGET_CONTEXT']);data=json.loads(ctxpath.read_text())
 data['objectives']['secondary_goals']=[{'id':'operator_endpoint','description':'Inspect geometric diagnostics.'}]
 data['diagnostics']={'enabled_groups':['ph_geometry']}
 ctxpath.write_text(json.dumps(data));ctxsha=td.sha256(ctxpath);monkeypatch.setenv('TREX_TARGET_CONTEXT_SHA256',ctxsha)
 parent=next(adapter.archive.iter_records(ResultRecord));path=ctxpath.parent/'attached.json'
 report={'schema':td.PROTOCOL['schema'],'parent_result_id':'report-source','target_id':parent.target_id,'target_context_sha256':ctxsha,'input_structure_sha256':td.sha256(parent.artifacts['pdb_path']),'protocol_sha256':digest(td.PROTOCOL),'status':'computed','metrics':{'binder_interface_his_count':2,'human_mouse_interface_identity':.75}}
 path.write_text(json.dumps(report));record=replace(parent,result_id='report-source',artifacts={**parent.artifacts,'target_diagnostics':str(path),'target_diagnostics_sha256':td.sha256(path)})
 adapter.archive.append(record);adapter.config['campaign']['context_profile']=SHARED_EVIDENCE
 context=runtime.project(adapter,evidence,slots=2);context['reference_profile']=transport
 context['context_sha256']=digest({k:v for k,v in context.items() if k!='context_sha256'})
 evidence=replace(evidence,task_context=context);ref=next(r for r in context['detail_refs'] if r['kind']=='result' and r['local_id']==record.result_id)
 frozen=(adapter.archive.root/'evidence_snapshots'/(context['snapshot_id']+'.json')).read_bytes()
 req={'ref':ref,'field':['artifacts','target_diagnostics','metrics','binder_interface_his_count'],'offset':0,'limit':1}
 module=planner if role=='planner' else supervisor;_force_stage(monkeypatch,module,role,packing)
 client=MagicMock();received=[]
 def provider(messages,**kwargs):
  body=json.loads(messages[0]['content']);received.append(body)
  if len(received)==1:obj={'snapshot_id':context['snapshot_id'],'needs_context_pages':[req],'rationale':'Read the exact recorded diagnostic.'}
  else:
   assert body['context_pages'][0]['data']==2
   assert 'human_mouse_interface_identity' not in json.dumps(body['context_pages'])
   obj=planner_reply(rationale='The requested recorded count is 2.') if role=='planner' else {'abstain':True,'mode_mixture':{},'candidate_decisions':[],'actions':[],'rationale':'The requested recorded count is 2.'}
  return wire_reply(obj,messages,context,role) if transport==PROFILE else reply(obj)
 client.chat.side_effect=provider;monkeypatch.setattr(module,'create_client',lambda *a,**kw:client)
 resolver=partial(runtime.resolve_context_refs,adapter,context)
 shared={}
 out=module.call_planner(evidence,[],[],tick_id_int=1,context_resolver=resolver,shared_context=shared) if role=='planner' else module.call_supervisor(evidence,[],[],context_resolver=resolver,shared_context=shared)
 assert out.valid and (len(out.cards)==1 if role=='planner' else out.abstain) and client.chat.call_count==2,out.fail_reason
 assert out.usage['evidence_exposure']['inventory_valid']
 assert (adapter.archive.root/'evidence_snapshots'/(context['snapshot_id']+'.json')).read_bytes()==frozen
 # Standard verified pages also survive the existing inter-role shared-facts path.
 page,=resolver([req]);assert shared['facts']['context_pages']==[page]
 shared_body=_shared_facts(shared,context,{'task_context':context})
 assert shared_body['context_pages']==[page];verify_page(page,context['snapshot_id'],req)
 from trex.evidence_refs import normalize_input_references
 _,audit,errors=normalize_input_references({'evidence_refs':[ref,'context_pages[0].data']},json.dumps(shared_body),{RecordRef(**ref).key})
 assert not errors,(audit,errors)

 # The other real role receives the verified shared page without requesting it again.
 other='supervisor' if role=='planner' else 'planner';other_module=supervisor if role=='planner' else planner
 _force_stage(monkeypatch,other_module,other,packing);next_client=MagicMock()
 def consume(messages,**kwargs):
  body=json.loads(messages[0]['content']);assert body['context_pages'][0]['data']==2
  obj=planner_reply(rationale='Use the shared recorded value.') if other=='planner' else {'abstain':True,'mode_mixture':{},'candidate_decisions':[],'actions':[],'rationale':'Use the shared recorded value.'}
  return wire_reply(obj,messages,context,other) if transport==PROFILE else reply(obj)
 next_client.chat.side_effect=consume;monkeypatch.setattr(other_module,'create_client',lambda *a,**kw:next_client)
 next_out=other_module.call_planner(evidence,[],[],tick_id_int=1,context_resolver=resolver,shared_context=shared) if other=='planner' else other_module.call_supervisor(evidence,[],[],context_resolver=resolver,shared_context=shared)
 assert next_out.valid and (len(next_out.cards)==1 if other=='planner' else next_out.abstain) and next_client.chat.call_count==1,next_out.fail_reason


@pytest.mark.parametrize('mode',['suonly','no_active_context'])
def test_lookup_does_not_read_diagnostics_without_active_goal_context(bound,monkeypatch,mode):
 from trex import target_context
 context,sha=td.active_context('T')
 if mode=='suonly':context['objectives']['secondary_goals']=[]
 monkeypatch.setattr(target_context,'active_context',lambda *a:None if mode=='no_active_context' else (context,sha))
 monkeypatch.setattr(td,'read_report',lambda *a,**kw:pytest.fail('inactive goal requested a report read'))
 with pytest.raises(ValueError,match='no diagnostic group selected'):runtime.resolve_context_refs(bound.adapter,bound.context,[request(bound)])


def test_artifact_page_does_not_supply_canonical_metric_authority(bound):
 from trex.decision_dependencies import _visible_rows
 page,=runtime.resolve_context_refs(bound.adapter,bound.context,[request(bound,'binder_interface_his_count')])
 assert list(_visible_rows({'task_context':{'snapshot_id':bound.context['snapshot_id']},'context_pages':[page]}))==[]
