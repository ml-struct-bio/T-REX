"""Exact, bound diagnostic report reads; no native or provider claims."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import hashlib,json,uuid
import pytest
from trex import target_diagnostics as td
from trex.identity import RecordRef,EvidenceSnapshot,digest
from trex.schemas import ResultRecord,to_jsonable
from trex.tests.fixtures.target_diagnostics_multichain import _context,_complex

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
