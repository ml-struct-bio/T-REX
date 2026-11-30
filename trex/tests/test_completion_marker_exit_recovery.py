"""Exact worker completion codes fill missing restart outcomes; no molecular execution."""
import json
from unittest.mock import Mock
import pytest
from trex import controller
from trex.identity import atomic_json
from trex.execution.resource_watch import marker_path
from trex.execution.worker_accounting import launch_key
from trex.execution.worker_receipts import observe_worker
from trex.schemas import DispatchRecord,ResultRecord
from trex.tests.fixtures.tranche_controller import bridge
from trex.tests.fixtures.controller_integration_failure_reproductions import slot_at
from trex.tests.fixtures import fake_generator_plugin

ABSENT=object()
MISSING_CODE=object()

def prepared(bridge,tmp_path,monkeypatch,*,receipt_code=None,marker_code=0,with_final=True):
 adapter,candidate,pdb=bridge
 adapter.adaptive=True
 archive=adapter.archive
 archive._sequence_tranche_controller=adapter
 adapter.ledger.dispatch_generation(candidate.candidate_id,token='native-claim')
 out=tmp_path/'native-output';out.mkdir()
 slot=slot_at(out);slot.cand=candidate;slot.slot_id=0;slot.gpu_id='1';slot.launched_at=100.0
 (out/'launch.json').write_text(json.dumps({'candidate_id': candidate.candidate_id, 'family': candidate.method_family, 'method_definition': {'family': candidate.method_family, 'runtime_bucket_id': 'fixture'}}))
 observe_worker(slot,now=120.,return_code=receipt_code)
 archive.append(DispatchRecord('native-start',slot.tick_id,candidate.candidate_id,'started',
     worker_started_at=100.,output_dir=str(out),worker_slot='0',gpu_id='1'))
 path=marker_path(adapter,slot)
 if marker_code is not ABSENT:
  path.parent.mkdir(exist_ok=True)
  body={'schema':'trex.process-completion.v1','launch_key':launch_key(slot),
    'candidate_id':candidate.candidate_id,'started_at':100.,'ended_at':136.,
    'termination_reason':None,'watcher_failure':None}
  if marker_code is not MISSING_CODE:body['return_code']=marker_code
  atomic_json(path,body)
 native=ResultRecord('native-final',[candidate.candidate_id],adapter.target.target_id,
   candidate.method_family,{}, 0.,'ok',
   {'native_outcome':'accepted','final_emission_ordinal':'0'}, {'pdb_path':str(pdb)})
 parse=Mock(return_value=[native] if with_final else [])
 monkeypatch.setattr(controller,'_fence_started_dispatch_for_recovery',lambda _:True)
 monkeypatch.setattr(fake_generator_plugin,'parse_records',parse)
 return adapter,slot,path,parse

def recover(adapter):
 controller._recover_worker_outputs(adapter.archive,adapter.target,[0])

def outcomes(adapter):
 return list(adapter.archive.iter_records(ResultRecord))

def failures(adapter):
 return [r for r in outcomes(adapter) if r.result_id.startswith('worker_failure_')]

@pytest.mark.parametrize('receipt,marker,expected',[
 (None,0,0),(None,1,1),(None,-15,-15),(0,0,0),(1,1,1),(-15,-15,-15),
 (1,0,1),(0,1,0),(-1,0,-1),
],ids=['restore_success','restore_failure','restore_signal','known_success','known_failure',
 'known_signal','known_failure_not_replaced','known_success_not_replaced','known_timeout_not_replaced'])
def test_restore_exact_completion_code_only_when_receipt_missing(bridge,tmp_path,monkeypatch,receipt,marker,expected):
 adapter,slot,path,parse=prepared(bridge,tmp_path,monkeypatch,receipt_code=receipt,marker_code=marker)
 marker_bytes=path.read_bytes()
 recover(adapter)
 rows=outcomes(adapter)
 assert any(r.result_id=='native-final' and r.exit_status=='ok' for r in rows)
 if expected==0:assert failures(adapter)==[]
 else:
  [failure]=failures(adapter)
  assert failure.bins['return_code']==str(expected)
  assert failure.exit_status==('timeout' if expected==-1 else 'nonzero_exit')
 assert sum(r.gpu_h for r in rows)==pytest.approx(.01)
 assert adapter.ledger.read()['spent_gpu_h']==pytest.approx(.01)
 assert controller._recovered_dispatch_ids(adapter.archive)=={'native-start'}
 assert path.read_bytes()==marker_bytes
 before=[(r.result_id,r.exit_status,r.gpu_h,r.bins) for r in rows]
 recover(adapter)
 assert parse.call_count==1
 assert [(r.result_id,r.exit_status,r.gpu_h,r.bins) for r in outcomes(adapter)]==before
 assert adapter.ledger.read()['spent_gpu_h']==pytest.approx(.01)

@pytest.mark.parametrize('marker',[ABSENT,MISSING_CODE,None,'0',True,False],
 ids=['absent_marker','missing_code','null_code','string_code','boolean_true','boolean_false'])
def test_unusable_marker_code_is_not_stored_as_an_observation(bridge,tmp_path,monkeypatch,marker):
 adapter,slot,path,parse=prepared(bridge,tmp_path,monkeypatch,marker_code=marker)
 recover(adapter)
 [failure]=failures(adapter)
 assert failure.exit_status=='nonzero_exit' and 'return_code' not in failure.bins
 expected=(120.-100.)/3600 if marker is ABSENT else .01
 assert sum(r.gpu_h for r in outcomes(adapter))==pytest.approx(expected)
 assert adapter.ledger.read()['spent_gpu_h']==pytest.approx(expected)

def test_successful_empty_process_does_not_become_nonzero_failure(bridge,tmp_path,monkeypatch):
 adapter,slot,path,parse=prepared(bridge,tmp_path,monkeypatch,marker_code=0,with_final=False)
 recover(adapter)
 [row]=outcomes(adapter)
 assert row.exit_status=='no_artifacts'
 assert row.bins['return_code']=='0'
 assert row.gpu_h==pytest.approx(.01)
 assert adapter.ledger.read()['spent_gpu_h']==pytest.approx(.01)

@pytest.mark.parametrize('field,value',[
 ('candidate_id','another-candidate'),('launch_key','wrong-launch'),('started_at',99.0)],
 ids=['wrong_candidate','wrong_launch','wrong_start'])
def test_invalid_completion_identity_still_refuses_before_results_and_settlement(bridge,tmp_path,monkeypatch,field,value):
 adapter,slot,path,parse=prepared(bridge,tmp_path,monkeypatch)
 body=json.loads(path.read_text());body[field]=value;atomic_json(path,body)
 with pytest.raises(RuntimeError,match='not settled in the tranche ledger'):
  recover(adapter)
 parse.assert_not_called()
 assert outcomes(adapter)==[]
 assert adapter.ledger.read()['spent_gpu_h']==0.
 assert controller._recovered_dispatch_ids(adapter.archive)==set()
 assert adapter.ledger.read()['batches'][slot.cand.candidate_id]['dispatch_state']=='claimed'

def test_transient_marker_read_does_not_settle_and_retry_restores_success_once(bridge,tmp_path,monkeypatch):
 from trex.execution import resource_watch
 from trex.identity import StorageWriteError
 adapter,slot,path,parse=prepared(bridge,tmp_path,monkeypatch)
 real=resource_watch.read_unless_absent
 state={'fail':True,'reads':0}
 def read(p,**kwargs):
  if p==path:
   state['reads']+=1
   if state['fail']:raise StorageWriteError('fixture marker read unavailable')
  return real(p,**kwargs)
 monkeypatch.setattr(resource_watch,'read_unless_absent',read)
 with pytest.raises(RuntimeError,match='pending on storage'):recover(adapter)
 parse.assert_not_called()
 assert outcomes(adapter)==[] and adapter.ledger.read()['spent_gpu_h']==0.
 assert controller._recovered_dispatch_ids(adapter.archive)==set()
 state['fail']=False
 recover(adapter)
 assert parse.call_count==1 and failures(adapter)==[]
 assert adapter.ledger.read()['spent_gpu_h']==pytest.approx(.01)
 assert state['reads']==2  # one protected marker read per attempt

def test_live_known_process_failure_remains_failure_despite_success_marker(bridge,tmp_path,monkeypatch):
 adapter,slot,path,parse=prepared(bridge,tmp_path,monkeypatch,marker_code=0)
 controller._parse_and_archive_worker_output(slot,return_code=1,archive=adapter.archive,
    target=adapter.target,auto_chain_sequence=[0],elapsed_gpu_hours=.02)
 [failure]=failures(adapter)
 assert failure.bins['return_code']=='1'
 assert failure.exit_status=='nonzero_exit'
 assert sum(r.gpu_h for r in outcomes(adapter))==pytest.approx(.01)
