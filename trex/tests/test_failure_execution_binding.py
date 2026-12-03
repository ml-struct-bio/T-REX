"""Exact worker joins and configuration provenance; no native/provider execution."""
from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
from trex import controller, planner, supervisor
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import refreshed_context
from trex.execution.failure_evidence import launch_configuration
from trex.execution.worker_accounting import dispatch_launch_key, launch_key
from trex.execution.worker_receipts import observe_worker
from trex.llm import context_packing as packing
from trex.schemas import DispatchRecord, ResultRecord, to_jsonable
from trex.tick.archive_snapshot import build_work_records
from trex.work_records import capture
from trex.tests.fixtures.current_role_record_delivery import ready_current_campaign


def worker(candidate, directory, *, started=100., dispatch_id='D-start'):
    directory.mkdir(exist_ok=True)
    event = DispatchRecord(dispatch_id,'T-worker',candidate.candidate_id,'started',
        output_dir=str(directory), worker_slot='0', worker_started_at=started,
        progress_path=str(directory/'progress.jsonl'), method_family=candidate.method_family)
    return SimpleNamespace(cand=candidate,out_dir=directory,slot_id=0,gpu_id='0',
        tick_id=event.tick_id,launched_at=started,dispatch_record=event,
        proc=SimpleNamespace(_trex_progress_path=event.progress_path),
        parent_result_id='',parent_pdb_str='')


def terminal_failure(adapter, slot):
    adapter.archive.append(slot.dispatch_record)
    controller._append_parse_failed_dispatch_record(adapter.archive,slot,'parse error after native exit')
    failed=next(d for d in adapter.archive.iter_records(DispatchRecord) if d.status=='parse_failed')
    assert failed.worker_started_at==slot.launched_at
    assert dispatch_launch_key(failed)==launch_key(slot)
    result=ResultRecord('R-parser',[slot.cand.candidate_id],adapter.target.target_id,
        slot.cand.method_family,{},.1,'ok',bins={'worker_launch_key':launch_key(slot),'failure_category':'parser'})
    adapter.archive.append(result)
    return failed,result


@pytest.mark.parametrize('role',['planner','supervisor'])
def test_one_parser_failed_worker_keeps_both_dispatches_and_one_cost_through_delivery(ready_current_campaign,tmp_path,role):
    adapter,evidence,hypothesis,candidate=ready_current_campaign
    slot=worker(candidate,tmp_path/'worker')
    failed,result=terminal_failure(adapter,slot)
    dispatches=list(adapter.archive.iter_records(DispatchRecord))
    observed=runtime.project_evidence(adapter,evidence,actions=[candidate],classified_results=[result],
        spawning_actions={result.result_id:candidate},dispatch_records=dispatches,current_work=capture([],[],{}))
    records=deepcopy(observed.execution_realization['work_records'])
    row,=records['entries']
    assert row['dispatch_id']=='D-start'
    assert row['dispatch_failures']==[{'dispatch_id':failed.dispatch_id,'system_reason':failed.system_reason}]
    assert row['costs']['recorded_native_gpu_h']==.1 and row['failure']['category']=='parser'
    assert row['state']=='failed'
    original=[to_jsonable(r) for r in adapter.archive.iter_records(DispatchRecord)]
    fresh=refreshed_context(adapter,observed,classified_results=[result],spawning_actions={result.result_id:candidate})
    assert fresh.execution_realization['work_records']==records
    source=runtime.load_snapshot(adapter,fresh.task_context['snapshot_id']).resolve(runtime.RecordRef(**fresh.task_context['summary_ref']))
    assert source['execution_realization']['work_records']==records
    body=json.loads(planner.build_user_prompt(fresh,[to_jsonable(hypothesis)],[]) if role=='planner' else supervisor.build_user_prompt(fresh,[hypothesis],[]))
    for name,step in packing.STEPS:
        step(body)
        assert body['evidence']['execution_realization']['work_records']==records,name
    assert [to_jsonable(r) for r in adapter.archive.iter_records(DispatchRecord)]==original


def test_retry_keeps_two_workers_and_does_not_borrow_new_configuration(ready_current_campaign,tmp_path):
    adapter,evidence,_,candidate=ready_current_campaign
    old=worker(candidate,tmp_path/'worker')
    failed,result=terminal_failure(adapter,old)
    new=worker(candidate,old.out_dir,started=200.,dispatch_id='D-new')
    metadata={'candidate_id':candidate.candidate_id,'effective_config':{'beam_width':8},'phase_workload':{'native_steps':200}}
    config_path=old.out_dir/'launch_configuration.json';config_path.write_text(json.dumps(metadata))
    observe_worker(new,now=new.launched_at)
    assert json.loads(config_path.read_text())['worker_launch_key']==launch_key(new)
    adapter.archive.append(new.dispatch_record)
    current={'observed_at':201.,'items':{candidate.candidate_id:{'status':'running','family':candidate.method_family,
        'dispatch_id':'D-new','worker_launch_key':launch_key(new)}}}
    observed=runtime.project_evidence(adapter,evidence,actions=[candidate],classified_results=[result],
        spawning_actions={result.result_id:candidate},dispatch_records=list(adapter.archive.iter_records(DispatchRecord)),current_work=current)
    rows=observed.execution_realization['work_records']['entries']
    assert len(rows)==2
    older=next(r for r in rows if r['dispatch_id']=='D-start')
    newer=next(r for r in rows if r['dispatch_id']=='D-new')
    assert older['dispatch_failures'][0]['dispatch_id']==failed.dispatch_id
    assert 'effective_config' not in older and 'phase_workload' not in older
    assert newer['effective_config']==metadata['effective_config'] and newer['current_status']=='running'
    assert launch_configuration(old)==({},{})
    assert launch_configuration(new)[0]
    before=config_path.read_bytes()
    observe_worker(old,now=old.launched_at)
    assert config_path.read_bytes()==before  # Never reassign a foreign binding.


@pytest.mark.parametrize('binding',[None,'another-worker'])
def test_missing_or_foreign_sidecar_binding_does_not_become_effective_config(ready_current_campaign,tmp_path,binding):
    _,_,_,candidate=ready_current_campaign
    slot=worker(candidate,tmp_path/'worker')
    metadata={'candidate_id':candidate.candidate_id,'effective_config':{'beam_width':8}}
    if binding is not None:metadata['worker_launch_key']=binding
    (slot.out_dir/'launch_configuration.json').write_text(json.dumps(metadata))
    row,=build_work_records([candidate],[slot.dispatch_record])['entries']
    assert row['requested_config']==candidate.config_delta and 'effective_config' not in row
    assert launch_configuration(slot)==({},{})


def test_optional_config_binding_failure_preserves_worker_receipt(ready_current_campaign,tmp_path,monkeypatch):
    from trex.execution import failure_evidence
    _,_,_,candidate=ready_current_campaign
    slot=worker(candidate,tmp_path/'worker')
    def unavailable(slot):raise OSError('controlled unavailable configuration')
    monkeypatch.setattr(failure_evidence,'bind_launch_configuration',unavailable)
    observe_worker(slot,now=slot.launched_at)
    receipt=json.loads((slot.out_dir/'trex_worker_state.json').read_text())
    assert receipt['worker_launch_key']==launch_key(slot) and receipt['dispatch_record']['dispatch_id']=='D-start'


@pytest.mark.parametrize('role',['planner','supervisor'])
def test_parent_sharing_keeps_facts_after_all_compression_steps(ready_current_campaign,role):
    from trex.tests.fixtures.selected_work_parent_delivery import add_parent_run
    adapter,_,hypothesis,_=ready_current_campaign
    evidence,parent_ref,_,_,_=add_parent_run(ready_current_campaign,children=2,current=True)
    body=json.loads(planner.build_user_prompt(evidence,[to_jsonable(hypothesis)],[]) if role=='planner' else supervisor.build_user_prompt(evidence,[hypothesis],[]))
    # Explicitly synthetic measurements qualify transport only, not native metrics.
    metrics={'pLDDT':95.123456789,'iPAE':.16789012345,'binder_scRMSD':1.0123456789,'ipTM':.80123456789}
    parent=next(iter(body['evidence']['execution_realization']['work_records']['parents'].values()))
    parent['metrics']=metrics
    row=next(r for r in body['task_context']['input_rows'] if r['ref']==parent_ref)
    row['metrics']=deepcopy(metrics)
    request=packing.pack_request(body,'Offline role transport fixture',role=role)
    assert request['receipt'].get('parent_fact_sharing')
    assert request['receipt']['parent_fact_sharing']['saved_transmitted_bytes']>0
    restored=json.loads(request['validation_payload'])
    assert next(r for r in restored['task_context']['input_rows'] if r['ref']==parent_ref)['metrics']==metrics
    for name,step in packing.STEPS:
        step(body)
        request=packing.pack_request(body,'Offline role transport fixture',role=role)
        restored=json.loads(request['validation_payload'])
        assert next(iter(restored['evidence']['execution_realization']['work_records']['parents'].values()))['metrics']==metrics,name
        for r in restored['task_context'].get('input_rows',[]):
            if r.get('ref')==parent_ref and 'metrics' in r:assert r['metrics']==metrics,name


def test_dispatch_only_failure_keeps_exact_start_and_terminal_links(ready_current_campaign,tmp_path):
    adapter,evidence,_,candidate=ready_current_campaign
    slot=worker(candidate,tmp_path/'worker')
    adapter.archive.append(slot.dispatch_record)
    controller._append_parse_failed_dispatch_record(adapter.archive,slot,'parser error without selected result')
    dispatches=list(adapter.archive.iter_records(DispatchRecord))
    observed=runtime.project_evidence(adapter,evidence,actions=[candidate],classified_results=[],spawning_actions={},
        dispatch_records=dispatches,current_work=capture([],[],{}))
    row,=observed.execution_realization['work_records']['entries']
    assert row['dispatch_id']=='D-start' and row['dispatch_failures'][0]['dispatch_id']==dispatches[-1].dispatch_id
    assert row['execution']['worker_launch_key']==launch_key(slot) and 'costs' not in row


def test_null_progress_path_stays_unknown_in_terminal_dispatch(ready_current_campaign,tmp_path):
    adapter,_,_,candidate=ready_current_campaign
    slot=worker(candidate,tmp_path/'worker')
    slot.proc._trex_progress_path=None
    adapter.archive.append(slot.dispatch_record)
    controller._append_parse_failed_dispatch_record(adapter.archive,slot,'parser error')
    failed=next(d for d in adapter.archive.iter_records(DispatchRecord) if d.status=='parse_failed')
    assert failed.progress_path is None and dispatch_launch_key(failed)==launch_key(slot)


def test_terminal_join_does_not_hide_unavailable_explicit_current_dispatch(ready_current_campaign,tmp_path):
    adapter,evidence,_,candidate=ready_current_campaign
    slot=worker(candidate,tmp_path/'worker')
    failed,result=terminal_failure(adapter,slot)
    current={'observed_at':201.,'items':{candidate.candidate_id:{'status':'running','family':candidate.method_family,
        'dispatch_id':'D-explicit-missing','worker_launch_key':launch_key(slot)}}}
    observed=runtime.project_evidence(adapter,evidence,actions=[candidate],classified_results=[result],
        spawning_actions={result.result_id:candidate},dispatch_records=list(adapter.archive.iter_records(DispatchRecord)),current_work=current)
    row,=observed.execution_realization['work_records']['entries']
    assert row['dispatch_id']=='D-explicit-missing' and row['state']=='dispatch_record_unavailable'
    assert row['dispatch_failures'][0]['dispatch_id']==failed.dispatch_id
    assert row['failure']['category']=='parser' and row['costs']['recorded_native_gpu_h']==.1


def test_worker_key_readers_share_one_identity_function():
    from trex.execution import worker_accounting, worker_receipts
    from trex.execution.worker_identity import launch_key as shared_key
    assert worker_accounting.launch_key is shared_key
    assert worker_receipts.launch_key is shared_key


def test_worker_receipts_and_config_binding_do_not_import_accounting(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    code = r'''
import importlib.abc
import json
from pathlib import Path
from types import SimpleNamespace
import sys
class ForbidAccounting(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {"trex.execution.worker_accounting", "trex.execution.tranche_controller",
                        "trex.execution.campaign_runtime", "trex.controller", "trex.planner", "trex.supervisor"}:
            raise ImportError("Unexpected accounting/orchestration import: " + fullname)
sys.meta_path.insert(0, ForbidAccounting())
from trex.execution.worker_identity import launch_key
from trex.execution.failure_evidence import launch_configuration
from trex.execution.worker_receipts import observe_worker, valid_receipt
root = Path(sys.argv[1])
slot = SimpleNamespace(tick_id="T12", cand=SimpleNamespace(candidate_id="C17", method_family="complexa_beam"),
                       out_dir=root, slot_id=0, gpu_id="0", launched_at=100., proc=SimpleNamespace())
path = root / "launch_configuration.json"
path.write_text(json.dumps({"candidate_id":"C17", "effective_config":{"beam_width":8}}))
observe_worker(slot, now=100.)
assert json.loads(path.read_text())["worker_launch_key"] == launch_key(slot)
assert json.loads(launch_configuration(slot)[0]["effective_launch_config"])["effective_config"] == {"beam_width":8}
observe_worker(slot, now=136., return_code=0)
receipt = json.loads((root / "trex_worker_state.json").read_text())
assert valid_receipt(receipt, slot)
assert receipt["elapsed_gpu_h"] == .01
assert not set(sys.modules).intersection({"trex.execution.worker_accounting", "trex.execution.tranche_controller",
                                         "trex.execution.campaign_runtime", "trex.controller", "trex.planner", "trex.supervisor"})
'''
    completed = subprocess.run([sys.executable, "-B", "-c", code, str(tmp_path)],
                               cwd=Path(__file__).resolve().parents[2], text=True,
                               capture_output=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
