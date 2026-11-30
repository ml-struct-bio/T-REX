"""Regression boundaries: prior != observation, proxy != SU, retries != new work."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex import planner, supervisor
from trex.archive import Archive
from trex.backend_extensions import clear_backend_adapter_cache
from trex.campaign.execution_policy import ExecutionConfig
from trex.evidence_reducer import _record_advisory_scores, build_diagnostic_metric_stats
from trex.evidence_refs import normalize_input_references
from trex.execution.adaptive_progress import AdaptiveTimeoutConfig, adaptive_timeout_decision, result_progress
from trex.execution.failure_evidence import classify_worker_failure
from trex.execution.worker_accounting import append_charged_result, launch_key
from trex.execution.worker_receipts import observe_worker, restore_dispatch_records
from trex.campaign.runtime.worker import WorkerSlot
from trex.methods.contracts import sha256
from trex.schemas import DispatchRecord, ResultRecord
from trex.target_context import load_context, context_for_prompt, environment_for_context
from trex.target_diagnostics import annotate_record, observation, geometry, read_report
from trex.tests.fixtures.evidence_methods import record, candidate, pdb_file
from trex.tests.fixtures.current_role_record_delivery import ready_current_campaign
from trex.execution import campaign_runtime as runtime
import os


def profile(tmp_path, monkeypatch, target_id='toy'):
    seq='AHH'
    data={'schema':'trex.target-context',
          'target':{'sequence':seq,'sequence_sha256':hashlib.sha256(seq.encode()).hexdigest(),'residue_start':25},
          'objectives':{'allocation':{'profile':'su_per_worker_gpu_hour'},'secondary_goals':[{'id':'conditions','description':'Compare declared conditions and constructs.'}]},
          'sources':{'paper':{'url':'https://example.org/paper'}},
          'claims':[{'id':'prior','scope':'published_reference','source_ids':['paper'],'text':'Reference antibody evidence only.'}],
          'diagnostics':{'enabled_groups':['ph_geometry','mouse_conservation'],'histidine_positions':[26,27],'mouse_sequence':'AKH',
                         'mouse_sequence_sha256':hashlib.sha256(b'AKH').hexdigest()}}
    path=tmp_path/'context.json';path.write_text(json.dumps(data))
    monkeypatch.setenv('TREX_TARGET_CONTEXT',str(path))
    monkeypatch.setenv('TREX_TARGET_CONTEXT_SHA256',sha256(path))
    monkeypatch.setenv('TREX_TARGET_CONTEXT_TARGET_ID',target_id)
    return path,data


@pytest.mark.parametrize('family,key',[('esmfold2_design','hero_iptm'),('guideflip','interface_ptm')])
def test_new_method_scores_reach_advisory_evidence(monkeypatch,family,key):
    monkeypatch.setenv('TREX_DISABLE_ENTRYPOINT_BACKENDS','1')
    monkeypatch.setenv('TREX_BACKEND_PLUGINS',{'esmfold2_design':'trex_esmfold2.adapter:design','guideflip':'trex_guideflip.adapter:create_adapter'}[family])
    clear_backend_adapter_cache()
    error_key = 'final_loss' if family == 'esmfold2_design' else 'ipae_min'
    rows=[record(i,method_family=family,metrics={family+'_'+key:.8,family+'_'+error_key:.3}) for i in range(3)]
    assert _record_advisory_scores(rows[0])[key]==.8
    summary=build_diagnostic_metric_stats(rows)
    assert summary[family+'_'+key].n==3
    from trex.evidence.diagnostic_summary import format_diagnostic_summary
    assert family+'_'+error_key+'[src='+family+':3]:decrease' in format_diagnostic_summary(summary)




@pytest.mark.parametrize('explicit',[False,True])
def test_nested_worker_failure_retains_actual_signature(tmp_path,explicit):
    out=tmp_path/'results';out.mkdir()
    log=tmp_path/'worker.log';log.write_text('CUDA out of memory while allocating\n')
    proc=SimpleNamespace(_trex_worker_log_path=log) if explicit else SimpleNamespace()
    bins,artifacts=classify_worker_failure(SimpleNamespace(out_dir=out,proc=proc),return_code=1)
    assert bins['failure_category']=='oom' and 'out of memory' in bins['failure_excerpt']
    assert Path(artifacts['worker_log'])==log


def test_nested_receipt_restores_lost_dispatch_once(tmp_path):
    archive=Archive(tmp_path/'archive')
    cand=candidate('guideflip');archive.append(cand)
    out=archive.root/'worker_outputs'/'launch'/'results';out.mkdir(parents=True)
    slot=WorkerSlot(0,'0',proc=SimpleNamespace(),cand=cand,out_dir=out,launched_at=100,tick_id='v1')
    slot.dispatch_record=DispatchRecord('d','v1',cand.candidate_id,'started',worker_slot='0',output_dir=str(out),
                                         worker_started_at=100,worker_log_path=str(out.parent/'worker.log'))
    observe_worker(slot,now=160,return_code=1)
    restore_dispatch_records(archive);restore_dispatch_records(archive)
    rows=list(archive.iter_records(DispatchRecord))
    assert len(rows)==1 and rows[0].worker_log_path==str(out.parent/'worker.log')


def test_target_context_is_exactly_bound_and_detects_edits(tmp_path,monkeypatch):
    path,data=profile(tmp_path,monkeypatch)
    assert 'sequence' not in context_for_prompt('toy')['target']
    with pytest.raises(ValueError,match='bound'):context_for_prompt('other')
    path.write_text(path.read_text()+' ')
    with pytest.raises(ValueError,match='changed'):context_for_prompt('toy')


def test_context_validated_against_actual_target_sequence(tmp_path,monkeypatch):
    path,data=profile(tmp_path,monkeypatch)
    target=pdb_file(tmp_path/'target.pdb',False)
    constraint=tmp_path/'target.json';constraint.write_text(json.dumps({'target_id':'toy','target_class':'protein','chain_ids':['A']}))
    resolved=SimpleNamespace(config_path=constraint,pdb_path=target,target_id='toy')
    assert environment_for_context(path,resolved)['TREX_TARGET_CONTEXT_TARGET_ID']=='toy'
    target.write_text(target.read_text().replace('ALA','GLY'))
    with pytest.raises(ValueError,match='differs'):environment_for_context(path,resolved)


@pytest.mark.parametrize('role',['planner','supervisor'])
def test_both_role_prompts_include_citable_bounded_prior(ready_current_campaign,monkeypatch,role):
    adapter,ev,_,_=ready_current_campaign
    context_path=Path(os.environ['TREX_TARGET_CONTEXT'])
    data=json.loads(context_path.read_text())
    data['sources']={'paper':{'url':'https://example.org/paper'}}
    data['claims']=[{'id':'prior','scope':'published_reference','source_ids':['paper'],'text':'Reference antibody evidence only.'}]
    context_path.write_text(json.dumps(data))
    monkeypatch.setenv('TREX_TARGET_CONTEXT_SHA256',sha256(context_path))
    ev=runtime.project_evidence(adapter,ev,actions=[],classified_results=[],spawning_actions={},slots=1)
    prompt=(planner.build_user_prompt(ev,[],[]) if role=='planner' else supervisor.build_user_prompt(ev,[],[]))
    payload=json.loads(prompt.splitlines()[-1])
    assert payload['task_context']['reviewed_priors']['claims'][0]['scope']=='published_reference'
    response={'evidence_refs':['task_context.reviewed_priors.claims[0].text','task_context.reviewed_priors.claims[99].text']}
    _,_,invalid=normalize_input_references(response,prompt,{'task_context'})
    assert invalid==['task_context.reviewed_priors.claims[99].text']




def test_diagnostics_keep_identity_and_do_not_modify_canonical_metrics(tmp_path,monkeypatch):
    _,data=profile(tmp_path,monkeypatch)
    path=pdb_file(tmp_path/'complex.pdb')
    row=record(1,artifacts={'pdb_path':str(path)},metrics={'pLDDT':91,'iPAE':.1,'binder_scRMSD':1.})
    checked=annotate_record(row,tmp_path/'diagnostics')
    assert checked.metrics==row.metrics and checked.gpu_h==row.gpu_h
    report=read_report(checked)
    assert report['status']=='computed'
    assert report['detail']['histidine_sidechains_missing']==[26,27]
    assert report['metrics']['human_mouse_interface_identity']==pytest.approx(2/3)
    from trex.identity import RecordRef,digest,archive_uuid
    from trex.schemas import to_jsonable
    origin=archive_uuid(tmp_path/'source',create=True)
    ref=RecordRef(origin,'result',checked.result_id,digest(to_jsonable(checked))).to_dict()
    captured=observation(checked,ref)
    assert captured[1]['metrics']==report['metrics'] and 'propka' not in captured[1]
    assert report['protocol']['allocation_credit']==0
    # Hash binding prevents applying old metrics to modified structures.
    path.write_text(path.read_text().replace('90.00','89.00'))
    assert observation(checked,ref)[1]['status']=='unavailable'


def test_separated_pose_and_chain_renaming_do_not_create_binding_claims(tmp_path,monkeypatch):
    _,data=profile(tmp_path,monkeypatch)
    path=pdb_file(tmp_path/'near.pdb')
    _,a,_=geometry(path,data)
    renamed=tmp_path/'renamed.pdb';renamed.write_text(path.read_text().replace(' A ', ' Z ').replace(' B ', ' Q '))
    _,b,_=geometry(renamed,data)
    assert a==b
    far=pdb_file(tmp_path/'far.pdb',shifted=200)
    _,values,_=geometry(far,data)
    assert values['heavy_atom_pairs_6A']==0 and 'human_mouse_interface_identity' not in values


@pytest.mark.parametrize('family',['bindcraft2','esmfold2_design','guideflip','boltzgen','esmfold2_full'])
def test_completed_outputs_extend_time_without_double_count_or_infinite_renewal(tmp_path,family):
    cand=candidate(family);slot=WorkerSlot(0,'0',cand=cand,out_dir=tmp_path,launched_at=100,tick_id='v1')
    row=record(1,method_family=family,artifacts={'pdb_path':'pose.pdb','output_chain_map':json.dumps({'binder_chain':'B','sequence_sha256':{'B':'seq'}})})
    row=replace(row,bins={**row.bins,'worker_launch_key':launch_key(slot),'worker_observed_at':'5490'})
    archive=SimpleNamespace(iter_records=lambda _:iter([row,row]))
    cfg=AdaptiveTimeoutConfig(enabled=True)
    progress=result_progress(archive,slot,now=5600,config=cfg)
    assert progress.valid_observations==1 and progress.improvement_credits==0
    kwargs=dict(family=family,stock_reason='hard-ceiling',ceiling_s=5400,launched_at=100,
                campaign_deadline=10000,config=cfg,evidence=progress)
    assert adaptive_timeout_decision(now=5600,**kwargs).timeout_reason is None
    assert adaptive_timeout_decision(now=7200,**kwargs).timeout_reason=='hard-ceiling'
    assert adaptive_timeout_decision(now=10000,**kwargs).timeout_reason=='adaptive-absolute-deadline'


def test_invalid_worker_timeout_overrides_are_rejected():
    base = {"tranche_config_path": str(Path(__file__).resolve().parents[2] / "config/campaigns/structural.template.json")}
    for value in ({'guideflip':0},{'guideflip':float('nan')},{'guideflip':True}):
        with pytest.raises(ValueError):ExecutionConfig.parse({**base, 'worker_timeout_s':value})
    assert json.loads(ExecutionConfig.parse({**base, 'worker_timeout_s':{'guideflip':7200}}).environment()['TREX_WORKER_TIMEOUT_S'])=={'guideflip':7200}

@pytest.mark.parametrize('duplicate',[False,True])
def test_ipsae_reads_official_leading_blank_header_and_rejects_duplicate_pairs(tmp_path,monkeypatch,duplicate):
    import numpy as np
    from trex.methods.worker import run_ipsae
    script=tmp_path/'ipsae.py';script.write_text('# pinned fixture')
    text='\nChn1 Chn2 PAE Dist Type ipSAE\nA B 10 10 asym 0.2\nA B 10 10 max 0.3\n\n'
    if duplicate:text+='A B 10 10 max 0.4\n'
    (tmp_path/'prediction_10_10.txt').write_text(text)
    monkeypatch.setattr('trex.methods.worker.subprocess.run',lambda *a,**k:None)
    launch={'runtime':{'ipsae_script':str(script),'assets':{str(script):sha256(script)}}}
    if duplicate:
        with pytest.raises(ValueError,match='ambiguous'):run_ipsae(tmp_path,launch,tmp_path/'p.pdb',np.ones((2,2)),np.ones(2),.8)
    else:
        metrics,status,_=run_ipsae(tmp_path,launch,tmp_path/'p.pdb',np.ones((2,2)),np.ones(2),.8)
        assert metrics['ipsae_pae10_dist10']==.3 and status['ipSAE']=='completed'


def test_guideflip_alternate_protocol_is_explicit_and_keeps_native_af2_checks(tmp_path):
    from trex.methods.worker import guideflip_settings
    from trex.methods.contracts import guideflip_validators
    launch={'runtime':{'guideflip_validation_protocol':'af2_esmfold2_v1'},'target':{'file':'target.pdb','chain':'A'},'hotspots_author':['A370','A433'],'length_range':[60,120],'count':1}
    settings=guideflip_settings(tmp_path,launch)
    assert settings['filters']=={'af2':{'enabled':True},'af3':{'enabled':False},'af2_monomer':{'enabled':True}}
    assert settings['rm_target'] is False and settings['config']=={}
    assert guideflip_validators({})=={'af2','af3','af2_monomer'}
    with pytest.raises(ValueError,match='Unknown'):guideflip_validators({'guideflip_validation_protocol':'invented'})


def test_native_input_exception_takes_precedence_over_missing_outputs(tmp_path):
    log = tmp_path / "worker.log"
    log.write_text("Error in call to target 'proteinfoundation.datasets.gen_dataset.GenDataset':\nValueError('Invalid contig string: A')\n")
    slot = SimpleNamespace(out_dir=tmp_path, proc=SimpleNamespace(_trex_worker_log_path=log))
    bins, artifacts = classify_worker_failure(slot, return_code=1, parser_error="Complexa output dir has no rewards_*.csv")
    assert bins["failure_category"] == "input"
    assert bins["failure_phase"] == "backend_execution"
    assert "Invalid contig string: A" in bins["failure_excerpt"]
    assert artifacts["worker_log"] == str(log)


def test_environment_inventory_ignores_extra_source_metadata(tmp_path, monkeypatch):
    import sys
    from trex.methods.contracts import environment_hash
    runtime = {"python": sys.executable}
    baseline = environment_hash(runtime)
    metadata = tmp_path / "qualification_ghost-99.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: qualification-ghost\nVersion: 99.0\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    assert environment_hash(runtime) == baseline


def test_guideflip_memory_does_not_inherit_complexa_half_gpu(monkeypatch):
    import os
    from trex.methods.contracts import resource_environment
    monkeypatch.setenv("XLA_PYTHON_CLIENT_MEM_FRACTION", ".50")
    effective = dict(os.environ)
    effective.update(resource_environment({}, "guideflip"))
    assert effective["XLA_CLIENT_MEM_FRACTION"] == "0.9"
    assert not effective["XLA_PYTHON_CLIENT_MEM_FRACTION"]
    assert effective["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert resource_environment({}, "esmfold2_full") == {}
    for value in (True, float("nan"), .99, -.1):
        with pytest.raises(ValueError):
            resource_environment({"jax_memory_fraction": value}, "guideflip")
