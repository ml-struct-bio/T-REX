"""Cross-target software reuse must not weaken frozen scientific/execution identity."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex import campaign_entry as ce
from trex.af2_observation import file_sha256
from trex.execution import acceptance_scope as contract, production
from trex.identity import digest
from trex.methods.resolve import ReceiptVerifier
from trex.tests.fixtures.production_activation import activation  # noqa:F401
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa:F401
from trex.tests.fixtures.acceptance_scope import scoped
from trex.tests.fixtures.campaign_entry_prepare_and_approve import method_receipt, EVALUATOR
from trex.tests.fixtures.tranche_controller import bridge  # noqa:F401

ROOT = Path(__file__).resolve().parents[2]


def reusable_acceptance(activation):
    config, receipt, root, write, freeze = scoped(activation)
    config['observation_profile'] = 'canonical_af2_binder_aligned'
    tested = write('generic_tested.json', config)
    body = {'status':'passed', **contract.evidence(tested['path'],root,contract.KINDS)}
    receipt['acceptance'] = {k:write('generic_'+k+'.json',body) for k in contract.KINDS}
    config.update(qualification_target_policy=contract.TARGET_INPUT_POLICY,
                  target_profile={'target':'NEW_PROTEIN'}, target_constraint_sha256=digest('new hotspots'))
    freeze()
    return config,receipt,root,write,freeze


def test_reuse_acceptance_keeps_actual_run_identity_and_original_receipt(activation):
    config,receipt,root,_,freeze = reusable_acceptance(activation)
    assert production.validate_activation(config, source_root=root) == receipt
    body=production.checked_json(receipt['acceptance']['de_novo_feedback'])
    old=production.checked_json(body['tested_controller_config'])
    assert old['target_profile'] != config['target_profile']
    config['target_constraint_sha256']=digest('tampered after approval')
    with pytest.raises(ValueError,match='configuration differs'):
        production.validate_activation(config, source_root=root)


@pytest.mark.parametrize('change', ['role','evaluator','tranche','automatic','source','status','tamper','profile'])
def test_reuse_does_not_hide_other_changes(activation,change):
    config,receipt,root,write,freeze = reusable_acceptance(activation)
    if change=='role': config['campaign']['output_profile']='another format'
    if change=='evaluator': config['evaluator_profile']={'evaluator':'changed'}
    if change=='tranche': config['evaluation_tranche_size']=16
    if change=='automatic': config['automatic_observation']={'profile':'different'}
    if change=='profile': config['observation_profile']='canonical_af2_target_aligned'
    if change=='source':
        (root/contract.RESTART_FILES[0]).write_text('# changed\n')
        receipt['source_files']=production.source_files(root)
    if change=='status': receipt['acceptance']['af2_refold']=write('failed.json',{'status':'failed'})
    if change=='tamper':
        body=production.checked_json(receipt['acceptance']['af2_refold'])
        Path(body['tested_controller_config']['path']).write_text('{}')
    freeze()
    with pytest.raises(ValueError): production.validate_activation(config,source_root=root)


@pytest.mark.parametrize('family',['complexa_beam','proton_pottsmpnn_redesign'])
def test_method_reuse_preserves_protocol_specific_lanes_and_evaluator(tmp_path,family):
    ref=method_receipt(tmp_path,family,target_sha=digest('original target'))
    entry={'qualification_receipt':ref['path'],'qualification_sha256':ref['sha256']}
    kwargs=dict(target_profile_sha256=digest('new target'),evaluator_profile_sha256=digest(EVALUATOR),
                mode='campaign_production',repo_root=ROOT)
    with pytest.raises(ValueError,match='scope/profile'): ReceiptVerifier(**kwargs)(family,entry)
    reused=ReceiptVerifier(**kwargs,reuse_target_qualification=True)
    if family=='proton_pottsmpnn_redesign':
        with pytest.raises(ValueError,match='scope/profile'): reused(family,entry)
    else:
        assert reused(family,entry).allowed_status
        kwargs['evaluator_profile_sha256']=digest('different metric scope')
        with pytest.raises(ValueError,match='scope/profile'):
            ReceiptVerifier(**kwargs,reuse_target_qualification=True)(family,entry)
        Path(ref['path']).write_text('{}')
        with pytest.raises(ValueError,match='qualification changed'): reused(family,entry)


def test_missing_identity_not_promoted():
    for identity in (None,'','not a hash',{}):
        assert not contract.target_qualification_matches(identity,digest('new'),reuse=True)


def test_generic_prepare_selection_retains_new_input_and_old_qualification(target_campaign,tmp_path):
    definition=ce.load_definition(target_campaign('UNREGISTERED_ENZYME'))
    ce.check_target(definition)
    target=ce.build_target_profile(definition)
    ref=method_receipt(tmp_path,'complexa_beam',target_sha=digest('OLD_TARGET'))
    before=Path(ref['path']).read_bytes()
    rows=ce.select_methods(definition,{'methods':{'complexa_beam':ref}},target_profile=target,
                           evaluator={'profile':EVALUATOR},source_root=ROOT)
    assert rows['complexa_beam']['status']=='selected',rows
    binding=rows['complexa_beam']['qualification_input_binding']
    assert binding['run_target_profile_sha256']==digest(target)
    assert binding['tested_target_profile_sha256']==digest('OLD_TARGET')
    assert Path(ref['path']).read_bytes()==before


def test_generic_evaluator_reuses_verified_old_input_but_not_runner(target_campaign,tmp_path,monkeypatch):
    # Raw report verification is independently tested; here exercise prepare's
    # scope decision after that verifier, without invoking any predictor.
    from trex import af2_observation
    from trex.execution.tranche_controller import TrancheController
    definition=ce.load_definition(target_campaign())
    monkeypatch.setattr(af2_observation,'verify_observation',lambda *a:{})
    monkeypatch.setattr(TrancheController,'_verify_evaluator',staticmethod(lambda *a:None))
    report={'evaluator_provenance':{'source_files':{},'runner_files':{
        'af2_protocol.py':file_sha256(ROOT/'trex/af2_protocol.py')},'weights':{}},
        'scoring_protocol':{'fixture':1},'runtime_wall_seconds':1.,
        'prediction_chains':{'target_chains':['Z'],'sequence_sha256':{'Z':digest('old sequence')}}}
    path=tmp_path/'report.json';path.write_text(json.dumps(report));ref=ce._ref(path)
    assert ce.check_evaluator(ref,definition,source_root=ROOT,canonical_evaluation_attempt_cap_s=180.)
    report['evaluator_provenance']['runner_files']['af2_protocol.py']='0'*64
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError,match='runner source'):
        ce.check_evaluator(ce._ref(path),definition,source_root=ROOT,canonical_evaluation_attempt_cap_s=180.)


def test_reused_registry_does_not_enable_unselected_observations(target_campaign,tmp_path):
    definition=ce.load_definition(target_campaign())
    receipt=tmp_path/'unused.json';receipt.write_text('{}')
    path=tmp_path/'registry.json'
    body=dict(schema=ce.REGISTRY_SCHEMA,campaign='original',target_structure_sha256=digest('old'),
              observations={'mouse_af2_refold':ce._ref(receipt)})
    path.write_text(json.dumps(body));original=path.read_bytes()
    loaded=ce.load_registry(path,definition)
    assert loaded['observations']=={}
    assert loaded['qualification_input_binding']['unselected_observation_protocols']==['mouse_af2_refold']
    assert path.read_bytes()==original
    receipt.write_text('{"changed":true}')
    with pytest.raises(ce.PrepareError,match='SHA256 mismatch'): ce.load_registry(path,definition)
    body['observations']={};body['target_structure_sha256']='unknown'
    path.write_text(json.dumps(body))
    with pytest.raises(ce.PrepareError,match='wrong target'): ce.load_registry(path,definition)


@pytest.mark.parametrize('wrong_partition',[False,True])
def test_reused_health_canary_uses_its_own_partition_without_scientific_credit(bridge,tmp_path,monkeypatch,wrong_partition):
    from trex import controller as worker
    from trex.execution import tranche_controller as tc
    from trex.tests.fixtures.tranches_ledger_liveness import degraded_without_L
    from trex.schemas import ResultRecord
    adapter,_,pdb=bridge
    adapter.config.update(observation_profile='canonical_af2_binder_aligned',
                          qualification_target_policy=contract.TARGET_INPUT_POLICY)
    old=tmp_path/'old_target_complex.pdb'
    old.write_text(''.join(line[:21]+{'A':'Z','B':'Y'}[line[21]]+line[22:]
                           if line.startswith('ATOM') else line for line in pdb.read_text().splitlines(True)))
    report={'input_pdb':str(old),'target_chain':'Z','binder_chain':'Y',
            'execution_input':{'input_sha256':file_sha256(old)},
            'metric_audit':{'metric_reference_pdb':str(old),'metric_reference_sha256':file_sha256(old)}}
    path=tmp_path/'qualification.json';path.write_text(json.dumps(report))
    monkeypatch.setattr(tc,'verify_observation',lambda *a,**kw:{})
    monkeypatch.setattr(tc.TrancheController,'_verify_evaluator',lambda *a,**kw:None)
    adapter.qualify_evaluator(path)
    assert adapter.qualification_canary_input['chain_map']=={'target_chains':['Z'],'binder_chain':'Y'}
    degraded_without_L(bridge)
    assert adapter.service_evaluator_canary()['status']=='queued'
    [candidate]=adapter.canary_candidates()
    frozen=adapter.frozen_parent(candidate)
    monkeypatch.setattr(worker,'_resolve_pdb_chains',lambda *a,**kw:pytest.fail('must not resolve against current target'))
    captured={}
    out=tmp_path/'canary';out.mkdir()
    def launch(*args,**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(pid=os.getpid()),out
    monkeypatch.setattr(worker,'_exec_af2_refilter_async',launch)
    result=adapter.guarded_dispatch(candidate,lambda:worker._dispatch_candidate_unchecked(candidate,
        gpu_id='0',archive=adapter.archive,target=adapter.target,target_pdb=str(pdb),round_id=1,
        archive_root=adapter.archive.root))
    assert result[-2:]==('Z','Y')
    assert captured['target_chain']=='Z' and captured['binder_chain']=='Y'
    record=ResultRecord('canary',[candidate.candidate_id],adapter.target.target_id,'structure_refilter',
                        {'pLDDT':99.,'iPAE':.01,'binder_scRMSD':.1},.001,'ok',{}, {})
    annotated=adapter.annotate_result(record,candidate,out)
    assert annotated.bins['canonical_primary']=='false' and not hasattr(annotated, "panel_ready")
    assert set(annotated.metrics)=={'canary_pLDDT','canary_iPAE','canary_binder_scRMSD'}
    report['input_pdb']=frozen['path']
    if wrong_partition: report['target_chain']='A'
    (out/'af2_refilter_result.json').write_text(json.dumps(report))
    adapter.settle(SimpleNamespace(cand=candidate,out_dir=out),cumulative_gpu_h=.001,final=True)
    state=adapter.ledger.read()
    assert (state['evaluator_health']=='healthy') is (not wrong_partition)
    assert adapter.finalized_worker_cost(candidate)==pytest.approx(.001)
