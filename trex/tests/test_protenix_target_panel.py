"""Target state identity, matched sampling, partial evidence and existing observation routing."""
from trex.tests.fixtures.goal_patch import patch_configured
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pass

from trex.identity import digest
from trex.methods.contracts import read_protein, sequence
from trex.observations import target_panel as panel, protenix, protocols, memory, dispatch, requests
from trex.observations.backends import _sha
from trex.observations.identity import r_sequence_input
from trex.tests.fixtures import observation_structures as fx
from trex.tests.fixtures.observations_request_lifecycle import (obs, campaign, bridge, qualify, reproject,
                                                     admit, item, ref_of, RUNTIME)

from trex.tests.fixtures.protenix_target_panel import (  # noqa: F401
    MODEL,
    authored,
    frozen_case,
    predictions,
    record,
)


def test_all_states_keep_exact_binder_and_changed_chain_count(tmp_path,monkeypatch):
    frozen=frozen_case(tmp_path,monkeypatch)
    states=list(panel.state_inputs(frozen))
    assert [len(v['sequence_input']['chains']) for _,v in states]==[4,4,3]
    assert {v['sequence_input']['chains'][-1][1] for _,v in states}=={'WYKLEVRA'}
    assert states[-1][1]['binder_chain']=='C'
    wt=states[1][1]['sequence_input']
    assert len(wt['msa']['target_by_sequence'])==2
    original=copy.deepcopy(frozen)
    frozen['target_panel']['states'][-1]['sequence_input']['chains'][-1][1]='AAAAAAAA'
    with pytest.raises(ValueError,match='binder sequence'):list(panel.state_inputs(frozen))
    assert digest(frozen['target_panel']) != digest(original['target_panel'])


@pytest.mark.parametrize('defect',['sequence','source','duplicate','reference','unsafe'])
def test_panel_rejects_wrong_or_unbound_target(tmp_path,defect):
    value=authored(tmp_path)
    if defect=='sequence':value['states'][1]['chains'][0][1]='AAAAAAAA'
    elif defect=='source':value['states'][1]['source']['sha256']=digest('changed')
    elif defect=='duplicate':value['states'][1]['id']='g12d'
    elif defect=='reference':value['reference_state']='wt'
    else:value['states'][1]['id']='../escape'
    with pytest.raises(ValueError):panel.validate_panel(value)


def test_panel_is_raw_state_specific_and_does_not_pool_counterscreen_scores(tmp_path,monkeypatch):
    frozen=frozen_case(tmp_path,monkeypatch);row=predictions(tmp_path,frozen);rec=record(frozen)
    body,metrics=panel.ingest(None,rec,1,row)
    assert body['status']=='complete' and len(set(body['evaluation_keys']))==15
    assert metrics=={'complete_samples':15.,'planned_samples':15.}
    assert body['strict_or_SU'] is False and body['canonical_primary'] is False
    assert body['comparison'][0]['all_states_complete']
    assert set(body['comparison'][0]['states'])=={'g12d','wt','peptidefree'}
    assert all(s['binder_plddt']==pytest.approx(80.) for s in body['samples'])
    assert 'C' not in body['samples'][-1]['predicted_interface_by_chain']
    assert 'binder_ca_rmsd_after_target_fit_A' not in body['samples'][0]
    view=memory._r_view(rec,body,{})
    assert view['comparison']==body['comparison']
    assert memory._raw_diagnostics([{'complex_prediction':view,'molecule_key':'x'}])=={}
    compact=memory.row_view({'kind':'complex_prediction','complex_prediction':view})
    assert compact['comparison']==body['comparison']


@pytest.mark.parametrize('failure',['missing','corrupt','wrong_state'])
def test_failed_target_predictions_never_become_specificity_evidence(tmp_path,monkeypatch,failure):
    frozen=frozen_case(tmp_path,monkeypatch);row=predictions(tmp_path,frozen);rec=record(frozen)
    samples=json.loads(row.artifacts['samples'])
    if failure=='missing':samples=samples[:10]
    elif failure=='corrupt':
        p=Path(row.artifacts['output_dir'])/samples[-1]['pdb'];p.write_text(p.read_text()+'\n')
    else:samples[-1]['target_state']='other'
    row.artifacts['samples']=json.dumps(samples)
    if failure=='wrong_state':
        with pytest.raises(ValueError,match='Unrequested'):panel.ingest(None,rec,1,row)
        return
    body,_=panel.ingest(None,rec,1,row)
    assert not body['comparison'][0]['all_states_complete']
    assert body['comparison'][0]['states']['peptidefree']['complete_samples']==0
    assert body['pose_support']=='inconclusive_or_unavailable'
    assert body['status']==('incomplete' if failure=='missing' else 'complete')
    assert all('binding' not in s for s in body['samples'])


def test_worker_preserves_earlier_state_and_continues_after_state_failure(tmp_path,monkeypatch):
    frozen=frozen_case(tmp_path,monkeypatch)
    launch={'frozen':frozen,'protocol_id':panel.PID,'protocol_spec_sha256':protocols.spec_sha256(panel.PID)}
    path=tmp_path/'launch.json';path.write_text(json.dumps(launch))
    called=[]
    def single(child):
        called.append(child.parent.name)
        if child.parent.name=='wt':raise ValueError('injected failed target inference')
        p=child.parent/'sample.pdb';p.write_text('synthetic')
        (child.parent/'protenix_completed.json').write_text(json.dumps({'launch_sha256':_sha(child),
            'samples':[{'model':MODEL,'seed':101,'native_sample_index':0,'pdb':p.name,'confidence':p.name,
                        'assessment':p.name,'files':{p.name:_sha(p)}}]}))
    panel.run_panel(path,launch,single)
    out=json.loads((tmp_path/'protenix_completed.json').read_text())
    assert called==['g12d','wt','peptidefree']
    assert [s['target_state'] for s in out['samples']]==['g12d','peptidefree']
    assert 'wt' in out['state_failures']


def test_panel_admission_replay_dispatch_and_both_role_cards(obs,tmp_path,monkeypatch):
    from trex.decision_context import core_view,prompt_view
    from trex import campaign_objective
    patch_configured(monkeypatch, lambda *a:{'secondary_goals':[{
        'id':'panel','description':'Compare the declared target states.','tools':[panel.PID]}]})
    adapter,evidence=obs;adapter.observation_profile='canonical_af2_binder_aligned'
    frozen=frozen_case(tmp_path,monkeypatch);runtime=frozen['predictor_runtime']
    value=authored(tmp_path)
    for state,seq in zip(value['states'],('AGC','AAC','AG')):
        path=fx.write_pdb(tmp_path/(state['id']+'_admission.pdb'),{'A':fx.protomer(seq,angle=0)})
        state.update(chains=[['A',seq]],source={'path':str(path),'sha256':_sha(path)})
        msa=tmp_path/(seq+'.a3m');msa.write_text('>query\n'+seq+'\n')
        runtime['target_msas'][hashlib.sha256(seq.encode()).hexdigest()]=str(msa)
    # Fixture source only; native runtime identity is checked in the separate GPU smoke.
    monkeypatch.setattr(protenix,'validate_runtime',lambda *args,**kw:runtime)
    cfg={**qualify(adapter,tmp_path,panel.PID,runtime_identity=RUNTIME,predictor_runtime={}),
         'attempt_cap_s':600,'sample_models':[MODEL],'sample_seeds':[101],
         'target_panel':value}
    adapter.config['campaign']['observation_protocols'][panel.PID]=cfg
    evidence=reproject(adapter,evidence)
    for supervisor in (False,True):
        card=core_view(prompt_view(evidence.task_context),supervisor=supervisor)['observation_protocols'][(panel.PID)]['observation_card']
        assert card['sample_plan']['predictions_per_attempt']==15
        assert card['sample_plan']['target_states']==['g12d','wt','peptidefree']
        assert 'not KD' in card['target_panel']['interpretation']
    before=copy.deepcopy(adapter.ledger.read()['obligations'])
    request=item(ref_of(evidence),pid=panel.PID,sample_models=[MODEL],sample_seeds=[101])
    assert admit(adapter,evidence,[request],'panel','panel-decision')['created']==1
    state=adapter.ledger.read();assert state['obligations']==before
    observed=next(v for v in state['advisory_observations'].values() if v['protocol_id']==panel.PID)
    assert dispatch.payload(observed,1)['frozen']['target_panel']==observed['frozen_input']['target_panel']
    assert admit(adapter,reproject(adapter,evidence),[request],'reuse','panel-reuse')['created']==0


def test_partial_panel_survives_failed_settlement_and_context(tmp_path, monkeypatch):
    from trex.observations import ingest, evaluation
    from trex.schemas import ResultRecord
    f=frozen_case(tmp_path,monkeypatch);native=predictions(tmp_path,f);rec=record(f)
    samples=json.loads(native.artifacts['samples']);native.artifacts['samples']=json.dumps(samples[:10])
    body,_=panel.ingest(None,rec,1,native)
    path=tmp_path/'partial.json';path.write_text(json.dumps(body))
    rec.update(attempts=[{'token':'token','status':'running','charged_gpu_h':0}],status='running',
        attempt_cap_gpu_h=1.,reserved_gpu_h=1.,max_attempts=1,receipt=None,queued_at=0.,
        evaluation_keys=[],barrier_contract='advisory_non_blocking',failure_reason=None,failure_class=None)
    state={'advisory_observations':{'fixture':rec},'spent_gpu_h':0.}
    class Ledger:
        def read(self):return copy.deepcopy(state)
        def _mutate(self,event,payload,fn):return fn(state)
    row=ResultRecord('partial-row',['candidate'],'target','observation_protenix',{}, 0.,'ok',
        {'evaluation_status':'incomplete','observation_native_output':'present','observation_id':'fixture',
         'observation_failure_stage':'missing_samples','observation_incomplete_reason':'missing peptidefree'},
        {'observation_receipt':str(path),'observation_receipt_sha256':_sha(path)})
    adapter=SimpleNamespace(ledger=Ledger(),origin='00000000-0000-4000-8000-000000000001',archive=SimpleNamespace(iter_records=lambda cls:[row]))
    slot=SimpleNamespace(cand=SimpleNamespace(candidate_id='candidate',config_delta={'observation_id':'fixture','attempt':1}))
    monkeypatch.setattr(evaluation,'classify_evaluation_failure',lambda *args:'process_exit')
    ingest.settle(adapter,slot,cumulative_gpu_h=.1,final=True)
    assert rec['status']=='incomplete' and rec['receipt'] is None and rec['failure_class']=='process_exit'
    assert state['spent_gpu_h']==.1 and rec['reserved_gpu_h']==0
    assert rec['attempts'][0]['status']=='failed'
    assert memory.receipt_body(rec)==body
    entries,view=ingest.context_entries(adapter,state)
    item=view['items'][0]
    assert item['status']=='incomplete' and item['aggregate']['complete_samples']==10
    assert item['comparison'][0]['states']['peptidefree']['complete_samples']==0
    assert entries[0][1]['partial_receipt']==rec['partial_receipt']
    ingest.settle(adapter,slot,cumulative_gpu_h=.1,final=True)
    assert state['spent_gpu_h']==.1
    path.write_text('{}');assert memory.receipt_body(rec) is None


def test_two_arbitrarily_named_target_states_use_the_same_pipeline(tmp_path,monkeypatch):
    f=frozen_case(tmp_path,monkeypatch)
    native=predictions(tmp_path,f)
    f['target_panel']['states']=f['target_panel']['states'][:2]
    names={'g12d':'reference_isoform','wt':'alternate_isoform'}
    f['target_panel']['reference_state']='reference_isoform'
    for state in f['target_panel']['states']:state['id']=names[state['id']]
    published=json.loads(native.artifacts['samples'])[:10]
    for sample in published:sample['target_state']=names[sample['target_state']]
    native.artifacts['samples']=json.dumps(published)
    assert len(list(panel.state_inputs(f)))==2
    body,metrics=panel.ingest(None,record(f),1,native)
    assert metrics=={'complete_samples':10.,'planned_samples':10.}
    assert body['comparison'][0]['all_states_complete']
    assert set(body['comparison'][0]['states'])==set(names.values())
    assert len(set(body['evaluation_keys']))==10
