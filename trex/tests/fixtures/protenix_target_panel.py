"""Fixtures and helpers that ``test_protenix_target_panel.py`` shares with other test modules."""

import copy
import hashlib
import json
from types import SimpleNamespace
import numpy as np
from trex.identity import digest
from trex.methods.contracts import read_protein, sequence
from trex.observations import target_panel as panel, protenix, protocols
from trex.observations.backends import _sha
from trex.observations.identity import r_sequence_input
from trex.tests.fixtures import observation_structures as fx


MODEL = 'protenix_mini_default_v0.5.0'


def authored(tmp_path):
    states = []
    trimer = fx.trimer()
    for sid in ('g12d','wt','peptidefree'):
        targets = copy.deepcopy(trimer)
        if sid == 'wt':
            n, aa, atoms = targets['C'][0]
            targets['C'][0] = (n, 'G' if aa != 'G' else 'A', atoms)
        if sid == 'peptidefree':
            del targets['C']
        path = fx.write_pdb(tmp_path/(sid+'.pdb'),targets)
        model = read_protein(path)
        states.append({'id':sid,'role':'on_target' if sid=='g12d' else 'counter_target','scope':'synthetic',
            'note':'Synthetic fixture, no binding inference.', 'source':{'path':str(path),'sha256':_sha(path)},
            'chains':[[c.id,sequence(c)] for c in model]})
    return {'schema':panel.SCHEMA,'reference_state':'g12d','states':states}


def frozen_case(tmp_path, monkeypatch):
    value = authored(tmp_path)
    runtime = {'target_msas':{}}
    for state in value['states']:
        for _, seq in state['chains']:
            key = hashlib.sha256(seq.encode()).hexdigest()
            path = tmp_path/(key+'.a3m');path.write_text('>query\n'+seq+'\n')
            runtime['target_msas'][key]=str(path)
    monkeypatch.setattr(protenix,'validate_runtime',lambda v,*args,**kw:v)
    positive, labels = r_sequence_input(['A','B','C'],[s for _,s in value['states'][0]['chains']],'WYKLEVRA')
    frozen = {'sequence_input':positive,'sample_models':[MODEL],'sample_seeds':[101],
              'target_chains':labels['target_labels'],'binder_chain':labels['binder_label'],
              'predictor_runtime':runtime}
    frozen['target_panel']=panel.freeze(value,positive,runtime,[MODEL])
    return frozen


def predictions(tmp_path, frozen):
    output = tmp_path/'output';output.mkdir()
    meta=[]
    for state, inputs in panel.state_inputs(frozen):
        target = read_protein(state['source']['path'])
        coords = fx.trimer()
        if state['id']=='wt':
            n,_,a=coords['C'][0];coords['C'][0]=(n,state['chains'][-1][1][0],a)
        if state['id']=='peptidefree':del coords['C']
        coords[state['binder_chain']]=fx.binder('WYKLEVRA')
        pdb=fx.write_pdb(output/(state['id']+'.pdb'),coords)
        n=sum(len(s) for _,s in inputs['sequence_input']['chains']);count=len(inputs['sequence_input']['chains'])
        arrays=output/(state['id']+'.npz');np.savez(arrays,plddt_fraction=np.full(n,.8),pae=np.full((n,n),5.))
        assessment=output/(state['id']+'.json')
        assessment.write_text(json.dumps({'native_summary':{'iptm':.7,'ptm':.8,'ranking_score':.7,'has_clash':False,
            'chain_iptm':[.7]*count,'chain_ptm':[.8]*count,'chain_pair_iptm':np.full((count,count),.6).tolist()}}))
        for rank in range(5):
            meta.append({'target_state':state['id'],'model':MODEL,'seed':101,'native_sample_index':rank,
                'pdb':pdb.name,'confidence':arrays.name,'assessment':assessment.name,
                'files':{p.name:_sha(p) for p in (pdb,arrays,assessment)}})
    return SimpleNamespace(artifacts={'output_dir':str(output),'samples':json.dumps(meta)})


def record(frozen):
    return {'observation_id':'fixture','request_key':digest('request'),'request_identity_sha256':digest('identity'),
        'kind':'complex_prediction','protocol_id':panel.PID,'protocol_spec_sha256':protocols.spec_sha256(panel.PID),
        'molecule_key':digest('binder'),'input_ref':{},'frozen_input':frozen}
