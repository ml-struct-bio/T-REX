"""A synthetic audited AF2 report under the binder-aligned canonical profile (shared test fixture)."""

import json
import numpy as np
import pytest
from trex.af2_observation import recompute, save_observation, file_sha256, json_sha256
from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE as V2
from trex.tests.fixtures.af2_observation_target_frame_rmsd import _arrays, _c3_trimer, _binder


def displaced():
    ref = np.round(np.concatenate([_c3_trimer(), _binder()]), 3)
    pred = ref.copy(); pred[72:] += [0, 0, 20]
    a = _arrays(ref, pred, 72)
    a['plddt_0_1'][:] = .95
    a['pae_A'][:] = 6.
    return a


@pytest.fixture
def report(tmp_path):
    from trex.af2_protocol import refilter_protocol, protocol_hash
    a = displaced(); n = len(a['reference_CA'])
    def write(path, coords):
        lines=[]
        for i, xyz in enumerate(coords):
            chain, pos = (chr(65+i//24), i%24+1) if i<72 else ('D', i-71)
            name='ALA' if i<72 else 'TRP'
            lines.append(f'ATOM  {i+1:5d}  CA  {name:3s} {chain}{pos:4d}    '
                f'{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 95.00           C')
        path.write_text('\n'.join(lines)+'\nEND\n')
    source=tmp_path/'input.pdb'; pred=tmp_path/'prediction.pdb'
    write(source,a['reference_CA']); write(pred,a['prediction_CA'])
    ref37=np.zeros((n,37,3)); ref37[:,1]=a['reference_CA']
    pred37=np.zeros((n,37,3)); pred37[:,1]=a['prediction_CA']
    mask=np.zeros((n,37)); mask[:,1]=1
    native=recompute(a); native['binder_scrmsd_ca']=20.
    audit=save_observation(aux=dict(plddt=a['plddt_0_1'],pae=a['pae_A'],atom_positions=pred37,i_ptm=.81),
        inputs=dict(seq_mask=a['seq_mask'],batch=dict(all_atom_positions=ref37,all_atom_mask=mask)),
        target_length=72,input_pdb=source,reference_pdb=source,target_chains='A,B,C',binder_chain='D',
        out_dir=tmp_path,native_metrics=native,prediction_frame='native_target_aligned',observation_profile=V2)
    protocol=refilter_protocol('af2_refold',model_names=['model_1_multimer_v3'],num_recycles=3,use_initial_guess=True)
    identity=dict(input_sha256=file_sha256(source),seed=0,target_chain='A,B,C',binder_chain='D',
        observation_profile=V2,metric_reference_sha256=file_sha256(source))
    provenance=dict(weights={'fixture':{'sha256':'synthetic'}},source_files={'fixture':'synthetic'},runner_files={'fixture':'synthetic'})
    body=dict(input_pdb=str(source),target_chain='A,B,C',binder_chain='D',metric_audit=audit,
        observation_profile=V2,native_metrics=native,metrics=dict(audit['metrics'],iptm=.81,
            predicted_pdb=str(pred),model_names=['model_1_multimer_v3']),execution_input=identity,
        scoring_protocol=protocol,scoring_protocol_sha256=protocol_hash(protocol),prediction_sha256=file_sha256(pred),
        evaluator_provenance=provenance,evaluator_provenance_sha256=json_sha256(provenance))
    (tmp_path/'af2_expected_protocol.json').write_text(json.dumps(protocol))
    (tmp_path/'af2_expected_input.json').write_text(json.dumps(identity))
    return body
