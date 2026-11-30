import copy
import json
import pytest
from Bio.PDB import PDBParser, MMCIFIO
from trex.tests.fixtures.arcrefine_input import parent
from trex.arcrefine_input import build_input
from trex.arcrefine_output import read_official_output, canonical_pose
from trex.observations.structure import read_chains, sequence


from trex.tests.fixtures.arcrefine_output import native  # noqa: F401


def test_native_output_requires_new_canonical_evaluation(native,tmp_path):
    out,request,_=native
    parsed=canonical_pose(out,request,tmp_path/'child.pdb')
    assert parsed['canonical_credit']=='pending separate canonical evaluation'
    assert parsed['experimental_endpoints']=='unmeasured'
    assert parsed['parent_ref']==request['parent_ref']
    chains=read_chains(tmp_path/'child.pdb')
    # Native binder A has CA x=1, becomes D; target B has x=2, becomes A.
    assert chains['D'][0].ca[0]==1 and chains['A'][0].ca[0]==2
    assert 'plddt' not in parsed['native_metrics']


@pytest.mark.parametrize('delta',[
    {'fresh_prediction':False},{'optimized_sequence':'G'},
    {'prediction_chain_map':{'A':'A','B':'binder','C':'B','D':'C'}},
    {'fresh_binder_target_iptm':float('nan')}, {'parent_binder_target_iptm':True},
])
def test_reject_incomplete_or_misbound_outputs(native,delta):
    out,request,result=native
    (out/'result.json').write_text(json.dumps({**result,**delta}))
    with pytest.raises(ValueError):read_official_output(out,request)


def test_seed_or_target_changes_cannot_be_hidden(native):
    out,request,_=native
    changed=copy.deepcopy(request['official_config']);changed['seed']=1
    (out/'config.json').write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='seed'):read_official_output(out,request)
