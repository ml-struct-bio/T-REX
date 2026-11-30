"""Fixtures and helpers that ``test_arcrefine_output.py`` shares with other test modules."""

import json
import pytest
from Bio.PDB import PDBParser, MMCIFIO
from trex.tests.fixtures.arcrefine_input import parent
from trex.arcrefine_input import build_input


@pytest.fixture
def native(tmp_path,parent):
    request=build_input(**parent)
    out=tmp_path/'output';out.mkdir()
    (out/'config.json').write_text(json.dumps(request['official_config']))
    (out/'optimized.fasta').write_text('>child\nA\n')
    result={'fresh_prediction':True,'optimized_sequence':'A',
        'prediction_chain_map':{'A':'binder','B':'A','C':'B','D':'C'},
        'parent_binder_target_iptm':.6,'fresh_binder_target_iptm':.7}
    (out/'result.json').write_text(json.dumps(result))
    writer=MMCIFIO();writer.set_structure(PDBParser(QUIET=True).get_structure('native',parent['parent_pdb']))
    writer.save(str(out/'fresh_prediction.cif'))
    return out,request,result
