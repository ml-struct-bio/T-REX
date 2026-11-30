"""Fixtures and helpers that ``test_protenix_method.py`` shares with other test modules."""

from trex.methods.catalog import definition_for
import hashlib
import numpy as np
import pytest
from Bio.PDB import MMCIFIO
from trex_protenix.constants import PROTENIX_PROTOCOL
from trex.methods.contracts import digest, read_protein, sha256, target_identity, write_json
from trex_protenix.native import prepare_input
from trex.output_parsers import ParserContext
from trex.tests.fixtures.evidence_methods import pdb_file


@pytest.fixture
def native(tmp_path):
    target = pdb_file(tmp_path / 'target.pdb', False)
    parent = pdb_file(tmp_path / 'parent.pdb')
    msa = tmp_path / 'reference.a3m'
    msa.write_text('>query\nAHH\n>homolog\nA-H\n')
    runtime = {'target_msas': {hashlib.sha256(b'AHH').hexdigest(): str(msa)}}
    protocol = {'family': 'protenix_v2', 'fold_settings': PROTENIX_PROTOCOL}
    launch = {'family': 'protenix_v2', 'candidate_id': 'candidate1', 'target_id': 'toy', 'runtime': runtime, 'target': {**target_identity(target, 'A'), 'file': target.name}, 'parent': {'file': parent.name, 'sha256': sha256(parent), 'binder_sequence': 'KG', 'result_id': 'parent1'}, 'seed': 17, 'count': 1, 'protocol': protocol, 'protocol_sha256': digest(protocol)}
    launch['input_files'] = prepare_input(tmp_path, launch)
    definition = definition_for('protenix_v2')
    launch.update(method_provider=definition.provider, method_definition=definition.spec)
    write_json(tmp_path / 'launch.json', launch)
    folder = tmp_path / 'native/trex_parent/seed_17/predictions'
    folder.mkdir(parents=True)
    confidence = {'token_asym_id': [0, 0, 0, 1, 1], 'atom_to_token_idx': list(range(5)), 'atom_plddt': [0.8] * 5, 'token_pair_pae': np.ones((5, 5)).tolist()}
    for rank in range(5):
        cif = folder / f'trex_parent_sample_{rank}.cif'
        writer = MMCIFIO()
        writer.set_structure(read_protein(parent))
        writer.save(str(cif))
        write_json(folder / f'trex_parent_full_data_sample_{rank}.json', confidence)
        write_json(folder / f'trex_parent_summary_confidence_sample_{rank}.json', {'iptm': 0.8 - rank * 0.01, 'ptm': 0.9, 'ranking_score': 0.9 - rank * 0.01, 'has_clash': False, 'num_recycles': 10})
    context = ParserContext('toy', 'rb', 'candidate1', ['candidate1', 'parent1'], 'protenix_v2')
    return (tmp_path, launch, context, folder)
