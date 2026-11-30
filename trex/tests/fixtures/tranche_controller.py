"""Fixtures and helpers that ``test_tranche_controller.py`` shares with other test modules."""

from trex.schemas import ActionCandidate
import time
import pytest
from trex.archive import Archive
from trex.af2_observation import file_sha256
from trex.execution.tranche_controller import TrancheController
from trex.identity import digest
from trex.output_identity import chain_sequences
from trex.schemas import ActionCandidate, ResultRecord, TargetConstraint
from trex.tests.fixtures.fake_generator_plugin import register as register_fake_generator


def write_pdb(path, binder='TRP', *, shift=0):
    rows = [('A', 1, 'ALA', (0, 0, 0)), ('A', 2, 'GLY', (2, 0, 0)), ('A', 3, 'CYS', (0, 3, 0)), ('B', 1, binder, (0, 0, 4)), ('B', 2, 'TYR', (2, 2, 5))]
    lines = [f'ATOM  {i:5d}  CA  {aa:3s} {c}{r:4d}    {x + shift:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00           C  \n' for (i, (c, r, aa, (x, y, z))) in enumerate(rows, 1)]
    path.write_text(''.join(lines) + 'END\n')


@pytest.fixture
def bridge(tmp_path, request, monkeypatch):
    pdb = tmp_path / 'parent.pdb'
    write_pdb(pdb)
    target_pdb = tmp_path / 'target.pdb'
    target_pdb.write_text(''.join((line for line in pdb.read_text().splitlines(True) if line.startswith('ATOM') and line[21] == 'A')) + 'END\n')
    target = TargetConstraint('target_frame_test', 'receptor', chain_ids=['A'])
    mapping = [{'pdb': ['A', n, '', aa], 'canonical': n} for (n, aa) in enumerate(['ALA', 'GLY', 'CYS'], 1)]
    config = {'schema': 'trex.tranche-controller', 'mode': 'fixed_qualification', 'total_gpu_h': 10.0, 'canonical_evaluation_attempt_cap_s': 60, 'target_profile': {'target_id': target.target_id, 'target_chains': ['A'], 'scope': 'fixture', 'structure_sha256': file_sha256(target_pdb), 'sequence_sha256': digest({'A': list(chain_sequences(target_pdb)['A'])}), 'residue_mapping': mapping, 'mapping_sha256': digest(mapping)}, 'evaluator_profile': {f'{k}_sha256': digest(k) for k in ['revision', 'weights', 'settings']}}
    if hasattr(request, 'param'):
        config['observation_profile'] = request.param
        monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', request.param)
    archive = Archive(tmp_path / 'archive')
    controller = TrancheController(archive, target=target, target_pdb=target_pdb, config=config)
    controller.ledger.qualify_evaluator(receipt_sha256=digest('fixture_only'), healthy=True)
    register_fake_generator(monkeypatch)
    candidate = ActionCandidate(candidate_id='g', parent_result_id=None, method_family='fake_generator', config_delta={'resource_lease': {'max_worker_gpu_h': 0.1, 'lease_expires_at': time.time() + 600}}, hypothesis_refs=[])
    archive.append(candidate)
    controller.reserve_candidates([candidate], request_id='wave')
    return (controller, candidate, pdb)


def add_final(bridge, rid='r', *, status='accepted', path=None, ordinal=0):
    (controller, candidate, pdb) = bridge
    record = ResultRecord(rid, [candidate.candidate_id], controller.target.target_id, 'fake_generator',  {},   0.001, 'ok', {'native_outcome': status, 'final_emission_ordinal': str(ordinal)}, {'pdb_path': str(path or pdb)})
    controller.archive.append(record)
    return record
