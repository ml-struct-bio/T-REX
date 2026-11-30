"""Fixtures and helpers that ``test_mouse_diagnostic_chain_binding.py`` shares with other test modules."""

import hashlib
import json
from trex.observations.mouse import configured_target, diagnostic_binding
from trex.target_context import load_context
from trex.tests.fixtures.target_diagnostics_multichain import _atom


def _sha(sequence):
    return hashlib.sha256(sequence.encode()).hexdigest()


def _write(path, sequences, *, binder=False):
    names = dict(A='ALA', H='HIS', S='SER', T='THR', G='GLY', D='ASP', K='LYS')
    lines = []
    for k, (chain, sequence) in enumerate(sequences.items()):
        for i, aa in enumerate(sequence):
            lines.append(_atom(len(lines) + 1, 'CA', names[aa], chain, 25 + i,
                               (30 * k + 4 * i, 0., .2 * i * i), 'C'))
    if binder:
        for i, aa in enumerate('DG'):
            lines.append(_atom(len(lines) + 1, 'CA', names[aa], 'D', 1 + i,
                               (39.5 + 4 * i, 4., .8), 'C'))
    path.write_text('\n'.join(lines) + '\nTER\nEND\n')
    return path


def _fixture(tmp_path, *, longer=False, partial=False, reference='A'):
    human = {'A': 'AHH', 'B': 'ASTT' if longer else 'AST'}
    mouse = {'X': 'AHH', 'Y': 'AGGG' if longer else 'AGG'}
    hp = _write(tmp_path / 'human.pdb', human)
    mp = _write(tmp_path / 'mouse.pdb', mouse)
    design = _write(tmp_path / 'design.pdb', human, binder=True)
    pairs = tmp_path / 'pairs.json'
    pairs.write_text(json.dumps([[f'{h}{25+i}', f'{m}{25+i}']
        for h, m in [('A', 'X'), ('B', 'Y')]
        for i in range(1 if partial and h == 'B' else len(human[h]))]))
    binding = configured_target(human_pdb=hp, target_chains=['A', 'B'], config={
        'pdb': str(mp), 'correspondence': str(pairs), 'chain_map': {'A': 'X', 'B': 'Y'},
        'scope': 'heteromer_fixture', 'max_superposition_rmsd_A': 2., 'endpoint_pH': 7.4})
    target = {'sequence': human[reference], 'sequence_sha256': _sha(human[reference]),
        'residue_start': 25, 'chain_ids': ['A', 'B'], 'reference_chain': reference,
        'chain_sequences': [{'chain_id': c, 'sequence': s, 'sequence_sha256': _sha(s)}
                            for c, s in human.items()]}
    context = {'schema': 'trex.target-context', 'target': target, 'sources': {}, 'claims': [],
               'objectives': {'allocation': {'profile': 'su_per_worker_gpu_hour'},
                              'secondary_goals': [{'id': 'ortholog', 'description': 'Compare the configured ortholog.'}]},
               'diagnostics': {**diagnostic_binding(binding, target), 'enabled_groups': ['mouse_conservation']}}
    return binding, context, design


def _checked(tmp_path, context):
    path = tmp_path / 'context.json'
    path.write_text(json.dumps(context))
    return load_context(path)[0]
