"""Ortholog diagnostics must retain the executable target's chain correspondence."""
import hashlib
import json

import pytest

from trex.observations.mouse import configured_target, diagnostic_binding, prepare_configured_pose
from trex.target_context import load_context
from trex.target_diagnostics import geometry
from trex.tests.fixtures.target_diagnostics_multichain import _atom


from trex.tests.fixtures.mouse_diagnostic_chain_binding import _sha, _write, _fixture, _checked  # noqa: F401


@pytest.mark.parametrize('longer,reference', [(False, 'A'), (True, 'A'), (False, 'B')])
def test_nonreference_chain_uses_its_own_mouse_residues(tmp_path, longer, reference):
    binding, context, design = _fixture(tmp_path, longer=longer, reference=reference)
    pose = prepare_configured_pose(design_pdb=design,
        design_chain_map={'target_chains': ['A', 'B'], 'binder_chain': 'D'},
        binding=binding, out_pdb=tmp_path / 'mouse_pose.pdb')
    assert pose['rmsd_A'] < 1e-6  # Executable correspondence was already correct.
    context = _checked(tmp_path, context)
    _, metrics, detail = geometry(design, context)
    assert 'B:27' in detail['target_contact_reference_positions_5A']
    assert metrics['human_mouse_interface_alignment_coverage'] == 1.
    assert metrics['human_mouse_interface_identity'] == 0.
    assert metrics['human_mouse_contact_pair_weighted_identity'] == 0.
    assert {'human_position': 'B:27', 'human': 'T', 'mouse': 'G'} in detail['interface_substitutions_or_gaps']
    # Chain labels/order in native output are not campaign chain identifiers.
    rows = design.read_text().splitlines()
    renamed = tmp_path / 'renamed.pdb'
    renamed.write_text('\n'.join(line[:21] + {'A': 'Z', 'B': 'X', 'D': 'Q'}[line[21]] + line[22:]
        for chain in ('D', 'B', 'A') for line in rows
        if line.startswith('ATOM') and line[21] == chain) + '\nEND\n')
    assert geometry(renamed, context)[1] == metrics


def test_explicit_gap_on_one_chain_is_not_filled_from_another_chain(tmp_path):
    _, context, design = _fixture(tmp_path, partial=True)
    _, metrics, detail = geometry(design, _checked(tmp_path, context))
    assert metrics['human_mouse_interface_alignment_coverage'] == 0.
    assert metrics['human_mouse_interface_identity'] == 0.
    assert detail['interface_substitutions_or_gaps'] == [
        {'human_position': 'B:27', 'human': 'T', 'mouse': None}]


def test_legacy_reference_mouse_is_not_assigned_to_a_different_human_chain(tmp_path):
    _, context, design = _fixture(tmp_path)
    context['diagnostics'] = {'enabled_groups': ['mouse_conservation'], 'mouse_sequence': 'AHH', 'mouse_sequence_sha256': _sha('AHH')}
    _, metrics, detail = geometry(design, _checked(tmp_path, context))
    assert metrics['human_mouse_interface_alignment_coverage'] == 0.
    assert detail['interface_substitutions_or_gaps'] == [
        {'human_position': 'B:27', 'human': 'T', 'mouse': None}]


def test_configured_homomer_preserves_legacy_mouse_metrics(tmp_path):
    from trex.tests.fixtures.target_diagnostics_multichain import _complex, _context
    context = _context(tmp_path)
    design = _complex(tmp_path / 'homomer.pdb')
    before = geometry(design, context)[1]
    mp = _write(tmp_path / 'mouse.pdb', dict(X='AKH', Y='AKH', Z='AKH'))
    pairs = tmp_path / 'pairs.json'
    pairs.write_text(json.dumps([[f'{h}{p}', f'{m}{p}'] for h, m in zip('ABC', 'XYZ')
                                for p in (25, 26, 27)]))
    binding = configured_target(human_pdb=design, target_chains=list('ABC'), config={
        'pdb': str(mp), 'correspondence': str(pairs), 'chain_map': dict(zip('ABC', 'XYZ')),
        'scope': 'homomer_fixture', 'max_superposition_rmsd_A': 2., 'endpoint_pH': 7.4})
    context['diagnostics'].update(diagnostic_binding(binding, context['target']))
    assert geometry(design, _checked(tmp_path, context))[1] == before


@pytest.mark.parametrize('corruption', ['missing_chain', 'hash', 'human_index', 'mouse_index', 'null_mapping'])
def test_mouse_chain_binding_is_validated_before_diagnostic_use(tmp_path, corruption):
    _, context, _ = _fixture(tmp_path)
    chains = context['diagnostics']['mouse_by_chain']
    if corruption == 'missing_chain':
        del chains['B']
    elif corruption == 'hash':
        chains['B']['mouse_sequence'] = 'AHH'
    elif corruption == 'null_mapping':
        chains['B']['mouse_residue_mapping'] = None
    else:
        chains['B']['mouse_residue_mapping'] = {'3': 2} if corruption == 'human_index' else {'2': 3}
    with pytest.raises(ValueError, match='Mouse|mouse'):
        _checked(tmp_path, context)


def test_binding_checks_nonreference_human_chain_sequence(tmp_path):
    from trex.observations.structure import StructureMappingError
    binding, context, _ = _fixture(tmp_path)
    context['target']['chain_sequences'][1].update(sequence='AGG', sequence_sha256=_sha('AGG'))
    with pytest.raises(StructureMappingError, match='chains differ'):
        diagnostic_binding(binding, context['target'])


def test_indistinguishable_human_copies_do_not_guess_different_mouse_maps(tmp_path):
    from trex.tests.fixtures.target_diagnostics_multichain import _complex, _context
    context = _context(tmp_path)
    design = _complex(tmp_path / 'homomer.pdb')
    # One physical counterpart has a different reviewed map. Human sequences
    # alone cannot identify that copy after a native output permutes its chains.
    context['diagnostics'] = {'enabled_groups': ['mouse_conservation'], 'mouse_by_chain': {
        c: {'mouse_sequence': s, 'mouse_sequence_sha256': _sha(s),
            'mouse_residue_mapping': {'0': 0, '1': 1, '2': 2}}
        for c, s in dict(A='AHH', B='AKK', C='AHH').items()}}
    _, metrics, detail = geometry(design, _checked(tmp_path, context))
    assert metrics['human_mouse_interface_alignment_coverage'] == 0.
    assert all(row['mouse'] is None for row in detail['interface_substitutions_or_gaps'])
