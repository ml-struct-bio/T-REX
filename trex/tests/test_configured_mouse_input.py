"""Explicit ortholog pairs replace shared author numbering on the common path."""
import json

import numpy as np
import pytest

from trex.observations import mouse
from trex.observations.structure import StructureMappingError, read_chains
from trex.tests.fixtures import observation_structures as fx


from trex.tests.fixtures.configured_mouse_input import _inputs  # noqa: F401


def test_configured_mouse_pose_uses_explicit_pairs_and_preserves_binder(tmp_path):
    hp, mp, design, pairs = _inputs(tmp_path)
    binding = mouse.configured_target(human_pdb=hp, target_chains=['A'], config={
        'pdb': str(mp), 'correspondence': str(pairs), 'scope': 'mouse_test_scope',
        'chain_map': {'A': 'X'}, 'max_superposition_rmsd_A': .5, 'endpoint_pH': 7.4})
    result = mouse.prepare_configured_pose(
        design_pdb=design, design_chain_map={'target_chains': ['T'], 'binder_chain': 'B'},
        binding=binding, out_pdb=tmp_path / 'out.pdb')
    assert result['paired_ca_atoms'] == len(fx.TARGET_SEQUENCE)
    assert result['correspondence_rule'] == 'explicit_target_residue_pairs_v1'
    before, after = read_chains(design), read_chains(tmp_path / 'out.pdb')
    assert ''.join(r.aa for r in after['A']) == fx.MOUSE_SEQUENCE
    assert np.array_equal([r.ca for r in before['B']], [r.ca for r in after[result['binder_chain']]])
    assert binding['target_profile']['species'] == 'mouse'
    assert binding['target_profile']['scope'] == 'mouse_test_scope'
    diagnostics = mouse.diagnostic_binding(binding, {'sequence': fx.TARGET_SEQUENCE})
    assert diagnostics['mouse_sequence'] == fx.MOUSE_SEQUENCE
    assert diagnostics['mouse_residue_mapping'] == {str(i): i for i in range(len(fx.TARGET_SEQUENCE))}


def test_configured_mouse_mapping_change_is_not_reused(tmp_path):
    hp, mp, design, pairs = _inputs(tmp_path)
    binding = mouse.configured_target(human_pdb=hp, target_chains=['A'], config={
        'pdb': str(mp), 'correspondence': str(pairs), 'scope': 'mouse_test_scope',
        'chain_map': {'A': 'X'}, 'max_superposition_rmsd_A': .5, 'endpoint_pH': 7.4})
    pairs.write_text('[]')
    with pytest.raises(StructureMappingError, match='changed'):
        mouse.prepare_configured_pose(design_pdb=design,
            design_chain_map={'target_chains': ['T'], 'binder_chain': 'B'},
            binding=binding, out_pdb=tmp_path / 'out.pdb')


def test_configured_mouse_requires_a_mapping_not_same_number_guess(tmp_path):
    hp, mp, _, pairs = _inputs(tmp_path)
    pairs.write_text(json.dumps([['A189', 'X191'], ['A189', 'X192']]))
    with pytest.raises(StructureMappingError, match='one-to-one'):
        mouse.configured_target(human_pdb=hp, target_chains=['A'], config={
            'pdb': str(mp), 'correspondence': str(pairs), 'scope': 'mouse_test_scope',
            'chain_map': {'A': 'X'}, 'max_superposition_rmsd_A': .5, 'endpoint_pH': 7.4})


def test_common_mouse_request_freezes_the_same_binder_and_explicit_target(tmp_path):
    from pathlib import Path
    from types import SimpleNamespace
    import shutil
    from trex.af2_observation import file_sha256
    from trex.identity import pose_identity
    from trex.observations import requests, protocols
    hp, mp, design, pairs = _inputs(tmp_path)
    binding = mouse.configured_target(human_pdb=hp, target_chains=['A'], config={
        'pdb': str(mp), 'correspondence': str(pairs), 'scope': 'test_ortholog',
        'chain_map': {'A': 'X'}, 'max_superposition_rmsd_A': .5, 'endpoint_pH': 7.0})
    identity = pose_identity(design, target_chains=['T'], binder_chain='B')
    def freeze(path):
        dest = tmp_path / (file_sha256(Path(path)) + Path(path).suffix)
        shutil.copy2(path, dest)
        return dest
    adapter = SimpleNamespace(archive=SimpleNamespace(root=tmp_path / 'archive'),
        target=SimpleNamespace(chain_ids=['A']), config={'canonical_evaluation_attempt_cap_s': 180}, evaluator={}, _freeze=freeze)
    row = {'molecule_key': identity['molecule_key'], 'frozen_input': {
        'path': str(design), 'file_sha256': file_sha256(design),
        'reference_path': str(design), 'reference_sha256': file_sha256(design),
        'pose_sha256': identity['pose_sha256'], 'chain_map': {'target_chains': ['T'], 'binder_chain': 'B'}}}
    pid = 'mouse_af2_refold'
    out = requests._mouse(adapter, {}, {}, row, {'protocol_id': pid}, {
        'config': {'target_binding': binding}, 'protocol_spec_sha256': protocols.spec_sha256(pid)})
    assert out['frozen']['identity']['molecule_key'] == row['molecule_key']
    assert out['frozen']['endpoint_pH'] == 7.0
    assert out['frozen']['axes_profile'] == 'canonical_af2_binder_aligned'
    assert out['frozen']['target_profile']['species'] == 'mouse'
    assert Path(out['frozen']['initial_pose_receipt']['path']).exists()


def test_common_mouse_has_a_native_qualification_scope():
    from pathlib import Path
    from trex.qualification.scopes import observation_scope
    roots, data = observation_scope(Path(__file__).resolve().parents[2], 'mouse_af2_refold')
    assert 'trex.observations.mouse' in roots
    assert 'trex.af2_refilter_runner' in roots
    assert 'trex/data/config/trex/observation_protocols_v2.json' in data


def test_mouse_diagnostic_does_not_fill_unmapped_contacts_with_a_new_alignment(tmp_path):
    from trex.target_diagnostics import geometry
    from trex.target_context import load_context
    from trex.tests.fixtures.target_diagnostics_multichain import _context, _complex
    context = _context(tmp_path)
    complex_path = _complex(tmp_path / 'complex.pdb')
    assert geometry(complex_path, context)[1]['human_mouse_interface_alignment_coverage'] == 1.
    # Only residue 0 has reviewed correspondence; the contacted H27 is unpaired.
    context['diagnostics']['mouse_residue_mapping'] = {'0': 0}
    config = tmp_path / 'explicit-context.json'
    config.write_text(json.dumps(context))
    bound = load_context(config)[0]
    _, metrics, detail = geometry(complex_path, bound)
    assert metrics['human_mouse_interface_alignment_coverage'] == 0.
    assert any(p['human_position'] == 'B:27' and p['mouse'] is None
               for p in detail['interface_substitutions_or_gaps'])
