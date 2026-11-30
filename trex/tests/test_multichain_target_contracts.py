"""Multichain target contracts: target-frame RMSD, chain boundaries, identity and hotspots."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from trex.af2_observation import recompute
from trex.af2_refilter_runner import restore_output_chain_boundaries
from trex.methods.contracts import complex_identity, target_identity, translate_hotspots
from trex.tests.fixtures.tranche_controller import write_pdb


def test_strict_rmsd_is_measured_in_the_target_frame():
    """canonical_af2_target_aligned reads the pose in the target frame.

    The binder here is displaced bodily by 20 A with its own shape intact. A self-aligned fit
    would score that 0 A -- it measures shape only and is blind to relocation. The target frame
    reads 20 A, and the shape-only value survives as the `self_aligned_scrmsd_ca` diagnostic.
    """
    from trex.af2_observation import self_aligned_scrmsd_ca
    target = np.array([[0,0,0],[4,0,0],[0,4,0]], dtype=float)
    binder = np.array([[0,0,4],[1,0,4],[0,1,4],[0,0,5]], dtype=float)
    ref = np.concatenate([target, binder])
    pred = ref.copy(); pred[3:] += [0,0,20]
    a = dict(reference_CA=ref,prediction_CA=pred,plddt_0_1=np.full(7,.92),pae_A=np.full((7,7),6.),
        seq_mask=np.ones(7),reference_CA_mask=np.ones(7),target_length=np.array(3))
    assert recompute(a)['binder_scrmsd_ca'] == pytest.approx(20.)
    # The self-aligned rule is still computable, as a diagnostic, and still reads 0.
    assert self_aligned_scrmsd_ca(a) == pytest.approx(0., abs=1e-8)
    assert recompute(a)['i_pae'] == pytest.approx(6/31)
    a['prediction_CA'][4] += [8,0,0]
    assert recompute(a)['binder_scrmsd_ca'] > 1.5


def test_export_boundaries_use_actual_order_not_identical_sequences():
    model = SimpleNamespace(_pdb={'idx':{'chain':np.array(list('AAABBBCCCDD'))}},
        _target_len=9,_binder_len=2,_lengths=[9,2])
    assert restore_output_chain_boundaries(model,'A,B,C','D') == [3,3,3,2]
    assert model._lengths == [9,2]
    wrong=copy.deepcopy(model); wrong._pdb['idx']['chain'][3]='C'
    with pytest.raises(ValueError): restore_output_chain_boundaries(wrong,'A,B,C','D')


def test_multichain_target_identity_and_hotspot_flattening(tmp_path):
    p=tmp_path/'trimer.pdb'; write_pdb(p)
    lines=p.read_text().splitlines()
    a=[s for s in lines if s.startswith('ATOM') and s[21]=='A']
    b=[s for s in lines if s.startswith('ATOM') and s[21]=='B']
    p.write_text('\n'.join(a+[s[:21]+'B'+s[22:] for s in a]+[s[:21]+'C'+s[22:] for s in a]+[s[:21]+'D'+s[22:] for s in b])+ '\nEND\n')
    target=target_identity(p,['A','B','C'])
    parts=target['sequence'].split('|')
    assert len(parts)==3 and len(set(parts))==1
    first=target['chains'][0]['residue_numbers'][0]
    assert translate_hotspots([f'C{first}'],target)==[parts[0][0]+str(2*len(parts[0])+1)]
    identity=complex_identity(p,target['sequence'])
    assert identity['binder_chain']=='D' and identity['target_chains']==['A','B','C']
    with pytest.raises(ValueError): complex_identity(p,'|'.join(parts[:2]))


def test_pxdesign_trimer_preserves_chain_msa_and_hotspots(tmp_path):
    from trex.methods.catalog import import_plugin
    native = import_plugin('trex_pxdesign.native')
    p = tmp_path/'target.pdb'; write_pdb(p)
    atoms = [s for s in p.read_text().splitlines() if s.startswith('ATOM') and s[21]=='A']
    p.write_text('\n'.join(s[:21]+c+s[22:] for c in 'ABC' for s in atoms)+'\nEND\n')
    target = target_identity(p, list('ABC')); target['file'] = p.name
    number = target['chains'][0]['residue_numbers'][0]
    hotspots = [f'A{number}', f'C{number}']
    # The pinned target MSA declares its mode; here an explicit query-only fallback.
    (tmp_path/'msa').mkdir()
    for name in ('pairing.a3m', 'non_pairing.a3m'):
        (tmp_path/'msa'/name).write_text('>query\n' + target['chains'][0]['sequence'] + '\n')
    from trex_pxdesign.msa import sequence_key
    sequence = target['chains'][0]['sequence']
    key = sequence_key(sequence)
    record = {'sequence': sequence, 'msa_dir': str(tmp_path/'msa')}
    launch = dict(target=target, runtime={'target_msas': {key: record}}, hotspots_author=hotspots,
                  hotspots_sequence=translate_hotspots(hotspots,target), length_range=[80,80],count=1,seed=1)
    with pytest.raises(ValueError, match='msa_mode'):
        native.prepare_input(tmp_path, launch)  # an undeclared MSA mode is never inferred
    assert not (tmp_path/'pxdesign_input.yaml').exists()  # refused before any input is written
    record['msa_mode'] = 'query_only_fallback'
    native.prepare_input(tmp_path, launch)
    text = (tmp_path/'pxdesign_input.yaml').read_text()
    assert all(f'    {c}:' in text for c in 'ABC')
    assert text.count('hotspots:') == 2 and text.count('msa:') == 3
    metadata = json.loads((tmp_path/'pxdesign_input_metadata.json').read_text())
    assert metadata['msa_provenance']['target_msas'][key]['msa_mode'] == 'query_only_fallback'
    assert metadata['msa_provenance']['target_msas'][key]['sequence_counts'] == {'pairing.a3m': 1, 'non_pairing.a3m': 1}
    assert set(metadata['target_msas']) == set('ABC')
    assert all(row['sequence'] == sequence for row in metadata['target_msas'].values())
    launch['hotspots_sequence'][1] = launch['hotspots_sequence'][0]
    with pytest.raises(ValueError, match='mapping'): native.prepare_input(tmp_path, launch)


def test_bc2_trimer_identity_and_explicit_sites(tmp_path):
    from trex.methods.catalog import import_plugin
    adapter = import_plugin('trex_bindcraft2.adapter')
    p = tmp_path/'target.pdb'; write_pdb(p)
    atoms = [s for s in p.read_text().splitlines() if s.startswith('ATOM') and s[21]=='A']
    atoms = [s[:12]+f'{atom:^4s}'+s[16:] for s in atoms for atom in ('N','CA','C')]
    p.write_text('\n'.join(s[:21]+c+s[22:] for c in 'ABC' for s in atoms)+'\nEND\n')
    identity = adapter.input_identity(p,'A,B,C')
    assert len(identity['chains']) == 3
    first = identity['chains'][0]['residue_numbers'][0]
    assert adapter._tokens([f'C{first}'],identity) == [f'C{first}']
    with pytest.raises(ValueError): adapter._tokens([f'D{first}'],identity)


def test_esm_design_overlay_must_be_hash_bound(tmp_path):
    from trex.methods.catalog import import_plugin
    adapter = import_plugin('trex_esmfold2.adapter')
    overlay = tmp_path/'overlay.py'; overlay.write_text('x=1\n')
    with pytest.raises(ValueError, match='overlay'):
        adapter.validate_assets({'assets':{}, 'design_source_overlay':str(overlay)},'esmfold2_design')
