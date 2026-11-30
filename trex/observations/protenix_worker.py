"""Invoke unchanged official Protenix; preserve native samples and confidence."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from ..identity import atomic_json
from ..methods.contracts import read_protein, residues, sequence
from . import protocols
from .backends import _sha
from .protenix import validate_runtime


def predictor_arguments(launch, model):
    pid = launch['protocol_id']
    if protocols.spec_sha256(pid) != launch['protocol_spec_sha256']:
        raise ValueError('Protenix protocol changed after admission')
    spec = protocols.spec(pid)
    settings = spec['predictor']['models'][model]
    return ['--model_name', model, '--model.N_cycle', str(settings['cycles']),
            '--sample_diffusion.N_step', str(settings['diffusion_steps']),
            '--sample_diffusion.N_sample', str(spec['samples_per_seed']),
            '--need_atom_confidence', 'true', '--use_msa', 'true', '--use_template', 'false',
            '--sorted_by_ranking_score', 'true']


def prepare_input(root, frozen):
    runtime = frozen['predictor_runtime']
    proteins = []
    for index, (label, seq) in enumerate(frozen['sequence_input']['chains']):
        path = root / f'chain_{index}.a3m'
        if label == frozen['binder_chain']:
            path.write_text('>query\n' + seq + '\n')
        else:
            source = runtime['target_msas'][hashlib.sha256(seq.encode()).hexdigest()]
            path.write_bytes(Path(source).read_bytes())
        proteins.append({'proteinChain': {'count': 1, 'sequence': seq, 'unpairedMsaPath': str(path)}})
    path = root / 'input.json'
    atomic_json(path, [{'name': 'trex_observation', 'sequences': proteins}])
    return path


def normalize_output(cif, confidence, summary, frozen, settings, output):
    """Validate official chain/token/atom partition; only normalize PDB labels."""
    from Bio.PDB import PDBIO, Structure, Model, Chain
    expected = frozen['sequence_input']['chains']
    native = read_protein(cif)
    chains = [chain for chain in native if residues(chain)]
    if [sequence(chain) for chain in chains] != [seq for _, seq in expected]:
        raise ValueError('Official Protenix output changed physical chain count/order/sequence')
    lengths = [len(seq) for _, seq in expected]
    n = sum(lengths)
    asym = np.asarray(confidence['token_asym_id'])
    if not np.array_equal(asym, np.repeat(np.arange(len(chains)), lengths)):
        raise ValueError('Protenix confidence token/chain order mismatch')
    mapping = np.asarray(confidence['atom_to_token_idx'])
    expected_mapping = [i for i, (residue, _) in enumerate(row for chain in chains for row in residues(chain))
                        for _ in residue]
    if not np.array_equal(mapping, expected_mapping):
        raise ValueError('Protenix confidence atom/token order mismatch')
    atoms = np.asarray(confidence['atom_plddt'], dtype=float)
    pae = np.asarray(confidence['token_pair_pae'], dtype=float)
    if (atoms.shape != mapping.shape or not np.isfinite(atoms).all() or ((atoms < 0) | (atoms > 1)).any()
            or pae.shape != (n, n) or not np.isfinite(pae).all() or (pae < 0).any()):
        raise ValueError('Invalid Protenix confidence units/shape/finiteness')
    mapping = mapping.astype(int)
    counts = np.bincount(mapping, minlength=n)
    if len(counts) != n or (counts == 0).any():
        raise ValueError('Protenix residue confidence coverage incomplete')
    fractions = np.bincount(mapping, weights=atoms, minlength=n) / counts
    for key in ('iptm', 'ptm'):
        value = summary[key]
        if type(value) not in (float, int) or not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('Invalid official Protenix confidence fraction: ' + key)
    if summary.get('num_recycles') != settings['cycles'] or type(summary.get('has_clash')) is not bool:
        raise ValueError('Protenix recycle count or native clash flag mismatch')
    score = summary['ranking_score']
    if type(score) not in (float, int) or not np.isfinite(score):
        raise ValueError('Invalid Protenix native ranking score')
    for key in ('chain_iptm', 'chain_ptm', 'chain_plddt', 'chain_pair_iptm', 'chain_pair_iptm_global'):
        if key in summary:
            value = np.asarray(summary[key], dtype=float)
            shape = (len(chains), len(chains)) if key.startswith('chain_pair') else (len(chains),)
            if value.shape != shape or not np.isfinite(value).all() or ((value < 0) | (value > 1)).any():
                raise ValueError('Invalid official Protenix chain confidence: ' + key)
    structure = Structure.Structure('prepared')
    normalized = Model.Model(0)
    structure.add(normalized)
    for chain, (label, _) in zip(chains, expected):
        if not isinstance(label, str) or len(label) != 1:
            raise ValueError('Prepared PDB chain label must be one character')
        copied = Chain.Chain(label)
        normalized.add(copied)
        for number, (residue, _) in enumerate(residues(chain), 1):
            row = residue.copy()
            row.id = (' ', number, ' ')
            copied.add(row)
    writer = PDBIO()
    writer.set_structure(structure)
    writer.save(str(output))
    return fractions, pae


def run(launch_path):
    launch_path = Path(launch_path).resolve()
    root = launch_path.parent
    launch = json.loads(launch_path.read_text())
    frozen = launch['frozen']
    if 'target_panel' in frozen:
        from .target_panel import run_panel
        return run_panel(launch_path, launch, run)
    runtime = validate_runtime(frozen['predictor_runtime'], frozen['sequence_input'], frozen['sample_models'],
                               protocol_id=launch['protocol_id'])
    source = prepare_input(root, frozen)
    input_files = {str(path.relative_to(root)): _sha(path) for path in [source, *root.glob('chain_*.a3m')]}
    samples = []
    receipt = {'launch_sha256': _sha(launch_path), 'samples': samples}
    spec = protocols.spec(launch['protocol_id'])
    for model in frozen['sample_models']:
        settings = spec['predictor']['models'][model]
        for seed in frozen['sample_seeds']:
            out = root / model / f'seed_{seed}'
            args = [runtime['python'], str(Path(runtime['repo']) / 'runner/inference.py'),
                    '--input_json_path', str(source), '--dump_dir', str(out), '--seeds', str(seed),
                    '--load_checkpoint_dir', str(Path(runtime['checkpoints'][model]).parent),
                    *predictor_arguments(launch, model)]
            command = root / f'{model}_{seed}_command.json'
            atomic_json(command, {'argv': args, 'protocol_spec_sha256': launch['protocol_spec_sha256']})
            with (root / f'{model}_{seed}.log').open('w') as log:
                subprocess.run(args, cwd=runtime['repo'], stdout=log, stderr=subprocess.STDOUT, check=True)
            directory = out / 'trex_observation' / f'seed_{seed}' / 'predictions'
            expected = {f'trex_observation_sample_{rank}.cif' for rank in range(spec['samples_per_seed'])}
            if {path.name for path in directory.glob('*.cif')} != expected:
                raise ValueError('Protenix native sample ensemble incomplete/unexpected')
            scores = []
            for rank in range(spec['samples_per_seed']):
                cif = directory / f'trex_observation_sample_{rank}.cif'
                full = directory / f'trex_observation_full_data_sample_{rank}.json'
                summary_file = directory / f'trex_observation_summary_confidence_sample_{rank}.json'
                confidence, summary = json.loads(full.read_text()), json.loads(summary_file.read_text())
                stem = f'{model}_{seed}_{rank}'
                pdb = root / (stem + '.pdb')
                fractions, pae = normalize_output(cif, confidence, summary, frozen, settings, pdb)
                arrays = root / (stem + '.npz')
                np.savez_compressed(arrays, plddt_fraction=fractions, pae=pae)
                assessment = root / (stem + '.json')
                atomic_json(assessment, {'metrics': {'protenix_iptm': summary['iptm'], 'protenix_ptm': summary['ptm']},
                    'native_summary': summary, 'model': model, 'seed': seed, 'native_sample_index': rank,
                    'sample_meaning': 'official confidence-ranked pose within one molecule/seed ensemble; no SU',
                    'binder_msa': 'single_sequence', 'templates_used': False})
                paths = [pdb, arrays, assessment, cif, full, summary_file, command]
                files = {**input_files, **{str(path.relative_to(root)): _sha(path) for path in paths}}
                samples.append({'seed': seed, 'model': model, 'native_sample_index': rank,
                    'pdb': pdb.name, 'confidence': arrays.name, 'assessment': assessment.name, 'files': files})
                scores.append(summary['ranking_score'])
            if scores != sorted(scores, reverse=True):
                raise ValueError('Native Protenix confidence ordering differs from requested official ranking')
            atomic_json(root / 'protenix_completed.json', receipt)


if __name__ == '__main__':
    run(sys.argv[1])
