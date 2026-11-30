"""Mouse observation ``mouse_af2_refold``: frozen initial pose (CPU only).

Same binder sequence on the configured ortholog target (``campaign.target.mouse``), AF2
``af2_refold`` seed 0 with the unchanged canonical runner. The initial pose keeps the binder
coordinates of the frozen design EXACTLY (copied atom records) and moves the ortholog target
by the C-alpha superposition over the explicitly authored residue correspondence
(``explicit_target_residue_pairs_v1``); a fit above the declared bound is a mapping failure
(fail closed, never relaxed per candidate).

The ortholog chain superposed on design chain X is relabelled X so the physical
site keeps its design chain labels. Nothing here predicts cross-reactivity; the endpoint
is the configured ortholog pH and the experimental result stays ``unmeasured``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..identity import digest
from .structure import (StructureMappingError, kabsch, read_chains, sequence)

POSE_SCHEMA = "trex.mouse-initial-pose.v1"


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _transform_line(line, rotation, translation, chain):
    xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]) @ rotation + translation
    if not np.isfinite(xyz).all() or np.abs(xyz).max() >= 9999.0:
        raise StructureMappingError("Transformed coordinate is outside PDB fixed-column range")
    return f"{line[:21]}{chain}{line[22:30]}{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{line[54:]}"


def _atom_lines(path, chain):
    lines = [line.rstrip("\n") for line in Path(path).read_text().splitlines()
             if line.startswith("ATOM") and line[21] == chain]
    if any(line[16] != " " for line in lines):
        raise StructureMappingError("Alternate-location atoms require an explicit selection")
    if not lines:
        raise StructureMappingError(f"Chain {chain} absent from PDB text")
    return [line.ljust(80) for line in lines]


def _renumber(lines):
    out = []
    for serial, line in enumerate(lines, 1):
        out.append(f"{line[:6]}{serial:5d}{line[11:]}" if line.startswith(("ATOM", "TER")) else line)
    return out


def configured_target(*, human_pdb: Path, target_chains, config: dict) -> dict:
    """Bind common target.mouse inputs; never infer cross-species residue numbers.

    The correspondence file holds [human residue token, mouse residue token]
    pairs (e.g. ["A189", "X191"]). Chain correspondence is explicitly authored.
    This is target input data, independent of the native evaluator/optimizer.
    """
    import math
    required = {'pdb', 'correspondence', 'scope', 'chain_map', 'endpoint_pH'}
    optional = {'max_superposition_rmsd_A', 'species', 'reference_species'}
    if (not isinstance(config, dict) or not required <= set(config)
            or set(config) - required - optional):
        raise StructureMappingError(f'target.mouse requires {sorted(required)}; optional {sorted(optional)}')
    bound = config.get('max_superposition_rmsd_A')
    if bound is not None and (type(bound) not in (int, float) or not math.isfinite(bound) or bound < 0):
        raise StructureMappingError('target.mouse.max_superposition_rmsd_A must be null or finite and nonnegative')
    species = config.get('species', 'mouse')
    reference_species = config.get('reference_species', 'human')
    if any(not isinstance(value, str) or not value.strip() for value in (species, reference_species)):
        raise StructureMappingError('Ortholog species names must be nonempty strings')
    for key in ('scope', 'pdb', 'correspondence'):
        if not isinstance(config[key], str) or not config[key].strip():
            raise StructureMappingError(f'target.mouse.{key} must be explicit')
    for key in ('endpoint_pH',):
        value = config[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise StructureMappingError(f'target.mouse.{key} must be a finite nonnegative value')
    if config['endpoint_pH'] > 14:
        raise StructureMappingError('target.mouse.endpoint_pH must be within [0,14]')
    paths = {'human_pdb': Path(human_pdb), 'mouse_pdb': Path(config['pdb']),
             'correspondence': Path(config['correspondence'])}
    files = {key: {'path': str(path.resolve()), 'sha256': _sha(path)} for key, path in paths.items()}
    human, other = read_chains(paths['human_pdb']), read_chains(paths['mouse_pdb'])
    chains, mapping = list(target_chains), config['chain_map']
    if (not isinstance(mapping, dict) or set(mapping) != set(chains)
            or any(not isinstance(c, str) or len(c) != 1 for c in mapping.values())
            or len(set(mapping.values())) != len(chains)):
        raise StructureMappingError('target.mouse.chain_map must be one-to-one and cover the campaign chains')
    if any(c not in human or mapping[c] not in other for c in chains):
        raise StructureMappingError('target.mouse chain absent from the referenced structure')
    h_index = {f'{c}{r.number}{r.icode}': (c, i) for c in chains for i, r in enumerate(human[c])}
    m_index = {f'{c}{r.number}{r.icode}': (c, i) for c in mapping.values() for i, r in enumerate(other[c])}
    raw = json.loads(paths['correspondence'].read_text())
    if (not isinstance(raw, list) or not raw or any(not isinstance(p, list) or len(p) != 2
            or any(not isinstance(t, str) for t in p) for p in raw)):
        raise StructureMappingError('Mouse correspondence must list explicit residue-token pairs')
    if len({p[0] for p in raw}) != len(raw) or len({p[1] for p in raw}) != len(raw):
        raise StructureMappingError('Mouse residue correspondence must be one-to-one')
    pairs = []
    for h, m in raw:
        if h not in h_index or m not in m_index or mapping[h_index[h][0]] != m_index[m][0]:
            raise StructureMappingError(f'Mouse residue correspondence disagrees with structure/chain map: {h}, {m}')
        pairs.append([*h_index[h], *m_index[m]])
    if {p[0] for p in pairs} != set(chains):
        raise StructureMappingError('Mouse residue correspondence must cover every declared chain')
    if any(_sha(Path(ref['path'])) != ref['sha256'] for ref in files.values()):
        raise StructureMappingError('Mouse target input changed during preparation')
    sequences = {c: sequence(other[mapping[c]]) for c in chains}
    return {'files': files, 'chain_map': dict(mapping), 'target_chains': chains, 'pairs': pairs,
            'human_sequences': {c: sequence(human[c]) for c in chains},
            'mouse_sequences': sequences, 'max_superposition_rmsd_A': bound,
            'reference_species': reference_species,
            'endpoint_pH': config['endpoint_pH'], 'correspondence_rule': 'explicit_target_residue_pairs_v1',
            'target_profile': {'target_id': config['scope'], 'scope': config['scope'],
                'species': species, 'target_chains': chains, 'structure_sha256': files['mouse_pdb']['sha256'],
                'mapping_sha256': files['correspondence']['sha256'],
                'sequence_sha256': digest({c: list(s) for c, s in sequences.items()})}}


def diagnostic_binding(binding, target):
    """Bind every diagnostic chain to the executable ortholog correspondence."""
    # The context loader validates the assembly declaration. Read its sequence
    # data here without coupling native observation scope to prompt/runtime code.
    if 'chain_sequences' in target:
        chains = {entry['chain_id']: entry['sequence'] for entry in target['chain_sequences']}
    else:
        chains = {c: target['sequence'] for c in target.get('chain_ids', binding['target_chains'][:1])}
    if chains != binding['human_sequences']:
        raise StructureMappingError('Mouse diagnostic chains differ from the campaign target')
    by_chain = {}
    for chain in chains:
        mouse = binding['mouse_sequences'][chain]
        by_chain[chain] = {
            'mouse_sequence': mouse, 'mouse_sequence_sha256': hashlib.sha256(mouse.encode()).hexdigest(),
            'mouse_residue_mapping': {str(h): m for c, h, _, m in binding['pairs'] if c == chain}}
    # A target without ``chain_ids`` keeps the flat single-chain context (e.g. TfR1 inputs).
    fields = {'mouse_by_chain': by_chain} if 'chain_ids' in target else next(iter(by_chain.values()))
    return {**fields, 'mouse_mapping_sha256': binding['files']['correspondence']['sha256']}


def verify_configured_target(binding):
    """Verify bound input bytes before using prepared correspondence indices."""
    for ref in binding['files'].values():
        if _sha(Path(ref['path'])) != ref['sha256']:
            raise StructureMappingError('Configured mouse target input changed')


def prepare_configured_pose(*, design_pdb: Path, design_chain_map: dict, binding: dict,
                            out_pdb: Path) -> dict:
    """The existing rigid-fit mouse input protocol with explicit target correspondence."""
    verify_configured_target(binding)
    design = read_chains(design_pdb)
    other_path = Path(binding['files']['mouse_pdb']['path'])
    other = read_chains(other_path)
    campaign = binding['target_chains']
    source_chains = design_chain_map['target_chains']
    if len(source_chains) != len(campaign) or len(set(source_chains)) != len(source_chains):
        raise StructureMappingError('Design chain map differs from the configured target')
    from .geometry import design_chain_assignment
    reference = read_chains(Path(binding['files']['human_pdb']['path']))
    sources = design_chain_assignment(design, source_chains, campaign, reference)['selected']
    for chain, source in sources.items():
        if source not in design or sequence(design[source]) != binding['human_sequences'][chain]:
            raise StructureMappingError('Design sequence differs from the configured human target')
    binder = design_chain_map['binder_chain']
    if binder not in design or binder in source_chains:
        raise StructureMappingError('Design binder chain is missing or overlaps the target')
    fixed = np.asarray([design[sources[c]][h].ca for c, h, _, _ in binding['pairs']])
    mobile = np.asarray([other[c][m].ca for _, _, c, m in binding['pairs']])
    rotation, translation, fit = kabsch(mobile, fixed)
    if not np.isfinite(fit):
        raise StructureMappingError('Ortholog target superposition is non-finite')
    bound = binding.get('max_superposition_rmsd_A')
    if bound is not None and not fit <= bound:
        raise StructureMappingError(f"Mouse/human CA RMSD {fit:.3f} A exceeds declared bound")
    output_binder = binder if binder not in campaign else next(c for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ' if c not in campaign)
    lines = []
    for chain in campaign:
        lines += [_transform_line(line, rotation, translation, chain)
                  for line in _atom_lines(other_path, binding['chain_map'][chain])]
        lines.append('TER')
    lines += [f'{line[:21]}{output_binder}{line[22:]}' for line in _atom_lines(design_pdb, binder)]
    out_pdb = Path(out_pdb)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text('\n'.join(_renumber(lines)) + '\nEND\n')
    return {'schema': POSE_SCHEMA, 'protocol_id': 'mouse_af2_refold',
            'correspondence_rule': binding['correspondence_rule'],
            'design_input': {'path': str(design_pdb), 'sha256': _sha(design_pdb), 'chain_map': design_chain_map},
            'human_to_mouse_chain': binding['chain_map'], 'paired_ca_atoms': len(fixed),
            'declared_pairs': len(fixed), 'rmsd_A': fit, 'declared_max_rmsd_A': bound,
            'rotation': rotation.tolist(), 'translation': translation.tolist(),
            'binder_chain': output_binder, 'binder_coordinates': 'atom_records_copied_unchanged_from_design_input',
            'target_binding': binding, 'output': {'path': str(out_pdb), 'sha256': _sha(out_pdb)},
            'endpoint_pH': binding['endpoint_pH'], 'experimental_cross_reactivity': 'unmeasured',
            'interpretation': 'Initial pose for an advisory prediction; not a cross-reactivity claim.'}
