"""Test-only ``bind_target_geometry``: builds the explicit crop-to-full-target binding that
the geometry-review tests put into their configs."""
from __future__ import annotations

import json
from pathlib import Path

from trex.af2_observation import file_sha256
from trex.observations.geometry import _verify_geometry_files
from trex.observations.structure import StructureMappingError, read_chains, sequence


def bind_target_geometry(target_pdb, target_chains, config):
    """Bind the supplied full structure to the crop with explicit residue pairs.

    Unmodelled regions are declared target data, never given a fixed five-residue
    reach or an inferred clearance. Empty/missing config is unresolved.
    """
    if not config:
        return None
    if (set(config) != {'full_pdb', 'correspondence', 'unresolved_regions'}
            or not isinstance(config['unresolved_regions'], list)
            or any(not isinstance(v, str) or not v.strip() for v in config['unresolved_regions'])):
        raise ValueError('target.geometry requires full_pdb, correspondence and explicit unresolved_regions')
    paths = {'target_pdb': Path(target_pdb), 'full_pdb': Path(config['full_pdb']),
             'correspondence': Path(config['correspondence'])}
    files = {key: {'path': str(path.resolve()), 'sha256': file_sha256(path)} for key, path in paths.items()}
    crop, full = read_chains(paths['target_pdb']), read_chains(paths['full_pdb'])
    c_index = {f'{c}{r.number}{r.icode}': (c, i) for c in target_chains for i, r in enumerate(crop[c])}
    f_index = {f'{c}{r.number}{r.icode}': (c, i) for c in full for i, r in enumerate(full[c])}
    rows = json.loads(paths['correspondence'].read_text())
    if (not isinstance(rows, list) or not rows or any(not isinstance(p, list) or len(p) != 2
            or any(not isinstance(t, str) for t in p) for p in rows)):
        raise StructureMappingError('Full-target correspondence must list explicit residue-token pairs')
    if (len({p[0] for p in rows}) != len(rows) or len({p[1] for p in rows}) != len(rows)
            or {p[0] for p in rows} != set(c_index)):
        raise StructureMappingError('Full-target correspondence must cover the crop once')
    pairs = []
    for c_token, f_token in rows:
        if f_token not in f_index:
            raise StructureMappingError('Full-target correspondence names an absent residue')
        c, i = c_index[c_token]
        f, j = f_index[f_token]
        if crop[c][i].aa != full[f][j].aa:
            raise StructureMappingError('Crop/full-target residue identities disagree')
        pairs.append([c, i, f, j])
    binding = {'files': files, 'pairs': pairs, 'target_chains': list(target_chains),
               'target_sequences': {c: sequence(crop[c]) for c in target_chains},
               'unresolved_regions': list(config['unresolved_regions'])}
    _verify_geometry_files(binding)
    return binding
