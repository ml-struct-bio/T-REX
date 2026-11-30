"""Fixtures and helpers that ``test_configured_mouse_input.py`` shares with other test modules."""

import json
import numpy as np
from trex.tests.fixtures import observation_structures as fx


def _inputs(tmp_path):
    human = fx.trimer()['A']
    human = [(189 + i, aa, {name: np.asarray(xyz) + [.1 * i * i, .2 * (i % 3), 0.]
                            for name, xyz in atoms.items()})
             for i, (_, aa, atoms) in enumerate(human)]
    # A different species has different residue labels and chain name.
    counterpart = [(191 + i, fx.MOUSE_SEQUENCE[i], atoms)
                   for i, (_, _, atoms) in enumerate(human)]
    hp = fx.write_pdb(tmp_path / 'human.pdb', {'A': human})
    mp = fx.write_pdb(tmp_path / 'mouse.pdb', {'X': counterpart})
    design = fx.write_pdb(tmp_path / 'design.pdb', {'T': human, 'B': fx.binder()})
    pairs = tmp_path / 'pairs.json'
    pairs.write_text(json.dumps([[f'A{189+i}', f'X{191+i}'] for i in range(len(human))]))
    return hp, mp, design, pairs
