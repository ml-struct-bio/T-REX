"""Write the selected target chains as an mmCIF RFD4-Proteina reads; run by the RFD4 runtime python.

Usage: python -I write_target_cif.py SOURCE OUT CHAINS
(CHAINS is a comma-separated list of author chain IDs, in order). Imports only AtomWorks and its
Biotite/NumPy dependencies, never trex.

RFD4 reads PDB inputs only after conversion with AtomWorks ``parse`` and ``to_cif_file``
(upstream docs/how-to/faq.md:14-16). Atoms are not added: the ``annotations_only`` preset keeps
``add_missing_atoms=False`` and leaves Arg atom names as given, so every written atom is a source
atom with its source coordinates. Residues are renumbered 1..n per chain so that ``label_seq_id``
equals ``auth_seq_id`` equals the 1-based position used in the RFD4 contig and selections.
"""
import json
import sys

import numpy as np
from atomworks.io.config import ParseConfig
from atomworks.io.parser import parse
from atomworks.io.utils.io_utils import to_cif_file

STANDARD = frozenset({"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                      "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"})


def main(source, out, chains):
    chain_ids = chains.split(",")
    config = ParseConfig.from_preset("annotations_only", build_assembly=None)
    parsed = parse(source, config=config)["asym_unit"]
    if parsed.stack_depth() != 1:
        raise ValueError("Expected exactly one structure model")
    atoms = parsed[0]
    atoms = atoms[np.isin(atoms.chain_id, chain_ids) & ~atoms.hetero]
    if sorted(set(atoms.chain_id.tolist())) != sorted(chain_ids):
        raise ValueError("Target file lacks a selected chain")
    if not set(atoms.res_name.tolist()) <= STANDARD:
        raise ValueError("Non-standard residue in the selected target chains")
    if np.isnan(atoms.coord).any():
        raise ValueError("Target atom without coordinates")
    if np.any(atoms.ins_code != ""):
        raise ValueError("Insertion codes are not supported")
    renumbered = atoms.res_id.copy()
    for chain in chain_ids:
        mask = atoms.chain_id == chain
        source_ids = atoms.res_id[mask]
        starts = np.concatenate(([True], source_ids[1:] != source_ids[:-1]))
        renumbered[mask] = np.cumsum(starts)
    atoms.res_id = renumbered
    # chain_disambiguation=None: duplicate atom identifiers raise AtomWorks' "Ambiguous chain
    # annotations" error instead of silently renaming chains (io_utils.py:1030-1034).
    to_cif_file(atoms, out, save_standard_annotations=True, chain_disambiguation=None)
    print(json.dumps({"atoms": int(atoms.array_length()),
                      "residues": {c: int(renumbered[atoms.chain_id == c].max()) for c in chain_ids}}))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
