"""read_protein accepts an mmCIF without the optional B_iso_or_equiv item.

PXDesign writes the AF2-selected structure of an AF2-IG-passing design without the B column,
which Biopython's mmCIF builder alone rejects with a KeyError. Only that optional item
gets Biopython's PDB default (0.0); everything else stays required.
"""
from __future__ import annotations

import numpy as np
import pytest
from Bio.PDB import MMCIFIO, MMCIFParser, PDBParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from trex.methods.contracts import MMCIF_B_FACTOR, complex_identity, read_protein


def _pdb(tmp_path):
    lines, serial = [], 1
    for chain, seq, x0 in (("A", "GSHMKL", 0.0), ("B", "WYFAAA", 30.0)):
        for i, aa in enumerate(seq, start=1):
            res = {"G": "GLY", "S": "SER", "H": "HIS", "M": "MET", "K": "LYS", "L": "LEU", "W": "TRP",
                   "Y": "TYR", "F": "PHE", "A": "ALA"}[aa]
            for atom, dx in (("N", 0.0), ("CA", 1.4), ("C", 2.4)):
                lines.append(f"ATOM  {serial:5d}  {atom:<3s} {res} {chain}{i:4d}    "
                             f"{x0 + 3.8 * i + dx:8.3f}{1.5 * i:8.3f}{0.5:8.3f}{0.75:6.2f}{42.0 + i:6.2f}"
                             f"           {atom[0]}")
                serial += 1
        lines.append("TER")
    path = tmp_path / "complex.pdb"
    path.write_text("\n".join(lines + ["END"]) + "\n")
    return path


def _cif(tmp_path, pdb, *, drop=()):
    structure = PDBParser(QUIET=True).get_structure("x", str(pdb))
    full = tmp_path / "full.cif"
    io = MMCIFIO()
    io.set_structure(structure)
    io.save(str(full))
    mmcif = MMCIF2Dict(str(full))
    for key in drop:
        del mmcif[key]
    out = tmp_path / ("no_" + "_".join(k.split(".")[-1] for k in drop) + ".cif" if drop else "with_b.cif")
    io = MMCIFIO()
    io.set_dict(mmcif)
    io.save(str(out))
    return out


def _coords(model):
    return {(c.id, r.id[1], a.get_id()): a.coord.copy() for c in model for r in c for a in r}


def test_mmcif_without_b_factor_is_read_with_unchanged_atoms(tmp_path):
    pdb = _pdb(tmp_path)
    no_b = _cif(tmp_path, pdb, drop=(MMCIF_B_FACTOR,))
    assert MMCIF_B_FACTOR not in no_b.read_text()
    # The failure boundary: Biopython's builder alone rejects this valid mmCIF.
    with pytest.raises(KeyError, match="B_iso_or_equiv"):
        MMCIFParser(QUIET=True).get_structure("x", str(no_b))
    model, reference = read_protein(no_b), read_protein(pdb)
    got, want = _coords(model), _coords(reference)
    assert got.keys() == want.keys()
    assert all(np.allclose(got[k], want[k], atol=1e-3) for k in want)
    atoms = [a for a in model.get_atoms()]
    assert all(a.get_bfactor() == 0.0 for a in atoms)            # Biopython's missing-B convention
    assert all(a.get_occupancy() == pytest.approx(0.75) for a in atoms)  # still read from the file
    identity = complex_identity(no_b, "GSHMKL", "WYFAAA")
    assert identity["binder_chain"] == "B" and identity["target_chain"] == "A"


def test_mmcif_with_b_factor_is_read_unchanged(tmp_path):
    pdb = _pdb(tmp_path)
    model = read_protein(_cif(tmp_path, pdb))
    assert sorted({a.get_bfactor() for a in model["A"].get_atoms()}) == [43.0, 44.0, 45.0, 46.0, 47.0, 48.0]


@pytest.mark.parametrize("item", ["_atom_site.Cartn_x", "_atom_site.occupancy"])
def test_only_the_optional_b_item_is_defaulted(tmp_path, item):
    bad = _cif(tmp_path, _pdb(tmp_path), drop=(MMCIF_B_FACTOR, item))
    with pytest.raises(KeyError, match=item.split(".")[-1].replace("[", r"\[")):
        read_protein(bad)
