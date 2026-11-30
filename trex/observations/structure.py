"""Exact structure access and rigid-body primitives (numpy only, no SciPy).

Residue correspondence is always explicit (sequence ordinal within a chain whose
sequence has been checked), never inferred from coordinates or distances.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CANONICAL = "ACDEFGHIKLMNPQRSTVWY"
BACKBONE = ("N", "CA", "C", "O")


class StructureMappingError(ValueError):
    """Chain/sequence/residue correspondence is missing or inconsistent (a mapping error)."""


@dataclass(frozen=True)
class Residue:
    chain: str
    number: int
    icode: str
    aa: str
    atoms: dict  # atom name -> np.ndarray(3); heavy atoms only

    @property
    def ca(self):
        return self.atoms["CA"]


def read_chains(path: Path) -> dict[str, list[Residue]]:
    """Polymer residues per chain in file order; heavy atoms; altlocs rejected."""
    from Bio.PDB import MMCIFParser, PDBParser
    from Bio.SeqUtils import seq1
    path = Path(path)
    parser = MMCIFParser(QUIET=True) if path.suffix.lower() in {".cif", ".mmcif"} else PDBParser(QUIET=True)
    models = list(parser.get_structure("s", str(path)))
    if len(models) != 1:
        raise StructureMappingError("Exactly one structure model is required")
    chains = {}
    for chain in models[0]:
        rows = []
        for residue in chain:
            if residue.id[0] != " ":
                continue
            aa = seq1(residue.resname, undef_code="X")
            if aa not in CANONICAL or "CA" not in residue or residue.is_disordered():
                raise StructureMappingError(f"Noncanonical, ambiguous or CA-less residue {chain.id}{residue.id[1]}")
            atoms = {}
            for atom in residue:
                element = (atom.element or "").strip().upper()
                if element in {"H", "D"} or atom.get_id().startswith("H"):
                    continue
                xyz = np.asarray(atom.coord, dtype=np.float64)
                if not np.isfinite(xyz).all():
                    raise StructureMappingError("Nonfinite coordinate")
                atoms[atom.get_id()] = xyz
            rows.append(Residue(chain.id, int(residue.id[1]), residue.id[2].strip(), aa, atoms))
        if rows:
            chains[chain.id] = rows
    return chains


def sequence(residues) -> str:
    return "".join(r.aa for r in residues)


def kabsch(mobile: np.ndarray, fixed: np.ndarray):
    """Least-squares rotation/translation with ``mobile @ R + t ~= fixed``; returns (R, t, rmsd)."""
    mobile, fixed = np.asarray(mobile, dtype=np.float64), np.asarray(fixed, dtype=np.float64)
    if mobile.shape != fixed.shape or mobile.ndim != 2 or mobile.shape[1] != 3 or len(mobile) < 3:
        raise StructureMappingError("Superposition needs >= 3 paired atoms of equal shape")
    mc, fc = mobile.mean(0), fixed.mean(0)
    x, y = mobile - mc, fixed - fc
    if min(np.linalg.matrix_rank(x), np.linalg.matrix_rank(y)) < 2:
        raise StructureMappingError("Degenerate superposition")
    u, _, vt = np.linalg.svd(x.T @ y)
    d = np.eye(3)
    d[-1, -1] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ d @ vt
    translation = fc - mc @ rotation
    moved = mobile @ rotation + translation
    return rotation, translation, rmsd(moved, fixed)


def rmsd(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or not len(a):
        raise StructureMappingError("RMSD needs paired coordinates")
    return float(np.sqrt(np.square(a - b).sum(1).mean()))


def min_distances(a: np.ndarray, b: np.ndarray, *, chunk: int = 1024) -> np.ndarray:
    """Per-row minimum Euclidean distance from ``a`` to the set ``b``."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if not len(a) or not len(b):
        return np.full(len(a), np.inf)
    out = np.empty(len(a))
    for start in range(0, len(a), chunk):
        block = a[start:start + chunk]
        d2 = np.square(block[:, None, :] - b[None, :, :]).sum(-1)
        out[start:start + chunk] = np.sqrt(d2.min(1))
    return out


def pair_count_below(a: np.ndarray, b: np.ndarray, cutoff: float, *, chunk: int = 1024) -> int:
    """Number of (i, j) pairs with distance strictly below ``cutoff``."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    total = 0
    for start in range(0, len(a), chunk):
        block = a[start:start + chunk]
        d2 = np.square(block[:, None, :] - b[None, :, :]).sum(-1)
        total += int((d2 < cutoff * cutoff).sum())
    return total


def heavy(residues) -> tuple[np.ndarray, np.ndarray]:
    """(coords, residue_index_per_atom) for a residue list."""
    coords, owner = [], []
    for index, residue in enumerate(residues):
        for xyz in residue.atoms.values():
            coords.append(xyz)
            owner.append(index)
    return np.asarray(coords, dtype=np.float64).reshape(-1, 3), np.asarray(owner, dtype=np.int64)


def residue_contacts(a_residues, b_residues, cutoff: float) -> set[tuple[int, int]]:
    """Residue index pairs (i in a, j in b) with any heavy-atom pair <= cutoff."""
    a_xyz, a_own = heavy(a_residues)
    b_xyz, b_own = heavy(b_residues)
    pairs = set()
    if not len(a_xyz) or not len(b_xyz):
        return pairs
    for start in range(0, len(a_xyz), 1024):
        block = a_xyz[start:start + 1024]
        d2 = np.square(block[:, None, :] - b_xyz[None, :, :]).sum(-1)
        ii, jj = np.nonzero(d2 <= cutoff * cutoff)
        pairs.update(zip(a_own[start + ii].tolist(), b_own[jj].tolist()))
    return pairs


def chain_permutations(chains):
    """All bijections of an ordered chain list, deterministic lexicographic order."""
    chains = list(chains)
    return [dict(zip(chains, perm)) for perm in itertools.permutations(chains)]


def rotation_orbit(best: dict, reference_order) -> list[dict]:
    """``best`` composed with the cyclic relabelings of the reference chains.

    For three identical chains the 3-cycles are exactly the rotations of a C3
    trimer whatever the labelling handedness, so this orbit is the set of
    symmetry-equivalent assignments (transposition cosets are excluded).
    """
    order = list(reference_order)
    n = len(order)
    orbit = []
    for shift in range(n):
        cycle = {order[i]: order[(i + shift) % n] for i in range(n)}
        orbit.append({p: cycle[r] for p, r in best.items()})
    return orbit


def finite(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
