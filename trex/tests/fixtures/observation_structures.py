"""Synthetic C3 homotrimer + binder complexes for CPU tests (no real coordinates)."""
from __future__ import annotations

import math

import numpy as np

AA3 = {"A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS",
       "I": "ILE", "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP",
       "Y": "TYR", "V": "VAL"}
LOCAL = {"N": (-0.5, 0.8, -1.0), "CA": (0.0, 0.0, 0.0), "C": (0.5, 0.8, 1.0), "O": (1.2, 1.5, 1.0),
         "CB": (-1.0, -0.8, 0.3)}
TARGET_SEQUENCE = "ARNDEQKHILMFST"
MOUSE_SEQUENCE = "ARNDEQKHILVFST"
BINDER_SEQUENCE = "WYKLEVRA"


def rot_z(degrees):
    a = math.radians(degrees)
    return np.array([[math.cos(a), -math.sin(a), 0.], [math.sin(a), math.cos(a), 0.], [0., 0., 1.]])


def _residue(center, phi, aa):
    frame = rot_z(phi)
    return {name: np.asarray(center) + frame @ np.asarray(offset)
            for name, offset in LOCAL.items() if not (name == "CB" and aa == "G")}


def protomer(sequence, *, angle, radius=5.5, numbers=None):
    numbers = numbers or list(range(1, len(sequence) + 1))
    rows = []
    for i, (aa, number) in enumerate(zip(sequence, numbers)):
        center = rot_z(angle) @ np.array([radius, 0., 3.8 * i])
        rows.append((number, aa, _residue(center, angle, aa)))
    return rows


def binder(sequence=BINDER_SEQUENCE, *, angle=300., radius=6.5, z0=1.9, numbers=None):
    numbers = numbers or list(range(1, len(sequence) + 1))
    rows = []
    for j, (aa, number) in enumerate(zip(sequence, numbers)):
        center = rot_z(angle) @ np.array([radius, 0., z0 + 3.8 * j])
        rows.append((number, aa, _residue(center, angle, aa)))
    return rows


def trimer(sequence=TARGET_SEQUENCE, *, labels=("A", "B", "C"), angles=(0., 120., 240.), numbers=None):
    return {label: protomer(sequence, angle=angle, numbers=numbers) for label, angle in zip(labels, angles)}


def transform(chains, rotation, translation):
    return {c: [(n, aa, {k: v @ rotation + translation for k, v in atoms.items()}) for n, aa, atoms in rows]
            for c, rows in chains.items()}


def write_pdb(path, chains):
    lines, serial = [], 1
    for chain, rows in chains.items():
        for number, aa, atoms in rows:
            for name, xyz in atoms.items():
                lines.append(f"ATOM  {serial:5d}  {name:<3s} {AA3[aa]} {chain}{number:4d}    "
                             f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 50.00           {name[0]}  ")
                serial += 1
        lines.append(f"TER   {serial:5d}      {AA3[rows[-1][1]]} {chain}{rows[-1][0]:4d}")
        serial += 1
    path.write_text("\n".join(lines) + "\nEND\n")
    return path
