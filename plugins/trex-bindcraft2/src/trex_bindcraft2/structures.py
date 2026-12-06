"""Strict structure identity checks; never guess a binder by chain position."""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path

from Bio.PDB import PDBIO, PDBParser, MMCIFIO, MMCIFParser
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model
from Bio.PDB.Structure import Structure
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1

from . import BACKEND_REVISION

AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def contained(root: Path, path: Path) -> Path:
    result = path.resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError(f"Artifact escapes worker output: {path}")
    return result


def write_once(path: Path, payload: str | bytes) -> None:
    """Immutable generated artifacts; never overwrite a different existing file."""
    data = payload.encode() if isinstance(payload, str) else payload
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"Refusing symlink output: {path}")
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing artifact has different content: {path}")
        return
    # Only one controller owns a worker output directory. An interrupted write
    # fails the next comparison, rather than silently accepting damaged data.
    with path.open("xb") as handle:
        handle.write(data)


def read_structure(path: Path, *, native_cif: dict | None = None):
    parser = (MMCIFParser(QUIET=True, auth_chains=True, auth_residues=True)
              if path.suffix.lower() in (".cif", ".mmcif")
              else PDBParser(QUIET=True, PERMISSIVE=False))
    source = str(path)
    if native_cif is not None and "_atom_site.occupancy" not in native_cif:
        # The pinned BC2 writer omits occupancy for predicted coordinates.
        # Adapt only verified native output, never arbitrary target inputs.
        # Use public Biopython APIs and leave the on-disk CIF untouched.
        if cif_scalar(native_cif, "_bindcraft.bindcraft_revision") != BACKEND_REVISION:
            raise ValueError("Missing occupancy requires the reviewed BC2 revision")
        atom_ids = native_cif.get("_atom_site.id")
        if not isinstance(atom_ids, list) or not atom_ids:
            raise ValueError("Missing atom identifiers in native BC2 CIF")
        data = dict(native_cif)
        data["_atom_site.occupancy"] = ["1.0"] * len(atom_ids)
        stream = io.StringIO()
        writer = MMCIFIO()
        writer.set_dict(data)
        writer.save(stream)
        stream.seek(0)
        source = stream
    structure = parser.get_structure("complex", source)
    models = list(structure)
    if len(models) != 1:
        raise ValueError("Exactly one structure model is required")
    return models[0]


def chain_sequence(chain) -> tuple[str, list]:
    residues = list(chain)
    if not residues:
        raise ValueError(f"Empty chain: {chain.id}")
    sequence = []
    for residue in residues:
        if residue.id[0] != " " or residue.id[2] != " ":
            raise ValueError("Nonstandard residues / insertion codes are not supported")
        letter = seq1(residue.resname)
        if letter not in AMINO_ACIDS:
            raise ValueError(f"Noncanonical residue: {residue.resname}")
        if not all(name in residue for name in ("N", "CA", "C")):
            raise ValueError(f"Incomplete backbone: {chain.id}{residue.id[1]}")
        if residue.is_disordered() == 2:  # different residues at one position
            raise ValueError("Residue-level alternate locations are not supported")
        for atom in residue:
            confs = atom.disordered_get_list() if atom.is_disordered() else [atom]
            if not all(math.isfinite(float(x)) for a in confs for x in a.coord):
                raise ValueError("Nonfinite coordinates are not supported")
        sequence.append(letter)
    if len(residues) > 1 and len({tuple(r["CA"].coord) for r in residues}) < 2:
        raise ValueError("Collapsed/placeholder coordinates")
    return "".join(sequence), residues


def input_identity(path: Path, chain_id: str) -> dict:
    if path.suffix.lower() not in (".pdb", ".cif", ".mmcif"):
        raise ValueError("The first adapter requires a structured PDB/mmCIF target")
    model = read_structure(path)
    selected = chain_id.split(",")
    if not 1 <= len(selected) <= 3 or len(set(selected)) != len(selected):
        raise ValueError("Require one to three distinct target chains")
    entries = []
    for chain in selected:
        if len(chain) != 1 or chain not in model:
            raise ValueError(f"Selected target chain {chain!r} is absent/invalid")
        sequence, residues = chain_sequence(model[chain])
        entries.append({"chain": chain, "sequence": sequence,
                        "residue_numbers": [r.id[1] for r in residues]})
    identity = {"chain": chain_id, "sequence": "".join(e["sequence"] for e in entries),
                "residue_numbers": [n for e in entries for n in e["residue_numbers"]],
                "sha256": sha256(path), "source": str(path.resolve())}
    if len(entries) > 1:
        identity["chains"] = entries
        identity["native_model_convention"] = "merged_receptor_with_residue_index_breaks"
    return identity


def cif_scalar(data: dict, key: str) -> str:
    value = data.get(key)
    if not isinstance(value, list) or len(value) != 1 or value[0] in ("?", ".", ""):
        raise ValueError(f"Missing/ambiguous BC2 structure metadata: {key}")
    return value[0]


def normalize_complex(source: Path, identity: dict, binder_sequence: str,
                      design: str, binder_chain: str) -> tuple[str, dict]:
    """Preserve coordinates; restore input target chain and author numbering."""
    meta = MMCIF2Dict(str(source))
    if cif_scalar(meta, "_bindcraft.design") != design:
        raise ValueError("CSV/CIF design identity mismatch")
    native_binder = cif_scalar(meta, "_bindcraft.binder_chains")
    native_target = cif_scalar(meta, "_bindcraft.target_chains")
    native_targets = native_target.split(",")
    entries = identity.get("chains", [identity])
    if (len(native_binder) != 1 or native_binder in native_targets
            or len(native_targets) != len(entries) or len(set(native_targets)) != len(native_targets)):
        raise ValueError("Native role metadata must preserve every target chain and one binder")
    model = read_structure(source, native_cif=meta)
    if set(model.child_dict) != {native_binder, *native_targets}:
        raise ValueError("Structure chains differ from explicit BC2 role metadata")
    actual_binder, binder_residues = chain_sequence(model[native_binder])
    target_parts = [chain_sequence(model[c]) for c in native_targets]
    actual_target = "".join(part[0] for part in target_parts)
    if actual_binder != binder_sequence:
        raise ValueError("CSV/CIF binder sequence mismatch")
    if actual_target != identity["sequence"] or any(p[0] != e["sequence"] for p, e in zip(target_parts, entries, strict=True)):
        raise ValueError("Full input target sequence not preserved; refusing crop/mutation")
    if binder_chain in [e["chain"] for e in entries]:
        raise ValueError("Binder and target chain IDs collide")
    normalized = Structure("normalized")
    target_model = Model(0)
    normalized.add(target_model)
    mapping = {"schema": "trex.bindcraft2.chain-map.v1",
               "input_target_sha256": identity["sha256"], "target_sequence": actual_target,
               "binder_sequence": actual_binder, "target_chain": identity["chain"],
               "binder_chain": binder_chain, "native_target_chain": native_target,
               "native_binder_chain": native_binder, "target_residues": []}
    if "_atom_site.occupancy" not in meta:
        mapping["normalization_assumptions"] = [{
            "field": "_atom_site.occupancy", "value": 1.0,
            "reason": "omitted by pinned BC2 predicted-structure writer",
        }]
    export = [(e["chain"], part[1], e["residue_numbers"], native)
              for e, part, native in zip(entries, target_parts, native_targets, strict=True)]
    export.append((binder_chain, binder_residues, range(1, len(binder_residues) + 1), native_binder))
    for new_id, residues, numbers, native_id in export:
        new_chain = Chain(new_id)
        target_model.add(new_chain)
        for residue, number in zip(residues, numbers, strict=True):
            new_residue = residue.copy()
            new_residue.id = (" ", number, " ")
            new_chain.add(new_residue)
            if new_id != binder_chain:
                entry = {"native": residue.id[1], "input": number}
                if len(entries) > 1:
                    entry.update(native_chain=native_id, input_chain=new_id)
                mapping["target_residues"].append(entry)
    stream = io.StringIO()
    writer = PDBIO()
    writer.set_structure(normalized)
    writer.save(stream)
    return stream.getvalue(), mapping
