"""Resolve AF2 prediction chains without reusing input-PDB chain labels.

ColabDesign can reorder/rename chains when it saves a prediction. Input labels
are provenance, not the identity of chains in the predicted PDB. This module
only inspects existing structures; it does not run a predictor.
"""
from __future__ import annotations

import math
import hashlib
from collections import Counter
from functools import lru_cache
from pathlib import Path
from sys import intern
from typing import Any


class ChainIdentityError(ValueError):
    """The predicted binder cannot be identified without guessing."""


def _chain_residues(path: Path) -> dict[str, tuple[str, ...]]:
    """Ordered CA residue names, with alternate locations/models deduplicated."""
    try:
        lines = path.read_text().splitlines()
    except OSError as exc:
        raise ChainIdentityError(f"Cannot read chain identity from {path}") from exc
    records = []
    for line in lines:
        if line.startswith("ENDMDL"):
            break
        if line.startswith("ATOM  ") and len(line) >= 27 and line[12:16].strip() == "CA":
            records.append(line[17:27])
    if not records:
        raise ChainIdentityError(f"No protein CA chains in {path}")
    return _read_chain_residues(tuple(records))


@lru_cache(maxsize=16384)
def _read_chain_residues(records: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    # Cache the identity-bearing content. Same-size rewrites can retain an mtime
    # on shared filesystems; filesystem metadata cannot verify chain identity.
    chains: dict[str, list[str]] = {}
    seen: set[tuple[str, str]] = set()
    for record in records:
        chain = record[4].strip()
        key = (chain, record[5:10])
        if chain and key not in seen:
            chains.setdefault(chain, []).append(intern(record[:3].strip().upper()))
            seen.add(key)
    if not chains:
        raise ChainIdentityError("No labelled protein CA chains")
    return {chain: tuple(residues) for chain, residues in chains.items()}


def _sequence_hash(residues: tuple[str, ...]) -> str:
    return hashlib.sha256(" ".join(residues).encode()).hexdigest()


def validate_prediction_chains(mapping: Any, predicted_pdb: Path) -> dict[str, Any]:
    """Validate a saved identity map against the predicted structure itself."""
    if not isinstance(mapping, dict):
        raise ChainIdentityError("Missing prediction chain map")
    binder = mapping.get("binder_chain")
    targets = mapping.get("target_chains")
    hashes = mapping.get("sequence_sha256")
    if (
        not isinstance(binder, str) or not binder
        or not isinstance(targets, list) or not targets
        or not all(isinstance(chain, str) and chain for chain in targets)
        or binder in targets or len(set(targets)) != len(targets)
        or not isinstance(hashes, dict)
    ):
        raise ChainIdentityError("Invalid prediction chain map")
    sequences = _chain_residues(predicted_pdb)
    if set(sequences) != {binder, *targets} or hashes != {
        chain: _sequence_hash(sequence) for chain, sequence in sequences.items()
    }:
        raise ChainIdentityError("Prediction chains differ from the verified identity map")
    return mapping


def resolve_prediction_chains(
    report: dict[str, Any],
    predicted_pdb: Path,
    *,
    report_dir: Path,
    input_binder_chain: str = "",
    input_target_chains: str = "",
) -> dict[str, Any]:
    """Use a verified saved map, or else match input and output protein sequences.

    Identical target subunits are supported as a multiset. The binder must have
    exactly one sequence match; an ambiguous or incomplete match is rejected.
    Relative input paths are interpreted relative to the report directory.
    """
    source = str(report.get("input_pdb") or "")
    if not source:
        raise ChainIdentityError("AF2 report has no input structure")
    input_path = Path(source)
    if not input_path.is_absolute():
        input_path = report_dir / input_path
    original = _chain_residues(input_path)
    predicted = _chain_residues(predicted_pdb)
    binder = str(report.get("binder_chain") or input_binder_chain).strip()
    targets = [chain.strip() for chain in str(
        report.get("target_chain") or input_target_chains
    ).split(",") if chain.strip()]
    if binder not in original or not targets or binder in targets or len(set(targets)) != len(targets):
        raise ChainIdentityError("Missing or conflicting input chain identities")
    if any(chain not in original for chain in targets):
        raise ChainIdentityError("An input target chain is absent")
    matches = [chain for chain, sequence in predicted.items() if sequence == original[binder]]
    if len(matches) != 1:
        raise ChainIdentityError("Input binder has no unique prediction sequence match")
    predicted_binder = matches[0]
    predicted_targets = [chain for chain in predicted if chain != predicted_binder]
    if Counter(predicted[chain] for chain in predicted_targets) != Counter(original[chain] for chain in targets):
        raise ChainIdentityError("Input and predicted target chain sequences differ")
    resolved = {
        "binder_chain": predicted_binder,
        "target_chains": predicted_targets,
        "sequence_sha256": {
            chain: _sequence_hash(sequence) for chain, sequence in predicted.items()
        },
    }
    if "prediction_chains" in report:
        saved = validate_prediction_chains(report["prediction_chains"], predicted_pdb)
        if saved != resolved:
            raise ChainIdentityError("Saved prediction chain map disagrees with input sequences")
    return resolved


def _numbered_chain_residues(path: Path) -> dict[str, tuple[tuple[str, str], ...]]:
    """Read ordered (residue name, PDB author label) pairs from CA atoms."""
    try:
        lines = path.read_text().splitlines()
    except OSError as exc:
        raise ChainIdentityError(f"Cannot read residue numbering from {path}") from exc
    chains: dict[str, list[tuple[str, str]]] = {}
    seen: set[tuple[str, str]] = set()
    for line in lines:
        if line.startswith("ENDMDL"):
            break
        if not (line.startswith("ATOM  ") and len(line) >= 27 and line[12:16].strip() == "CA"):
            continue
        chain, label = line[21].strip(), line[22:27].strip()
        if chain and label and (chain, label) not in seen:
            chains.setdefault(chain, []).append((line[17:20].strip().upper(), label))
            seen.add((chain, label))
    if not chains:
        raise ChainIdentityError(f"No numbered protein CA chains in {path}")
    return {chain: tuple(residues) for chain, residues in chains.items()}


def resolve_target_residue_numbering(
    report: dict[str, Any], predicted_pdb: Path, *, report_dir: Path,
    chain_map: dict[str, Any],
) -> dict[str, str]:
    """Map target author labels onto AF2 labels by verified sequence order.

    Never assume a constant offset: gaps, crops, and insertion codes must be
    represented explicitly. Identical target subunits have ambiguous per-chain
    provenance and therefore do not receive a guessed site map.
    """
    source_name = str(report.get("input_pdb") or "")
    if not source_name:
        raise ChainIdentityError("AF2 report has no input structure")
    source = Path(source_name)
    if not source.is_absolute():
        source = report_dir / source
    original = _numbered_chain_residues(source)
    predicted = _numbered_chain_residues(predicted_pdb)
    targets = [item.strip() for item in str(report.get("target_chain") or "").split(",") if item.strip()]
    remaining = list(chain_map["target_chains"])
    numbering: dict[str, str] = {}
    for source_chain in targets:
        if source_chain not in original:
            raise ChainIdentityError(f"Missing numbered input target chain {source_chain}")
        sequence = tuple(name for name, _ in original[source_chain])
        matches = [chain for chain in remaining
                   if tuple(name for name, _ in predicted[chain]) == sequence]
        if len(matches) != 1:
            raise ChainIdentityError("Ambiguous or missing prediction target for residue map")
        prediction_chain = matches[0]
        remaining.remove(prediction_chain)
        for (_, before), (_, after) in zip(original[source_chain], predicted[prediction_chain]):
            numbering[f"{source_chain}{before}"] = f"{prediction_chain}{after}"
    return numbering


def hotspot_min_heavy_atom_distance(predicted_pdb: Path, binder_chain: str, mapped_hotspot: str) -> float:
    """Minimum predicted binder-to-hotspot heavy-atom distance in angstroms.

    This is a site diagnostic, never an AF2 qualification or affinity score.
    """
    if len(mapped_hotspot) < 2:
        raise ChainIdentityError("Missing mapped hotspot residue")
    target_chain, target_label = mapped_hotspot[0], mapped_hotspot[1:]
    target_atoms: list[tuple[float, float, float]] = []
    binder_atoms: list[tuple[float, float, float]] = []
    try:
        lines = predicted_pdb.read_text().splitlines()
    except OSError as exc:
        raise ChainIdentityError(f"Cannot read hotspot geometry from {predicted_pdb}") from exc
    for line in lines:
        if line.startswith("ENDMDL"):
            break
        if not (line.startswith("ATOM  ") and len(line) >= 54):
            continue
        atom = line[12:16].strip()
        element = line[76:78].strip().upper() if len(line) >= 78 else atom[0].upper()
        if element in {"H", "D"}:
            continue
        chain = line[21].strip()
        if chain == binder_chain:
            destination = binder_atoms
        elif chain == target_chain and line[22:27].strip() == target_label:
            destination = target_atoms
        else:
            continue
        try:
            destination.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
        except ValueError as exc:
            raise ChainIdentityError("Invalid predicted hotspot atom coordinates") from exc
    if not target_atoms or not binder_atoms:
        raise ChainIdentityError("Missing target hotspot or binder heavy atoms")
    return math.sqrt(min(sum((x - y) ** 2 for x, y in zip(a, b))
                         for a in target_atoms for b in binder_atoms))
