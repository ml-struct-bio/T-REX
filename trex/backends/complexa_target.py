"""Prepare native target configuration from the existing campaign inputs.

Only configuration is copied. Code, checkpoints, working directory and evaluation
backend remain those of the selected installation. No shared registry is edited.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil

import yaml

# Runtime config resolution is native launch code; preparation re-uses it.
from .complexa_config import CONFIG_ENV, _sha, config_directory  # noqa: E402,F401


def _native_entry(constraint, pdb: Path, lengths) -> dict:
    from Bio.PDB import PDBParser
    from ..design_contracts import length_range

    lengths = list(length_range(lengths))
    model = PDBParser(QUIET=True).get_structure("target", str(pdb))[0]
    segments = []
    for chain_id in constraint.chain_ids:
        if not re.fullmatch(r"[A-Za-z0-9]", chain_id) or chain_id not in model:
            raise ValueError(f"Unsupported or missing Complexa target chain: {chain_id}")
        residues = [r for r in model[chain_id] if r.id[0] == " "]
        numbers = [r.id[1] for r in residues]
        if (not numbers or any(r.id[2] != " " or "CA" not in r for r in residues)
                or numbers[0] < 1 or numbers != list(range(numbers[0], numbers[-1] + 1))):
            raise ValueError(f"Complexa target chain {chain_id} requires contiguous positive residue "
                             "numbers and CA atoms without insertion codes; provide an explicit mapped input")
        segments.append(f"{chain_id}{numbers[0]}-{numbers[-1]}")
    return {"source": "prepared_campaign", "target_filename": pdb.stem,
            "target_path": str(pdb.resolve()), "pdb_id": None,
            "target_input": ",".join(segments),
            "hotspot_residues": list(constraint.hotspots), "binder_length": lengths}


def prepare_config(*, repo: Path, destination: Path, constraint, constraint_path: Path,
                   pdb: Path, length_request, families) -> dict:
    """Freeze a small native config tree and derive only the selected target entry.

    Returns files for the existing prepared-run manifest. Callers must bind every
    returned file there; its existing verification also runs at launch/resume.
    """
    from ..length_policy import parse_request_declaration
    from ..validation import _complexa_target_check

    repo, destination = repo.resolve(), destination.resolve()
    source = repo / "configs"
    registry_path = source / "targets/targets_dict.yaml"
    registry = yaml.safe_load(registry_path.read_text())
    table = registry["target_dict_cfg"]
    if not isinstance(table, dict):
        raise ValueError("Complexa native target registry must be a mapping")
    requested = parse_request_declaration(length_request)
    ranges = {tuple(requested.get(family, requested.get("default", []))) for family in families}
    if len(ranges) != 1:
        raise ValueError("Complexa variants share one native target length range; declare a common range")
    lengths = list(next(iter(ranges))) if ranges else []
    existing = table.get(constraint.target_id)
    # Check the selected base checkout explicitly, independent of inherited env.
    valid = _complexa_target_check(repo, constraint_path, pdb, constraint.target_id,
                                  required=True, config_dir=source).passed
    preserve = valid and (not lengths or existing["binder_length"] == lengths)
    if not preserve:
        if not lengths:
            raise ValueError("New Complexa target requires execution.binder_length_request")
        table[constraint.target_id] = _native_entry(constraint, pdb, lengths)

    before = {str(p.relative_to(source)): _sha(p) for p in source.rglob("*") if p.is_file()}
    directory = destination / "configs"
    shutil.copytree(source, directory, symlinks=False)
    if any(_sha(directory / name) != sha or _sha(source / name) != sha for name, sha in before.items()):
        raise ValueError("Complexa source configuration changed during preparation")
    if not preserve:
        (directory / "targets/targets_dict.yaml").write_text(yaml.safe_dump(registry, sort_keys=False))
    checked = _complexa_target_check(repo, constraint_path, pdb, constraint.target_id,
                                    required=True, config_dir=directory)
    if not checked.passed:
        raise ValueError(checked.detail)
    binding = {"schema": "trex.complexa-target-binding.v1", "generation_repo": str(repo),
               "config_directory": str(directory), "target_id": constraint.target_id,
               "target_pdb_path": str(pdb.resolve()), "target_pdb_sha256": _sha(pdb),
               "constraint_path": str(constraint_path.resolve()), "constraint_sha256": _sha(constraint_path),
               "source_config_sha256": before,
               "target_entry": "preserved" if preserve else "derived_from_campaign"}
    receipt = destination / "binding.json"
    receipt.write_text(json.dumps(binding, indent=2, sort_keys=True) + "\n")
    return {"directory": directory, "files": [receipt] + sorted(p for p in directory.rglob("*") if p.is_file())}
