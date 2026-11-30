"""Sequence-keyed target MSA inputs and exact alignment provenance."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from trex.methods.contracts import sha256

MSA_MODES = ("searched", "query_only_fallback")


def sequence_key(sequence):
    return hashlib.sha256(sequence.encode()).hexdigest()


def msa_records(runtime):
    if any(key in runtime for key in ("target_sequence", "msa_dir", "msa_mode")):
        raise ValueError("PXDesign rejects root-level target_sequence/msa_dir/msa_mode; use target_msas records")
    records = runtime.get("target_msas")
    if not isinstance(records, dict) or not records:
        raise ValueError("PXDesign requires target MSA records")
    for key, record in records.items():
        sequence = record.get("sequence") if isinstance(record, dict) else None
        if not isinstance(sequence, str) or not re.fullmatch("[ACDEFGHIKLMNPQRSTVWY]+", sequence):
            raise ValueError("PXDesign requires a complete protein target sequence")
        if key != sequence_key(sequence):
            raise ValueError("PXDesign MSA key differs from target sequence")
        if not isinstance(record.get("msa_dir"), str) or not record["msa_dir"]:
            raise ValueError("PXDesign target MSA directory missing")
    return records


def alignment_provenance(record, assets=None):
    from trex.campaign.target_assets import a3m_rows
    mode = record.get("msa_mode")
    if mode not in MSA_MODES:
        raise ValueError(f"PXDesign runtime must declare msa_mode {MSA_MODES} for each target MSA")
    counts, hashes = {}, {}
    directory = Path(record["msa_dir"]).resolve()
    for name in ("pairing.a3m", "non_pairing.a3m"):
        path = directory / name
        if not path.is_file() or (assets is not None and str(path) not in assets):
            raise ValueError(f"Pinned PXDesign target MSA missing: {path}")
        rows = a3m_rows(path)
        if rows[0] != record["sequence"]:
            raise ValueError(f"PXDesign {name} query does not match the target sequence")
        counts[name], hashes[name] = len(rows), sha256(path)
        if assets is not None and assets[str(path)] != hashes[name]:
            raise ValueError(f"PXDesign target MSA changed: {path}")
    homologs = max(counts.values()) > 1
    if mode == "searched" and not homologs:
        raise ValueError("PXDesign msa_mode=searched but the target MSA holds only the query")
    if mode == "query_only_fallback" and homologs:
        raise ValueError("PXDesign msa_mode=query_only_fallback but the target MSA holds homologs")
    return {"msa_mode": mode, "sequence_counts": counts, "msa_files_sha256": hashes}


def msa_provenance(runtime):
    records = msa_records(runtime)
    values = {key: alignment_provenance(record) for key, record in records.items()}
    return {"target_msas": values}


def target_msas(runtime, target):
    records = msa_records(runtime)
    entries = target.get("chains", [target])
    if set(records) != {sequence_key(entry["sequence"]) for entry in entries}:
        raise ValueError("PXDesign MSA records differ from the physical target sequences")
    # Check every query before writing native inputs, including direct operator launches.
    for record in records.values():
        alignment_provenance(record)
    return {entry["chain"]: records[sequence_key(entry["sequence"])] for entry in entries}
