"""Synthetic homotrimer target context (test fixture only).

The protomer sequence matches the three-residue ``write_pdb`` target chain. This fixture exercises loading, multichain validation and the
separation between reviewed priors and campaign allocation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROTOMER = "AGC"  # ALA-GLY-CYS, as written by trex.tests.test_tranche_controller.write_pdb


def trimer_context(**target_overrides) -> dict:
    target = {"name": "Synthetic homotrimer (fixture)", "uniprot": "P01375",
              "residue_start": 1, "sequence": PROTOMER,
              "sequence_sha256": hashlib.sha256(PROTOMER.encode()).hexdigest(),
              "chain_ids": ["A", "B", "C"], "copies": 3}
    target.update(target_overrides)
    return {"schema": 'trex.target-context', "target": target,
            "objectives": {
                "allocation": "Increase canonical structurally unique successes per worker-wall GPU-hour.",
                "panel_review": ["pH-selective binding evidence (human pH 7.4 ON / pH 6.0 OFF)",
                                 "same-sequence mouse binding at pH 7.4"],
                "constraints": ["Retain all three physical target chains.",
                                "SU/worker-GPU-hour remains primary for allocation."]},
            "sources": {"fixture": {"title": "Fixture source", "url": "https://example.org/modern-fixture"}},
            "claims": [{"id": "fixture_claim", "scope": "hypothesis", "source_ids": ["fixture"],
                        "text": "Fixture-only statement; not an observation."}],
            "diagnostics": {"ph_values": [6.0, 7.4]}}


def write_context(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data, indent=1))
    return path


def trimer_pdb(path: Path, *, mutate_chain: str | None = None) -> Path:
    """Chains A/B/C carry the same protomer; ``mutate_chain`` gets CYS->SER."""
    from trex.tests.fixtures.tranche_controller import write_pdb
    write_pdb(path)
    atoms = [line for line in path.read_text().splitlines() if line.startswith("ATOM") and line[21] == "A"]
    lines = []
    for chain in "ABC":
        for line in atoms:
            row = line[:21] + chain + line[22:]
            if chain == mutate_chain and row[17:20] == "CYS":
                row = row[:17] + "SER" + row[20:]
            lines.append(row)
    path.write_text("\n".join(lines) + "\nEND\n")
    return path
