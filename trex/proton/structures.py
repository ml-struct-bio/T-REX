"""Strict PDB mapping and backbone-only child inputs; no predicted-pose claim."""
from __future__ import annotations
from pathlib import Path

import numpy as np

from ..af2_observation import file_sha256
from ..identity import canonical_sequence, digest

AA3 = dict(zip("ACDEFGHIKLMNPQRSTVWY",
               "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split()))
AA1 = {v: k for k, v in AA3.items()}
BACKBONE = {"N", "CA", "C", "O"}
SIDECHAINS = {
    "A": "CB", "C": "CB SG", "D": "CB CG OD1 OD2", "E": "CB CG CD OE1 OE2",
    "F": "CB CG CD1 CD2 CE1 CE2 CZ", "G": "", "H": "CB CG ND1 CD2 CE1 NE2",
    "I": "CB CG1 CG2 CD1", "K": "CB CG CD CE NZ", "L": "CB CG CD1 CD2",
    "M": "CB CG SD CE", "N": "CB CG OD1 ND2", "P": "CB CG CD",
    "Q": "CB CG CD OE1 NE2", "R": "CB CG CD NE CZ NH1 NH2", "S": "CB OG",
    "T": "CB OG1 CG2", "V": "CB CG1 CG2", "W": "CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2",
    "Y": "CB CG CD1 CD2 CE1 CE2 CZ OH"}


def target_chain_tuple(binder_chain: str, target_chains) -> tuple[str, ...]:
    """One target chain (a str) or an ordered multichain target context."""
    chains = (target_chains,) if isinstance(target_chains, str) else tuple(target_chains)
    if (not chains or binder_chain in chains or len(set(chains)) != len(chains)
            or any(not isinstance(c, str) or len(c) != 1 or c.isspace() for c in (binder_chain, *chains))):
        raise ValueError("Explicit distinct single-character chains required")
    return chains


def read_parent(path: Path, binder_chain: str, target_chain,
                *, require_sidechains: bool = True) -> dict:
    """Parse binder + every fixed target-context chain; any other chain is rejected.

    ``target_chain`` is one chain ID (single-chain target-frame) or an ordered tuple of
    target chains (e.g. a trimer A,B,C). All target chains are context.
    """
    targets = target_chain_tuple(binder_chain, target_chain)
    allowed = {binder_chain, *targets}
    text = path.read_text()
    residues: dict[tuple, dict] = {}
    models = 0
    for line in text.splitlines():
        if line.startswith("MODEL "):
            models += 1
            if models > 1:
                raise ValueError("Multiple models require explicit selection")
        if line.startswith("HETATM"):
            raise ValueError("Nonprotein context needs a separately qualified input profile")
        if not line.startswith("ATOM  "):
            continue
        if len(line) < 54 or line[16] != " " or line[21] not in allowed:
            raise ValueError("Malformed, alternate-location or unexpected chain atom")
        key = (line[21], int(line[22:26]), line[26])
        name, atom = line[17:20], line[12:16].strip()
        if name not in AA1:
            raise ValueError("Noncanonical input residue")
        entry = residues.setdefault(key, {"key": key, "name": name, "atoms": {}, "lines": []})
        if entry["name"] != name or atom in entry["atoms"]:
            raise ValueError("Ambiguous residue/atom mapping")
        coord = np.array([float(line[i:i+8]) for i in (30, 38, 46)])
        if not np.isfinite(coord).all():
            raise ValueError("Nonfinite coordinates")
        entry["atoms"][atom] = coord
        entry["lines"].append(line)
    chains = {c: [r for k, r in residues.items() if k[0] == c] for c in (binder_chain, *targets)}
    if not all(chains.values()):
        raise ValueError("Empty binder/target chain")
    for r in residues.values():
        required = BACKBONE | (set(SIDECHAINS[AA1[r["name"]]].split()) if require_sidechains else set())
        if not required <= r["atoms"].keys():
            raise ValueError(f"Incomplete heavy atoms at {r['key']}: {sorted(required - r['atoms'].keys())}")
    return {"text": text, "chains": chains, "sha256": file_sha256(path),
            "sequences": {c: "".join(AA1[r["name"]] for r in rows) for c, rows in chains.items()}}


def reindex_parent(parent: dict, output: Path) -> dict:
    """Only numbering changes for native lookup; preserve exact coordinates and map back."""
    mappings, line_map = [], {}
    for chain, rows in parent["chains"].items():
        for index, r in enumerate(rows, 1):
            original = {"chain": chain, "residue_number": r["key"][1],
                        "insertion_code": r["key"][2].strip(), "resname": r["name"]}
            mappings.append({"original": original, "native_chain": chain, "native_res_id": index})
            line_map[r["key"]] = index
    lines = []
    for line in parent["text"].splitlines():
        if line.startswith("ATOM  "):
            key = (line[21], int(line[22:26]), line[26])
            lines.append(line[:22] + f"{line_map[key]:4d} " + line[27:])
    output.write_text("\n".join(lines) + "\nEND\n")
    return {"schema": "trex.proton-residue-map.v1", "mapping": mappings,
            "source_sha256": parent["sha256"], "reindexed_sha256": file_sha256(output)}


def child_input(parent: dict, binder_chain: str, sequence: str, output: Path) -> dict:
    sequence = canonical_sequence(sequence)
    rows = parent["chains"][binder_chain]
    if len(sequence) != len(rows):
        raise ValueError("Child length mismatch")
    names = {r["key"]: AA3[aa] for r, aa in zip(rows, sequence)}
    lines, target_before, target_after = [], [], []
    for line in parent["text"].splitlines():
        if not line.startswith("ATOM  "):
            continue
        if line[21] != binder_chain:
            target_before.append(line)
            lines.append(line)
            target_after.append(line)
        elif line[12:16].strip() in BACKBONE:
            key = (line[21], int(line[22:26]), line[26])
            lines.append(line[:17] + names[key] + line[20:])
    output.write_text("\n".join(lines) + "\nEND\n")
    targets = tuple(c for c in parent["chains"] if c != binder_chain)
    verified = read_parent(output, binder_chain, targets if len(targets) > 1 else targets[0],
                           require_sidechains=False)
    if verified["sequences"][binder_chain] != sequence or target_before != target_after:
        raise ValueError("Child sequence or target preservation failure")
    for chain in targets:
        # Every target-context chain: same residues, atoms and exact coordinates.
        if verified["sequences"][chain] != parent["sequences"][chain]:
            raise ValueError("Child target sequence changed")
        for before, after in zip(parent["chains"][chain], verified["chains"][chain], strict=True):
            if (before["key"] != after["key"] or set(before["atoms"]) != set(after["atoms"])
                    or any(not np.array_equal(before["atoms"][a], after["atoms"][a]) for a in before["atoms"])):
                raise ValueError("Child target coordinates changed")
    for before, after in zip(rows, verified["chains"][binder_chain]):
        if before["key"] != after["key"] or set(after["atoms"]) != BACKBONE:
            raise ValueError("Child atom/residue map failure")
        if any(not np.array_equal(before["atoms"][a], after["atoms"][a]) for a in BACKBONE):
            raise ValueError("Child backbone moved")
    return {"input_sha256": file_sha256(output), "metric_reference_sha256": parent["sha256"],
            "target_atom_records_sha256": digest(target_before),
            "structure_kind": "sequence_threaded_parent_backbone_not_prediction",
            "binder_sequence": sequence}


def interface_candidates(parent: dict, binder_chain: str, target_chain, *,
                         counterdirection_atoms: dict | None = None,
                         counterdirection_label: str | None = None, max_distance_A: float | None = 6.0) -> list[dict]:
    """Binder residues with CA within 6 A of any target-chain CA (paper p.15 l.587-588).

    Single-target target-frame entries keep the single-chain layout.
    Multichain contexts additionally record per-chain minimum distances. The
    counter-direction proximity is a profile-specific diagnostic, never a gate.
    """
    targets = target_chain_tuple(binder_chain, target_chain)
    b = parent["chains"][binder_chain]
    rows = [(c, r) for c in targets for r in parent["chains"][c]]
    target_ca = np.array([r["atoms"]["CA"] for _, r in rows])
    partners = counterdirection_atoms or {"LYS": ("NZ",), "ARG": ("NE", "NH1", "NH2")}
    label = counterdirection_label or "ca_to_target_KR_charged_atom_distance_A"
    charged = [r["atoms"][a] for _, r in rows for a in partners.get(r["name"], ())
               if a in r["atoms"]]
    result = []
    for i, r in enumerate(b):
        distances = np.linalg.norm(target_ca - r["atoms"]["CA"], axis=1)
        d = float(distances.min())
        if max_distance_A is None or d <= max_distance_A:
            kr = float(np.linalg.norm(np.asarray(charged) - r["atoms"]["CA"], axis=1).min()) if charged else None
            entry = {"binder_position": i, "native_res_id": i + 1,
                     "minimum_target_ca_distance_A": d,
                     "interface_definition": "all_binder_positions" if max_distance_A is None else "binder_CA_to_target_CA_le_6A",
                     "counterdirection_risk": {label: kr,
                         "ca_proxy_alert_le_5A": kr <= 5 if kr is not None else None,
                         "new_center_functional_atom_distance_A": None,
                         "interpretation": "diagnostic_not_direction_or_admission_gate"}}
            if len(targets) > 1:
                per_chain = {}
                for (chain, _), value in zip(rows, distances):
                    per_chain[chain] = min(per_chain.get(chain, float("inf")), float(value))
                entry["minimum_target_ca_distance_by_chain_A"] = per_chain
                entry["interface_definition_scope"] = "all_fixed_target_chains"
            result.append(entry)
    return result
