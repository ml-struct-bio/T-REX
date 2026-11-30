"""Pinned Protenix-v2 evaluation of one existing binder; native inference defaults."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from trex.methods.contracts import (PROTENIX_PROTOCOL, canonical_pdb, complex_identity, inside,
                        read_protein, residues, sequence, sha256, write_json)
from trex.methods.geometry import pae_metrics, pose_agreement


def _msa_query(path):
    lines = Path(path).read_text().splitlines()
    if not lines or not lines[0].startswith(">"):
        raise ValueError("Target MSA must be an A3M with a query record")
    query = []
    for line in lines[1:]:
        if line.startswith(">"):
            break
        query.append(line.strip())
    return "".join(query)


def prepare_input(root, launch):
    target = launch["target"]["sequence"]
    binder = launch["parent"]["binder_sequence"]
    key = hashlib.sha256(target.encode()).hexdigest()
    source = launch["runtime"]["target_msas"].get(key)
    if not source or _msa_query(source) != target:
        raise ValueError("No pinned MSA with the exact full target query sequence")
    paths = [root / "target.a3m", root / "binder.a3m", root / "input.json"]
    paths[0].write_bytes(Path(source).read_bytes())
    paths[1].write_text(">query\n" + binder + "\n")
    write_json(paths[2], [{"name": "trex_parent", "sequences": [
        {"proteinChain": {"count": 1, "sequence": target,
                          "unpairedMsaPath": str(paths[0])}},
        {"proteinChain": {"count": 1, "sequence": binder,
                          "unpairedMsaPath": str(paths[1])}},
    ]}])
    return {path.name: sha256(path) for path in paths}


def confidence_metrics(cif, confidence, summary, target, binder):
    """Verify chain/token/atom order before assigning PAE and atom confidence."""
    model = read_protein(cif)
    chains = [chain for chain in model if residues(chain)]
    if [sequence(chain) for chain in chains] != [target, binder]:
        raise ValueError("Protenix structure order differs from target/binder input")
    n, total = len(target), len(target) + len(binder)
    asym = np.asarray(confidence["token_asym_id"])
    if not np.array_equal(asym, np.r_[np.zeros(n), np.ones(len(binder))]):
        raise ValueError("Protenix confidence token/chain order mismatch")
    mapping = np.asarray(confidence["atom_to_token_idx"])
    expected = [index for index, (residue, _) in enumerate(
        row for chain in chains for row in residues(chain)) for _ in residue]
    if not np.array_equal(mapping, expected):
        raise ValueError("Protenix confidence atom/token mapping mismatch")
    atoms = np.asarray(confidence["atom_plddt"], dtype=float)
    if (atoms.shape != mapping.shape or not np.isfinite(atoms).all()
            or not ((0 <= atoms) & (atoms <= 1)).all()):
        raise ValueError("Protenix atom pLDDT must be finite fractions")
    mapping = mapping.astype(int)
    counts = np.bincount(mapping, minlength=total)
    if len(counts) != total or not (counts > 0).all():
        raise ValueError("Protenix confidence has missing residue tokens")
    residue_plddt = np.bincount(mapping, weights=atoms, minlength=total) / counts
    values = {}
    for key in ("iptm", "ptm"):
        value = summary[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(f"Invalid Protenix {key} fraction")
        values[key] = float(value)
    if summary.get("num_recycles") != PROTENIX_PROTOCOL["cycles"]:
        raise ValueError("Protenix cycle count differs from the pinned protocol")
    if not isinstance(summary.get("has_clash"), bool):
        raise ValueError("Protenix native clash flag is missing")
    score = summary["ranking_score"]
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not np.isfinite(score):
        raise ValueError("Invalid Protenix ranking score")
    values.update(ranking_score=float(score),
                  binder_plddt_fraction=float(residue_plddt[n:].mean()),
                  native_clash_flag=int(summary["has_clash"]))
    return values, residue_plddt


def collect_outputs(root, launch):
    """Retain five native poses but publish one parent evaluation and one charge."""
    from trex.methods.worker import publish
    target, binder = launch["target"]["sequence"], launch["parent"]["binder_sequence"]
    directory = root / "native" / "trex_parent" / f"seed_{launch['seed']}" / "predictions"
    expected_cifs = {f"trex_parent_sample_{rank}.cif" for rank in range(PROTENIX_PROTOCOL["samples"])}
    if {p.name for p in directory.glob("*.cif")} != expected_cifs:
        raise ValueError("Protenix native ensemble is incomplete or has unexpected samples")
    rows, files = [], [inside(root, name) for name in launch["input_files"]]
    if (root / "native_command.json").is_file():
        files.append(root / "native_command.json")
    ipsae, diagnostic_status = {}, {"ipSAE": "not_run: pinned script not configured"}
    for rank in range(PROTENIX_PROTOCOL["samples"]):
        cif = directory / f"trex_parent_sample_{rank}.cif"
        full = directory / f"trex_parent_full_data_sample_{rank}.json"
        summary_file = directory / f"trex_parent_summary_confidence_sample_{rank}.json"
        confidence, summary = json.loads(full.read_text()), json.loads(summary_file.read_text())
        complex_identity(cif, target, binder)
        metrics, residue_plddt = confidence_metrics(cif, confidence, summary, target, binder)
        pdb = root / f"sample_{rank}.pdb"
        canonical_pdb(cif, pdb, launch["target"], binder)
        metrics.update(pae_metrics(confidence["token_pair_pae"], pdb, target, binder))
        metrics.update(pose_agreement(pdb, inside(root, launch["parent"]["file"]), target, binder))
        if rank == 0 and launch["runtime"].get("ipsae_script"):
            from trex.methods.worker import run_ipsae
            ipsae, diagnostic_status, extra_files = run_ipsae(
                root, launch, pdb, np.asarray(confidence["token_pair_pae"]), residue_plddt, metrics["iptm"])
            diagnostic_status["ipSAE_interpretation"] = "Protenix-v2 diagnostic; model-specific thresholds require calibration"
            files.extend(extra_files)
        rows.append({"native_rank": rank, "metrics": metrics,
                     "native_summary": summary, "pose_file": str(cif.relative_to(root))})
        files.extend([cif, full, summary_file, pdb])
    scores = [row["metrics"]["ranking_score"] for row in rows]
    if scores != sorted(scores, reverse=True):
        raise ValueError("Protenix output rank differs from native ranking scores")
    raw = root / "ensemble.json"
    write_json(raw, rows)
    # Keep representative-pose metrics distinct from ensemble summaries.
    primary = {**rows[0]["metrics"], **ipsae}
    for key in ("iptm", "binder_plddt_fraction", "binder_pose_ca_rmsd_angstrom",
                "interchain_pae_mean_angstrom"):
        values = [row["metrics"][key] for row in rows]
        for name, fn in (("min", min), ("median", np.median), ("max", max)):
            primary[f"ensemble_{name}_{key}"] = float(fn(values))
    publish(root, launch, 0, binder, directory / "trex_parent_sample_0.cif", primary, {
        "model": "protenix-v2", "evaluation_samples": len(rows), "unique_binders": 1,
        "representative_pose": "native_confidence_rank_0",
        "metric_scope": "unprefixed native metrics refer to rank 0; ensemble_* summaries use all five samples",
        "msa_mode": PROTENIX_PROTOCOL["msa_mode"],
        "templates_used": False, "paired_msa_used": False,
        "conditioning": "full_target_and_binder_sequences; no target-coordinate or hotspot restraint",
        "confidence_partition": "verified target/binder chains, tokens and atoms",
        "ensemble_report": raw.name,
        "diagnostic_status": diagnostic_status,
    }, [*files, raw])


def run_protenix(root, launch):
    for name, expected in launch["input_files"].items():
        if sha256(inside(root, name)) != expected:
            raise ValueError(f"Protenix input changed after preparation: {name}")
    if launch["protocol"]["fold_settings"] != PROTENIX_PROTOCOL:
        raise ValueError("Unreviewed Protenix inference protocol")
    if _msa_query(root / "target.a3m") != launch["target"]["sequence"]:
        raise ValueError("Protenix target MSA query changed")
    if _msa_query(root / "binder.a3m") != launch["parent"]["binder_sequence"]:
        raise ValueError("Protenix binder query changed")
    argv = [sys.executable, str(Path(launch["runtime"]["repo"]) / "runner/inference.py"),
            "--model_name", "protenix-v2", "--input_json_path", str(root / "input.json"),
            "--dump_dir", str(root / "native"), "--seeds", str(launch["seed"]),
            "--need_atom_confidence", "true", "--use_msa", "true", "--use_template", "false",
            "--sorted_by_ranking_score", "true", "--model.N_cycle", "10",
            "--sample_diffusion.N_step", "200", "--sample_diffusion.N_sample", "5"]
    write_json(root / "native_command.json", {"argv": argv, "protocol": PROTENIX_PROTOCOL})
    result = subprocess.run(argv, cwd=launch["runtime"]["repo"])
    if result.returncode:
        raise RuntimeError(f"Protenix exited with status {result.returncode}; inspect native worker log")
    collect_outputs(root, launch)
