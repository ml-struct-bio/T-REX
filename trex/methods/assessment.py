"""Read-only candidate assessment. AF2 strict/SU accounting stays in the core reducer.

A ranking is available only after the requested full ESMFold2 protocol completed.
Unassessed candidates remain visible, with no imputed passing measurements.
"""
from __future__ import annotations
from ..evaluation_policy import record_policy

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

from ..schemas import ResultRecord
from ..success_criteria import is_strict_success
from ..evidence.attribution import is_canonical_su_record
from .contracts import complex_identity, inside, sha256, target_identity, write_json


def verified_assessment(record):
    """A sidecar alone is not proof: require a hash-checked completion marker."""
    source = record.artifacts.get("assessment_json")
    launch_source = record.artifacts.get("method_launch")
    if not source or not launch_source:
        return None
    source, launch_source = Path(source), Path(launch_source)
    root = launch_source.parent
    source.relative_to(root)
    report = json.loads(source.read_text())
    launch = json.loads(launch_source.read_text())
    for marker in root.glob("completed_*.json"):
        row = json.loads(marker.read_text())
        if row.get("assessment") != source.name or row.get("status") != "completed":
            continue
        if row["launch_sha256"] != sha256(launch_source):
            raise ValueError("Assessment launch hash changed")
        if source.name not in row["files"]:
            raise ValueError("Unhashed assessment sidecar")
        for name, expected in row["files"].items():
            if sha256(inside(root, name)) != expected:
                raise ValueError("Assessment output hash changed")
        if (report["protocol_sha256"] != launch["protocol_sha256"]
                or report["family"] != record.method_family
                or report["target_id"] != record.target_id):
            raise ValueError("Assessment identity/protocol differs")
        return report
    raise ValueError("Assessment has no matching completion marker")


def assess(records, *, target_sequence, required_protocol):
    rows, warnings, seen, contents = {}, [], set(), {}
    for record in records:
        # Archives may share a prefix. Same ID with differing content is an integrity error.
        content = json.dumps(record.__dict__, sort_keys=True)
        if record.result_id in seen:
            if contents[record.result_id] != content:
                raise ValueError(f"Conflicting duplicate result ID: {record.result_id}")
            continue
        seen.add(record.result_id)
        contents[record.result_id] = content
        pdb = record.artifacts.get("pdb_path") or record.artifacts.get("cif_path")
        if record.exit_status != "ok" or not pdb:
            continue
        try:
            identity = complex_identity(pdb, target_sequence)
            report = verified_assessment(record)
        except (OSError, KeyError, ValueError) as exc:
            warnings.append({"result_id": record.result_id, "reason": str(exc)})
            continue
        binder = identity["binder_sequence"]
        key = hashlib.sha256((target_sequence + "|" + binder).encode()).hexdigest()
        row = rows.setdefault(key, {
            "sequence_id": key, "binder_sequence": binder, "target_sequence": target_sequence,
            "result_ids": [], "families": [], "canonical": [], "esmfold2": [],
            "other_assessments": [], "pH_selectivity": "not_measured",
            "mouse_cross_reactivity": "not_evaluated", "affinity": "not_measured",
        })
        row["result_ids"].append(record.result_id)
        row["families"] = sorted(set(row["families"]) | {record.method_family})
        # Preserve each actual canonical observation. Do not relabel native confidence as AF2.
        if record.method_family.startswith("complexa_") or record.method_family == "structure_refilter":
            if all(name in record.metrics for name in ("pLDDT", "iPAE", "binder_scRMSD")):
                row["canonical"].append({
                    "result_id": record.result_id, "metrics": record.metrics,
                    "strict": is_strict_success(record.metrics, policy=record_policy(record)),
                    "canonical_su_eligible": is_canonical_su_record(record),
                    "foldseek_su": record.bins.get("foldseek_su"),
                    "protocol": record.bins.get("scoring_protocol_sha256", "legacy_unrecorded"),
                })
        if report is not None:
            if report["binder_sequence"] != binder or report["target_sequence"] != target_sequence:
                raise ValueError("Assessment sequence differs from structure")
            if report["family"] == "esmfold2_full" and report["protocol_sha256"] == required_protocol:
                row["esmfold2"].append(report)
            else:
                row["other_assessments"].append(report)
    output = []
    for row in rows.values():
        evaluations = row["esmfold2"]
        row["ranking_eligible"] = bool(evaluations)
        row["ranking_status"] = "assessed" if evaluations else "pending_required_full_ESMFold2"
        canonical = row["canonical"]
        row["canonical_strict_any"] = any(r["canonical_su_eligible"] for r in canonical)
        row["canonical_strict_all"] = bool(canonical) and all(r["canonical_su_eligible"] for r in canonical)
        row["esmfold2_n"] = len(evaluations)
        for name in ("iptm", "binder_pose_ca_rmsd_angstrom", "contact_pae_mean_angstrom_8A",
                     "ipsae_pae10_dist10"):
            values = [r["metrics"]["esmfold2_full_" + name] for r in evaluations
                      if "esmfold2_full_" + name in r["metrics"]]
            row[name + "_median"] = statistics.median(values) if values else None
        output.append(row)
    # Transparent provisional ordering within one protocol; no calibrated affinity/pH score.
    output.sort(key=lambda r: (
        not r["ranking_eligible"], not r["canonical_strict_all"], not r["canonical_strict_any"],
        -(r["iptm_median"] if r["iptm_median"] is not None else -1),
        r["binder_pose_ca_rmsd_angstrom_median"] if r["binder_pose_ca_rmsd_angstrom_median"] is not None else float("inf"),
        r["sequence_id"],
    ))
    rank = 0
    for row in output:
        if row["ranking_eligible"]:
            rank += 1
            row["rank"] = rank
        else:
            row["rank"] = None
    return {"schema": "trex.candidate-assessment.v1", "required_full_ESMFold2_protocol": required_protocol,
            "ranking_policy": "provisional: canonical consistency, then median full ESMFold2 ipTM, then pose agreement",
            "interpretation": "Computational triage; not a predicted experimental score or new SU definition",
            "candidates": output, "warnings": warnings}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--target-pdb", required=True, type=Path)
    parser.add_argument("--target-chain", default="A")
    parser.add_argument("--required-protocol", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    records = []
    for archive in args.archives:
        source = archive / "result_records.jsonl" if archive.is_dir() else archive
        for line in source.read_text().splitlines():
            if line.strip():
                records.append(ResultRecord(**json.loads(line)))
    report = assess(records, target_sequence=target_identity(args.target_pdb, args.target_chain)["sequence"],
                    required_protocol=args.required_protocol)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "assessment.json", report)
    columns = ["rank", "sequence_id", "binder_sequence", "ranking_status", "canonical_strict_any",
               "canonical_strict_all", "esmfold2_n", "iptm_median",
               "binder_pose_ca_rmsd_angstrom_median", "contact_pae_mean_angstrom_8A_median",
               "ipsae_pae10_dist10_median", "pH_selectivity", "mouse_cross_reactivity", "affinity"]
    with (args.output / "ranking.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["candidates"])
    print(f'{len(report["candidates"])} sequences; {sum(r["ranking_eligible"] for r in report["candidates"])} assessed; {len(report["warnings"])} integrity/read warnings')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
