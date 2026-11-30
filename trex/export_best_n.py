"""Export the best-N strict-success binders by score for a wet-lab order.

This is a SEPARATE artifact from ``finalize_panel`` / ``select_production_panel``:
that selector returns a structurally-deduped DIVERSITY panel (at most one
candidate per Foldseek SU bin), so ``--panel-size 100`` there yields only as many designs
as there are distinct structures. The wet-lab "best-N by score" list instead
ranks every strict success by ``production_quality`` and takes the top N,
allowing structural near-duplicates (you may want several variants of a strong
basin). It then COPIES each binder PDB into a single, stable directory so the
panel survives even if the per-run scratch output dirs are later cleaned, and
writes a manifest (CSV + JSON) joining each design to its score, strict metrics,
and structural/sequence dedup bins.

Order readiness: eligibility is the live evidence's canonical-SU rule
(``evidence.attribution.is_canonical_su_record`` under the run's own canonical
observation profile), the SU Foldseek TM and fallback binder chain come from the
run's records (``run_provenance.json``, ``tranche_controller_config.json``), every
row carries its binder sequence verified against the recorded molecule key and
its generating method family, distinct structure bins are reported only from an
``ok`` Foldseek pass, and the default output lies beside the archive.

Usage:
    python -m trex.export_best_n \
        --archive-root <ARCHIVE> --target-id 02_PDL1 --n 100 \
        --out-dir <ARCHIVE>_best100_export
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import tempfile
import json
import shutil
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .archive import Archive
from .output_identity import prepare_archive_results, structure_file
from .foldseek_clusterer import apply_clusters_to_bins, cluster_archive_pdbs
from .panel import _has_structure_artifact, production_quality
from .schemas import ResultRecord
from .sequence_clusterer import (
    STRICT_SEQUENCE_CLUSTER_KEY,
    strict_sequence_cluster_id,
    apply_sequence_clusters_to_bins,
    cluster_archive_sequences,
)
from .success_criteria import STRICT_SUCCESS

# Strict axes carried into the manifest for operator review (order = report order).
_STRICT_AXES = tuple(STRICT_SUCCESS.keys())
# i_con is a contact loss (lower = more contacts), exported as ``interface_contact_loss``.
# ``iptm`` is the canonical AF2 evaluation's ipTM; ``ipTM`` is the ``af2_legacy_refold`` value.
_DIAGNOSTIC_AXES = ("ipTM", "iptm", "min_ipae", "avg_ipsae", "interface_contact_loss")
BEST_N_MANIFEST_SCHEMA = "trex.best-n-manifest"
BEST_N_OUTPUT_SCHEMA = "trex.best-n-export"
_OUTPUT_ENTRY_NAMES = frozenset({"manifest.json", "manifest.csv", "pdbs"})
_MANIFEST_FIELD_ORDER = (
    "rank",
    "result_id",
    "target_id",
    "method_family",
    "generating_family",
    "binder_sequence",
    "molecule_key",
    "sequence_status",
    "production_quality",
    *_STRICT_AXES,
    *_DIAGNOSTIC_AXES,
    "structure_bin",
    STRICT_SEQUENCE_CLUSTER_KEY,
    "binder_chain",
    "target_chains",
    "output_chain_identity",
    "campaign_scoring_protocol",
    "scoring_protocol_id",
    "scoring_protocol_status",
    "scoring_protocol_sha256",
    "scoring_input_sha256",
    "scoring_seed",
    "src_pdb",
    "dst_pdb",
)


# The T-REX live SU Foldseek TM; used only when the run recorded none.
DEFAULT_SU_TM_SCORE = 0.60


def default_out_dir(archive_root: Path, n: int) -> Path:
    """The default export directory lies beside the archive, never inside it."""
    root = Path(archive_root).expanduser().resolve()
    return root.parent / f"{root.name}_best{n}_export"


def run_settings(archive_root: Path) -> dict:
    """The run's own SU TM, canonical observation profile and target chains.

    TM from ``run_provenance.json`` (``controller.foldseek_su_tm_score``, the live
    SU threshold); profile and target chains from ``tranche_controller_config.json``.
    A value the archive does not record is None.
    """
    def read(name):
        try:
            value = json.loads((Path(archive_root) / name).read_text())
        except (OSError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}
    tm = (read("run_provenance.json").get("controller") or {}).get("foldseek_su_tm_score")
    config = read("tranche_controller_config.json")
    chains = (config.get("target_profile") or {}).get("target_chains")
    return {"su_tm_score": float(tm) if type(tm) in (int, float) else None,
            "observation_profile": config.get("observation_profile"),
            "target_chains": [str(c) for c in chains] if isinstance(chains, list) else None}


def _verified_sequence(rec: ResultRecord, binder_chain: str) -> tuple[str, str, str]:
    """Binder sequence of the exported structure, verified against the recorded molecule key.

    Returns ``(sequence, molecule_key, status)``; the sequence is empty unless it is
    order-usable (``verified``, or ``structure_only`` when the row records no key).
    """
    from .identity import canonical_sequence, molecule_key
    from .sequence_clusterer import _sequence_for_result
    recorded = str((rec.bins or {}).get("molecule_key") or "")
    sequence, _ = _sequence_for_result(rec, binder_chain_id=binder_chain)
    if not sequence:
        return "", recorded, "binder_sequence_unavailable"
    try:
        sequence = canonical_sequence(sequence)
    except ValueError:
        return "", recorded, "noncanonical_binder_sequence"
    key = molecule_key(sequence)
    if not recorded:
        return sequence, key, "structure_only"
    return (sequence, key, "verified") if key == recorded else ("", recorded, "molecule_key_mismatch")


def _af2_scoring_input(rec: ResultRecord) -> tuple[str, str]:
    """Return the input hash and seed from the verified, archive-bound AF2 report."""
    unknown = ("unknown", "unknown")
    if rec.bins.get("scoring_protocol_status") != "verified":
        return unknown
    report_path = rec.artifacts.get("af2_report_path")
    report_hash = rec.artifacts.get("af2_report_sha256")
    if not report_path or not report_hash:
        return unknown
    try:
        raw = Path(report_path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != report_hash:
            return unknown
        report = json.loads(raw)
    except (OSError, ValueError, TypeError):
        return unknown
    execution_input = report.get("execution_input") if isinstance(report, dict) else None
    if not isinstance(execution_input, dict):
        return unknown
    input_hash = execution_input.get("input_sha256")
    seed = execution_input.get("seed")
    return (
        input_hash if isinstance(input_hash, str) and re.fullmatch(r"[0-9a-f]{64}", input_hash) else "unknown",
        str(seed) if type(seed) is int else "unknown",
    )


def _structure_source(rec: ResultRecord) -> str:
    """Use the exact structure recorded for the exported result."""
    path = structure_file(rec.artifacts or {})
    return str(path) if path is not None else ""


def _validate_output_directory(out_dir: Path, *, overwrite: bool) -> Path:
    """Validate a destination without changing an existing export."""

    resolved = Path(out_dir).expanduser().resolve()
    if resolved.exists() and not resolved.is_dir():
        raise ValueError(f"output path is not a directory: {resolved}")
    existing = list(resolved.iterdir()) if resolved.is_dir() else []
    if existing and not overwrite:
        raise ValueError(f"output directory is not empty: {resolved} (use --overwrite)")
    unknown = sorted(
        path.name for path in existing if path.name not in _OUTPUT_ENTRY_NAMES
    )
    if unknown:
        raise ValueError(
            f"refusing to overwrite directory with unrecognized entries: {unknown}"
        )
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


@contextmanager
def _atomic_export_directory(destination: Path) -> Iterator[Path]:
    """Yield a staging root and publish it only after every write succeeds."""
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent)
    )
    backup: Path | None = None
    try:
        yield staging
        if destination.exists():
            backup = destination.with_name(
                f".{destination.name}.previous-{uuid.uuid4().hex}"
            )
            destination.rename(backup)
        try:
            staging.rename(destination)
        except OSError:
            if backup is not None and backup.exists():
                backup.rename(destination)
            raise
        if backup is not None:
            shutil.rmtree(backup)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _write_export_artifacts(
    *,
    staging_dir: Path,
    archive_root: Path,
    target_id: str,
    diagnostics: dict,
    rows: list[dict],
    copy_pdbs: bool,
) -> None:
    """Write a complete export into an unpublished staging directory."""
    if copy_pdbs:
        staging_pdb_dir = staging_dir / "pdbs"
        staging_pdb_dir.mkdir()
        for row in rows:
            source = row["src_pdb"]
            if source:
                destination = staging_pdb_dir / Path(row["dst_pdb"]).name
                shutil.copy2(source, destination)
    with (staging_dir / "manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=_MANIFEST_FIELD_ORDER)
        writer.writeheader()
        writer.writerows(rows)
    (staging_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema": BEST_N_MANIFEST_SCHEMA,
                "archive_root": str(archive_root),
                "target_id": target_id,
                "diagnostics": diagnostics,
                "designs": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def export_best_n(
    archive: Archive,
    *,
    target_id: str,
    n: int = 100,
    out_dir: Path,
    copy_pdbs: bool = True,
    annotate_dedup: bool = True,
    foldseek_binary: str = "foldseek",
    mmseqs_binary: str = "mmseqs",
    require_structure_artifact: bool = True,
    su_tm_score: float | None = None,
    sequence_identity: float = 0.90,
    sequence_coverage: float = 0.80,
    overwrite: bool = False,
) -> dict:
    """``su_tm_score`` None uses the run's recorded SU TM (``run_settings``), else 0.60."""
    if n < 1:
        raise ValueError("n must be positive")
    if not target_id.strip():
        raise ValueError("target_id must be non-empty")
    settings = run_settings(archive.root)
    tm_source = ("explicit" if su_tm_score is not None else
                 "run_provenance" if settings["su_tm_score"] is not None else "default_no_run_provenance")
    if su_tm_score is None:
        su_tm_score = settings["su_tm_score"] if settings["su_tm_score"] is not None else DEFAULT_SU_TM_SCORE
    for name, value in (
        ("su_tm_score", su_tm_score),
        ("sequence_identity", sequence_identity),
        ("sequence_coverage", sequence_coverage),
    ):
        if not 0.0 < value <= 1.0:
            raise ValueError(f"{name} must be in (0, 1]")
    out_dir = _validate_output_directory(out_dir, overwrite=overwrite)

    from types import SimpleNamespace
    from .campaign.environment import applied_environment
    from .evidence.attribution import is_canonical_su_record, resolve_generating_family
    from .final_su import archive_observation_profile
    from .schemas import ActionCandidate
    from .tick.archive_snapshot import index_actions_by_spawned_result
    from .tick.evidence_clustering import _fallback_binder_chain_id
    # The live SU fallback binder chain for the run's target chains ("B" without a config).
    binder_chain = _fallback_binder_chain_id(SimpleNamespace(chain_ids=settings["target_chains"] or []))
    results = prepare_archive_results(
        (r for r in archive.iter_records(ResultRecord) if r.target_id == target_id), archive.root,
    )
    spawning = index_actions_by_spawned_result(list(archive.iter_records(ActionCandidate)), results)
    # The live evidence's canonical-SU rule, evaluated under the run's own observation profile,
    # resolved from the archive as final_su resolves it (never the ambient shell).
    profile, _ = archive_observation_profile(archive.root)
    with applied_environment({"TREX_CANONICAL_OBSERVATION_PROFILE": profile}):
        strict = [
            r
            for r in results
            if is_canonical_su_record(r, spawning)
            and r.bins.get("output_chain_identity") != "unresolved"
            and (not require_structure_artifact or _has_structure_artifact(r))
        ]

    diagnostics: dict = {
        "target_id": target_id,
        "n_results": len(results),
        "n_strict_with_structure": len(strict),
        "n_unresolved_output_identity": sum(r.bins.get("output_chain_identity") == "unresolved" for r in results),
        "foldseek_su_status": "disabled",
        "sequence_dedup_status": "disabled",
    }

    # Annotate strict records with strict-only structural (foldseek_su) and
    # sequence (strict_sequence_cluster_id) bins so the manifest shows how much structural /
    # sequence redundancy is present among the top-N (the SAME bins the
    # objective's SU and the diversity panel use). Pure annotation — does not
    # change ranking or which designs are exported.
    trusted_structure_bins: dict[str, str] = {}
    trusted_sequence_result_ids: set[str] = set()
    if annotate_dedup and strict:
        strict_rids = {r.result_id for r in strict}
        struct = cluster_archive_pdbs(
            results,
            target_id=target_id,
            foldseek_binary=foldseek_binary,
            only_result_ids=strict_rids,
            min_tm_score=su_tm_score,
            binder_chain_id=binder_chain,
        )
        apply_clusters_to_bins(
            results, struct.cluster_by_result_id, bin_key="foldseek_su"
        )
        diagnostics["foldseek_su_status"] = struct.status
        # Only this export's ok Foldseek pass defines structure bins (no fallback IDs).
        if struct.status == "ok":
            trusted_structure_bins = dict(struct.cluster_by_result_id)
        seq = cluster_archive_sequences(
            results,
            target_id=target_id,
            mmseqs_binary=mmseqs_binary,
            only_result_ids=strict_rids,
            min_seq_id=sequence_identity,
            coverage=sequence_coverage,
            binder_chain_id=binder_chain,
        )
        diagnostics["sequence_dedup_status"] = seq.status
        if seq.status == "ok":
            apply_sequence_clusters_to_bins(results, seq.cluster_by_result_id)
            trusted_sequence_result_ids = set(seq.cluster_by_result_id)

    ranked = sorted(strict, key=lambda r: (-production_quality(r), r.result_id))[:n]

    pdb_dir = out_dir / "pdbs"

    rows: list[dict] = []
    n_copied = 0
    n_missing = 0
    family_counts: dict[str, int] = {}
    sequence_status_counts: dict[str, int] = {}
    struct_bins: set[str] = set()
    by_id = {r.result_id: r for r in results}
    for rank, rec in enumerate(ranked, start=1):
        src = _structure_source(rec)
        ext = Path(src).suffix or ".pdb"
        dst = pdb_dir / f"rank{rank:03d}_{rec.method_family}_{rec.result_id}{ext}"
        if copy_pdbs:
            if src:
                n_copied += 1
            else:
                n_missing += 1
        # The generating method (a canonical L row's design source), not structure_refilter.
        family = resolve_generating_family(rec, by_result_id=by_id, spawning_actions=spawning)
        family_counts[family] = family_counts.get(family, 0) + 1
        sequence, key, sequence_status = _verified_sequence(rec, binder_chain)
        sequence_status_counts[sequence_status] = sequence_status_counts.get(sequence_status, 0) + 1
        structure_bin = trusted_structure_bins.get(rec.result_id, "")
        if structure_bin:
            struct_bins.add(structure_bin)
        row = {
            "rank": rank,
            "result_id": rec.result_id,
            "target_id": rec.target_id,
            "method_family": rec.method_family,
            "generating_family": family,
            "binder_sequence": sequence,
            "molecule_key": key,
            "sequence_status": sequence_status,
            "production_quality": round(production_quality(rec), 6),
            "structure_bin": structure_bin,
            STRICT_SEQUENCE_CLUSTER_KEY: (strict_sequence_cluster_id(rec)
                if rec.result_id in trusted_sequence_result_ids else None),
            "binder_chain": rec.bins.get("binder_chain", ""),
            "target_chains": rec.bins.get("target_chains", ""),
            "output_chain_identity": rec.bins.get("output_chain_identity", "legacy_unverified"),
            "src_pdb": src,
            "dst_pdb": str(dst) if (copy_pdbs and src) else "",
        }
        for name in ['campaign_scoring_protocol', 'scoring_protocol_id', 'scoring_protocol_status', 'scoring_protocol_sha256']:
            row[name] = rec.bins.get(name, "unknown")
        row["scoring_input_sha256"], row["scoring_seed"] = _af2_scoring_input(rec)
        for axis in _STRICT_AXES:
            row[axis] = rec.metrics.get(axis)
        from .output_parsers.native_metrics import native_diagnostic_value
        for axis in _DIAGNOSTIC_AXES:
            # Native diagnostics use their exact current carrier.
            value = native_diagnostic_value(rec, axis)
            if value is not None:
                row[axis] = value
        rows.append(row)

    diagnostics.update(
        {
            "n_requested": n,
            "n_exported": len(rows),
            "n_pdbs_copied": n_copied,
            "n_pdbs_missing_source": n_missing,
            # Unknown (null) unless this export's Foldseek pass succeeded.
            "distinct_structure_bins": (len(struct_bins) if diagnostics["foldseek_su_status"] == "ok"
                                        else None),
            "family_counts": family_counts,
            "sequence_status_counts": sequence_status_counts,
            "settings": {
                "ranking": "production_quality_descending_then_result_id",
                "eligibility": "trex.evidence.attribution.is_canonical_su_record",
                "observation_profile": profile,
                "su_tm_score": su_tm_score,
                "su_tm_score_source": tm_source,
                "fallback_binder_chain": binder_chain,
                "sequence_identity": sequence_identity,
                "sequence_coverage": sequence_coverage,
                "annotate_dedup": annotate_dedup,
                "require_structure_artifact": require_structure_artifact,
                "copy_structures": copy_pdbs,
                "overwrite": overwrite,
            },
        }
    )

    # Publish only after every structure and manifest has been written.
    with _atomic_export_directory(out_dir) as staging_dir:
        _write_export_artifacts(
            staging_dir=staging_dir,
            archive_root=archive.root.resolve(),
            target_id=target_id,
            diagnostics=diagnostics,
            rows=rows,
            copy_pdbs=copy_pdbs,
        )
    return diagnostics


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Export best-N strict binders by score for a wet-lab order"
    )
    p.add_argument("--archive-root", type=Path, required=True)
    p.add_argument("--target-id", required=True)
    p.add_argument("--n", "--N", dest="n", type=int, default=100)
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="default: <archive-root>_best<n>_export beside the archive",
    )
    p.add_argument(
        "--no-copy", action="store_true", help="manifest only; do not copy PDB files"
    )
    p.add_argument(
        "--no-dedup", action="store_true", help="skip foldseek/mmseqs bin annotation"
    )
    p.add_argument("--foldseek-binary", default="foldseek")
    p.add_argument("--mmseqs-binary", default="mmseqs")
    p.add_argument("--su-tm-score", type=float, default=None,
                   help="default: the run's recorded SU TM (run_provenance.json), else 0.60")
    p.add_argument("--sequence-identity", type=float, default=0.90)
    p.add_argument("--sequence-coverage", type=float, default=0.80)
    p.add_argument("--allow-missing-structure", action="store_true")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="replace only a prior T-REX export; reject unrelated files",
    )
    args = p.parse_args(argv)

    try:
        archive_root = args.archive_root.expanduser().resolve()
        if not archive_root.is_dir():
            raise ValueError(f"archive root is not a directory: {archive_root}")
        out_dir = (
            args.out_dir.expanduser().resolve()
            if args.out_dir is not None
            else default_out_dir(archive_root, args.n)
        )
        diagnostics = export_best_n(
            Archive(archive_root),
            target_id=args.target_id,
            n=args.n,
            out_dir=out_dir,
            copy_pdbs=not args.no_copy,
            annotate_dedup=not args.no_dedup,
            foldseek_binary=args.foldseek_binary,
            mmseqs_binary=args.mmseqs_binary,
            require_structure_artifact=not args.allow_missing_structure,
            su_tm_score=args.su_tm_score,
            sequence_identity=args.sequence_identity,
            sequence_coverage=args.sequence_coverage,
            overwrite=args.overwrite,
        )
        manifest_csv = out_dir / "manifest.csv"
        print(
            json.dumps(
                {
                    "schema": BEST_N_OUTPUT_SCHEMA,
                    "archive_root": str(archive_root),
                    "out_dir": str(out_dir),
                    "manifest_json": str(out_dir / "manifest.json"),
                    "manifest_csv": str(manifest_csv),
                    "diagnostics": diagnostics,
                },
                indent=2,
            )
        )
        return 0
    except (OSError, ValueError) as exc:
        print(f"trex-export: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
