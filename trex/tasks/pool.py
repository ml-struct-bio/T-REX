"""Read-only, provenance-preserving index across independently run task archives."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from .contracts import content_hash
from .evidence import cards_from_archive
from .profiles import digest, load_bundle


def pool_archives(pairs: list[tuple[Path, Path]]) -> dict:
    """Pool sources by binder sequence without trusting archive-local result IDs.

    This is an index, not a scored portfolio: states from different hotspot
    profiles must not be silently interpreted as replicate measurements.
    """
    if not pairs:
        raise ValueError("At least one bundle/archive pair is required")
    baseline = None
    candidates: dict[str, dict] = {}
    archives = []
    identities: dict[str, dict] = {}
    seen_archives: set[Path] = set()
    for bundle_path, archive_path in pairs:
        bundle = load_bundle(bundle_path)
        state = bundle.states[bundle.primary_state]
        if not state.structure:
            raise ValueError("Pooling requires a verified target structure")
        contract = (state.target_sequence, state.structure["sha256"],
                    bundle.protocol_id, bundle.protocol_sha256)
        if baseline is None:
            baseline = contract
        elif contract != baseline:
            raise ValueError("Archive profiles disagree on target or canonical scoring protocol")
        archive = Path(archive_path).expanduser().resolve()
        if archive in seen_archives:
            raise ValueError("Same archive supplied twice")
        seen_archives.add(archive)
        cards, report = cards_from_archive(bundle, archive)
        archives.append({"bundle": str(bundle.path), "bundle_sha256": bundle.sha256,
                         "target_id": state.target_id, **report})
        for card in cards:
            row = candidates.setdefault(card.sequence_sha256, {
                "candidate_id": card.candidate_id, "sequence_sha256": card.sequence_sha256,
                "sequence": card.sequence, "length": len(card.sequence),
                "sources": [], "observations": [],
            })
            if row["sequence"] != card.sequence:
                raise ValueError("Binder sequence hash collision")
            references = {}
            for source in card.sources:
                global_id = "source_" + content_hash({
                    "archive": str(archive),
                    "target_id": state.target_id,
                    "result_id": source["result_id"],
                    "artifact_sha256": source["artifact_sha256"],
                    "sequence_sha256": card.sequence_sha256,
                })
                payload = {"global_result_id": global_id, "archive": str(archive),
                           "target_id": state.target_id, **source}
                prior = identities.setdefault(global_id, payload)
                if prior != payload:
                    raise ValueError("Conflicting globally identified source")
                if payload not in row["sources"]:
                    row["sources"].append(payload)
                references["result:" + source["result_id"]] = global_id
            for observation in card.observations:
                global_id = references.get(observation.reference_id)
                if global_id is None:
                    raise ValueError("Canonical observation has no matching source")
                payload = {"global_result_id": global_id, "archive": str(archive),
                           "target_id": state.target_id, **asdict(observation)}
                if payload not in row["observations"]:
                    row["observations"].append(payload)
    result = []
    for row in candidates.values():
        row["sources"].sort(key=lambda item: item["global_result_id"])
        row["observations"].sort(key=lambda item: (
            item["global_result_id"], item["state_id"], item["metric"]))
        row["source_count"] = len(row["sources"])
        by_source: dict[str, set[str]] = {}
        for item in row["observations"]:
            by_source.setdefault(item["global_result_id"], set()).add(item["metric"])
        axes = {"af2.ipae", "af2.plddt", "af2.binder_rmsd"}
        row["canonical_evaluation_count"] = sum(axes <= metrics for metrics in by_source.values())
        row["verified_ipae_count"] = sum("af2.ipae" in metrics for metrics in by_source.values())
        result.append(row)
    result.sort(key=lambda item: item["sequence_sha256"])
    return {
        "schema": "trex.task-archive-pool.v1",
        "interpretation": "provenance_index_only_not_ranked_or_submission_ready",
        "target_sequence_sha256": digest(baseline[0]),
        "target_structure_sha256": baseline[1],
        "protocol_id": baseline[2], "protocol_sha256": baseline[3],
        "archives": archives, "candidates": result,
    }
