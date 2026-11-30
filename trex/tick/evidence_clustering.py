"""Structural and sequence clustering for live-tick evidence.

This phase is the only evidence phase that mutates ``ResultRecord.bins``.  The
mutation is deliberate: downstream reducer, panel, and selector logic must all
observe the same cached Foldseek/MMseqs assignments during a tick.  It never
writes records to the archive.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# _fallback_binder_chain_id lives in evidence.attribution; re-exported here.
from ..evidence.attribution import _fallback_binder_chain_id, is_canonical_su_record, is_near_miss_credit
from ..schemas import ActionCandidate, ResultRecord, TargetConstraint
from ..success_criteria import is_near_miss
from ..sequence_clusterer import STRICT_SEQUENCE_CLUSTER_KEY
from ..diversity_profile import active_profile, thresholds as profile_thresholds, tm06_only
from .config import FoldseekConfig, SequenceDedupConfig


@dataclass(frozen=True)
class ResultClusteringRequest:
    """Inputs required to assign live evidence-clustering bins."""

    results: list[ResultRecord]
    target: TargetConstraint
    spawning_actions: dict[str, ActionCandidate]
    window_size: int
    foldseek_config: FoldseekConfig
    sequence_config: SequenceDedupConfig
    recent_result_ids: frozenset[str] | None = None


@dataclass(frozen=True)
class ResultClusteringResult:
    """Deduplication provenance and diagnostics consumed by evidence assembly."""

    strict_result_ids: frozenset[str]
    foldseek_su_status: str = "disabled"
    foldseek_su_coverage: float | None = None
    structure_dedup_scope: str = "disabled"
    structure_dedup_fallback_count: int = 0
    foldseek_archive_status: str = "disabled"
    foldseek_archive_coverage: float | None = None
    foldseek_archive_result_scope: str = "lifetime_or_unknown"
    whole_archive_structure_dedup_scope: str = "disabled"
    whole_archive_structure_dedup_fallback_count: int = 0
    near_miss_dedup_status: str = "disabled"
    near_miss_dedup_coverage: float | None = None
    near_miss_cluster_by_result_id: dict[str, str] = field(default_factory=dict)
    clustering_receipts: dict = field(default_factory=dict)
    sequence_dedup_status: str = "disabled"
    sequence_dedup_coverage: float | None = None
    seq_unique_strict_count: int | None = None
    seq_unique_strict_delta: int | None = None
    joint_struct_seq_unique_count: int | None = None
    seq_duplicate_fraction: float | None = None
    top_seq_bin_share: float | None = None


def pool_cluster_ids(cluster_by_result_id: dict[str, str], pool_scope: str) -> dict[str, str]:
    """Namespace cluster IDs by pool so equal Foldseek representatives in different
    pools (all-scored, strict, near-miss, root) can never be joined."""
    return {rid: f"{pool_scope}/{cid}" for rid, cid in cluster_by_result_id.items()}


def cluster_evidence_results(
    request: ResultClusteringRequest,
) -> ResultClusteringResult:
    """Assign result bins and return complete deduplication provenance."""

    results = request.results
    target = request.target
    foldseek = request.foldseek_config
    sequence = request.sequence_config
    # Derived sequence assignments belong to this refresh, including disabled/failed runs.
    for result in results:
        result.bins.pop(STRICT_SEQUENCE_CLUSTER_KEY, None)
    # The active single-threshold profile declares one Foldseek TM per pool;
    # the configured SU and collapse thresholds must equal it. ``tm06`` is a fixed
    # name: it means "single-threshold feedback", whatever the profile's value.
    tm06 = tm06_only()
    profile = active_profile() if tm06 else None
    declared = profile_thresholds(profile) if tm06 else {}
    if tm06 and (foldseek.min_tm_score != declared["su"] or foldseek.collapse_tm_score != declared["collapse"]):
        raise ValueError(f"{profile} requires the declared thresholds su={declared['su']} and "
                         f"collapse={declared['collapse']} (got {foldseek.min_tm_score}, {foldseek.collapse_tm_score})")
    near_miss_tm_score = declared["near_miss_pool"] if tm06 else foldseek.collapse_tm_score
    if tm06:
        # Derived cache bins are not immutable raw observations. A failed refresh
        # must not expose a prior profile's assignments as current observations.
        for result in results:
            for key in list(result.bins):
                if key in {"foldseek", "foldseek_su", "foldseek_near_miss"} or "tm08" in key or "tm05" in key:
                    result.bins.pop(key)
    strict_result_ids = {
        result.result_id
        for result in results
        if result.target_id == target.target_id and is_canonical_su_record(result, request.spawning_actions)
    }
    near_miss_result_ids = {
        result.result_id
        for result in results
        if result.target_id == target.target_id and is_near_miss_credit(result)
    }

    foldseek_su_status = "disabled"
    foldseek_su_coverage: float | None = None
    structure_dedup_scope = "disabled"
    structure_dedup_fallback_count = 0
    foldseek_archive_status = "disabled"
    foldseek_archive_coverage: float | None = None
    foldseek_archive_result_scope = "lifetime_or_unknown"
    whole_archive_structure_dedup_scope = "disabled"
    whole_archive_structure_dedup_fallback_count = 0
    near_miss_dedup_status = "disabled"
    near_miss_dedup_coverage: float | None = None
    near_miss_cluster_by_result_id: dict[str, str] = {}
    clustering_receipts = {}

    foldseek_binder_chain_id = _fallback_binder_chain_id(target)
    if foldseek.enabled and results:
        from ..clustering_cache import cluster_archive_pdbs_cached
        from ..foldseek_clusterer import _scored_pdb_path, apply_clusters_to_bins
        from ..foldseek_clusterer import live_pool_foldseek_threads
        foldseek_threads = live_pool_foldseek_threads()

        archive_window = max(foldseek.whole_archive_window, request.window_size)
        recent_scored_result_ids = [
            result.result_id
            for result in results
            if result.target_id == target.target_id
            and _scored_pdb_path(result) is not None
        ][-archive_window:]
        if request.recent_result_ids is not None:
            recent_scored_result_ids = list(dict.fromkeys([*recent_scored_result_ids,
                *(r.result_id for r in results if r.result_id in request.recent_result_ids
                  and r.target_id == target.target_id and _scored_pdb_path(r) is not None)]))
        archive_clusters = cluster_archive_pdbs_cached(
            results,
            target_id=target.target_id,
            foldseek_binary=foldseek.binary,
            min_tm_score=foldseek.collapse_tm_score,
            timeout_seconds=foldseek.timeout_seconds,
            only_result_ids=set(recent_scored_result_ids),
            binder_chain_id=foldseek_binder_chain_id,
            **({"pool_scope": f"{profile}:all_scored"} if tm06 else {}),
            threads=foldseek_threads,
        )
        updated_count = apply_clusters_to_bins(
            results,
            pool_cluster_ids(archive_clusters.cluster_by_result_id, f"{profile}:all_scored")
            if tm06 else archive_clusters.cluster_by_result_id,
        )
        foldseek_archive_status = archive_clusters.status
        if tm06:
            clustering_receipts["all_scored"] = archive_clusters.provenance
        foldseek_archive_coverage = (
            updated_count / archive_clusters.n_structures
            if archive_clusters.n_structures > 0
            else None
        )
        foldseek_archive_result_scope = f"recent_scored_window_{archive_window}"
        whole_archive_structure_dedup_scope = archive_clusters.structure_scope
        whole_archive_structure_dedup_fallback_count = archive_clusters.n_scope_fallback
        print(
            f"  [foldseek] status={archive_clusters.status} "
            f"scope={foldseek_archive_result_scope} "
            f"n_structures={archive_clusters.n_structures} "
            f"n_clusters={archive_clusters.n_clusters} "
            f"n_updated={updated_count} "
            f"struct_scope={archive_clusters.structure_scope} "
            f"scope_fallback={archive_clusters.n_scope_fallback}",
            flush=True,
        )
        if (
            archive_clusters.status not in {"ok", "no_structures"}
            and archive_clusters.stderr_tail
        ):
            print(
                f"  [foldseek] stderr_tail: {archive_clusters.stderr_tail[:200]}",
                flush=True,
            )

        if strict_result_ids:
            strict_clusters = cluster_archive_pdbs_cached(
                results,
                target_id=target.target_id,
                foldseek_binary=foldseek.binary,
                min_tm_score=foldseek.min_tm_score,
                timeout_seconds=foldseek.timeout_seconds,
                only_result_ids=strict_result_ids,
                binder_chain_id=foldseek_binder_chain_id,
                **({"pool_scope": f"{profile}:canonical_strict"} if tm06 else {}),
                threads=foldseek_threads,
            )
            strict_map = (pool_cluster_ids(strict_clusters.cluster_by_result_id, f"{profile}:canonical_strict")
                          if tm06 else dict(strict_clusters.cluster_by_result_id))
            strict_updated_count = apply_clusters_to_bins(
                results,
                strict_map,
                bin_key="foldseek_su",
            )
            foldseek_su_status = strict_clusters.status
            if tm06:
                clustering_receipts["canonical_strict"] = strict_clusters.provenance
            foldseek_su_coverage = len(
                strict_result_ids & set(strict_clusters.cluster_by_result_id)
            ) / len(strict_result_ids)
            structure_dedup_scope = strict_clusters.structure_scope
            structure_dedup_fallback_count = strict_clusters.n_scope_fallback
            print(
                f"  [foldseek:SU] strict_structures={strict_clusters.n_structures} "
                f"strict_clusters={strict_clusters.n_clusters} "
                f"status={strict_clusters.status} "
                f"n_updated={strict_updated_count} "
                f"coverage={foldseek_su_coverage:.2f} "
                f"scope={strict_clusters.structure_scope} "
                f"scope_fallback={strict_clusters.n_scope_fallback}",
                flush=True,
            )

        else:
            foldseek_su_status = "no_strict"
            structure_dedup_scope = whole_archive_structure_dedup_scope
            structure_dedup_fallback_count = (
                whole_archive_structure_dedup_fallback_count
            )

        if near_miss_result_ids:
            near_miss_clusters = cluster_archive_pdbs_cached(
                results,
                target_id=target.target_id,
                foldseek_binary=foldseek.binary,
                min_tm_score=near_miss_tm_score,
                timeout_seconds=foldseek.timeout_seconds,
                only_result_ids=near_miss_result_ids,
                binder_chain_id=foldseek_binder_chain_id,
                **({"pool_scope": f"{profile}:near_miss"} if tm06 else {}),
                threads=foldseek_threads,
            )
            near_miss_cluster_by_result_id = (
                pool_cluster_ids(near_miss_clusters.cluster_by_result_id, f"{profile}:near_miss")
                if tm06 else dict(near_miss_clusters.cluster_by_result_id)
            )
            near_miss_updated_count = apply_clusters_to_bins(
                results,
                near_miss_cluster_by_result_id,
                bin_key="foldseek_near_miss",
            )
            near_miss_dedup_status = near_miss_clusters.status
            if tm06:
                clustering_receipts["near_miss"] = near_miss_clusters.provenance
            near_miss_dedup_coverage = len(
                near_miss_result_ids & set(near_miss_cluster_by_result_id)
            ) / len(near_miss_result_ids)
            print(
                f"  [foldseek:near_miss] "
                f"near_structures={near_miss_clusters.n_structures} "
                f"near_clusters={near_miss_clusters.n_clusters} "
                f"status={near_miss_clusters.status} "
                f"n_updated={near_miss_updated_count} "
                f"coverage={near_miss_dedup_coverage:.2f} "
                f"scope={near_miss_clusters.structure_scope} "
                f"scope_fallback={near_miss_clusters.n_scope_fallback}",
                flush=True,
            )
        else:
            near_miss_dedup_status = "no_near_miss"
            near_miss_dedup_coverage = 1.0

    sequence_dedup_status = "disabled"
    sequence_dedup_coverage: float | None = None
    seq_unique_strict_count: int | None = None
    seq_unique_strict_delta: int | None = None
    joint_struct_seq_unique_count: int | None = None
    seq_duplicate_fraction: float | None = None
    top_seq_bin_share: float | None = None
    if sequence.enabled:
        if strict_result_ids:
            from ..clustering_cache import cluster_archive_sequences_cached
            from ..sequence_clusterer import apply_sequence_clusters_to_bins

            sequence_clusters = cluster_archive_sequences_cached(
                results,
                target_id=target.target_id,
                mmseqs_binary=sequence.binary,
                min_seq_id=sequence.min_seq_id,
                coverage=sequence.coverage,
                timeout_seconds=sequence.timeout_seconds,
                only_result_ids=strict_result_ids,
                binder_chain_id=_fallback_binder_chain_id(
                    target,
                    sequence.binder_chain_id,
                ),
            )
            sequence_updated_count = apply_sequence_clusters_to_bins(
                results,
                sequence_clusters.cluster_by_result_id,
            )
            sequence_dedup_status = sequence_clusters.status
            sequence_dedup_coverage = len(
                strict_result_ids & set(sequence_clusters.cluster_by_result_id)
            ) / len(strict_result_ids)
            print(
                f"  [mmseqs:{STRICT_SEQUENCE_CLUSTER_KEY}] "
                f"strict_sequences={sequence_clusters.n_sequences} "
                f"seq_clusters={sequence_clusters.n_clusters} "
                f"status={sequence_clusters.status} "
                f"n_updated={sequence_updated_count} "
                f"coverage={sequence_dedup_coverage:.2f}",
                flush=True,
            )
            if (
                sequence_clusters.status not in {"ok", "no_sequences"}
                and sequence_clusters.stderr_tail
            ):
                print(
                    f"  [mmseqs] stderr_tail: "
                    f"{sequence_clusters.stderr_tail[:200]}",
                    flush=True,
                )
        else:
            sequence_dedup_status = "no_strict"
            sequence_dedup_coverage = 1.0
            seq_unique_strict_count = 0
            seq_unique_strict_delta = 0
            joint_struct_seq_unique_count = 0

    return ResultClusteringResult(
        strict_result_ids=frozenset(strict_result_ids),
        foldseek_su_status=foldseek_su_status,
        foldseek_su_coverage=foldseek_su_coverage,
        structure_dedup_scope=structure_dedup_scope,
        structure_dedup_fallback_count=structure_dedup_fallback_count,
        foldseek_archive_status=foldseek_archive_status,
        foldseek_archive_coverage=foldseek_archive_coverage,
        foldseek_archive_result_scope=foldseek_archive_result_scope,
        whole_archive_structure_dedup_scope=whole_archive_structure_dedup_scope,
        whole_archive_structure_dedup_fallback_count=(
            whole_archive_structure_dedup_fallback_count
        ),
        near_miss_dedup_status=near_miss_dedup_status,
        near_miss_dedup_coverage=near_miss_dedup_coverage,
        near_miss_cluster_by_result_id=near_miss_cluster_by_result_id,
        clustering_receipts=clustering_receipts,
        sequence_dedup_status=sequence_dedup_status,
        sequence_dedup_coverage=sequence_dedup_coverage,
        seq_unique_strict_count=seq_unique_strict_count,
        seq_unique_strict_delta=seq_unique_strict_delta,
        joint_struct_seq_unique_count=joint_struct_seq_unique_count,
        seq_duplicate_fraction=seq_duplicate_fraction,
        top_seq_bin_share=top_seq_bin_share,
    )


__all__ = [
    "ResultClusteringRequest",
    "ResultClusteringResult",
    "cluster_evidence_results",
]
