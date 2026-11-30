"""Pure evidence reduction for one live campaign tick.

Clustering is performed by :mod:`trex.tick.evidence_clustering`; this module
turns those bins plus execution history into an ``EvidenceSummary``. It performs
no archive writes.
"""

from __future__ import annotations

from dataclasses import dataclass, replace, field
from typing import Any

from ..evidence.attribution import is_canonical_su_record, is_near_miss_credit
from ..diversity_profile import tm06_only
from ..evidence_reducer import near_miss_pool_key, reduce_evidence
from ..schemas import ActionCandidate, EvidenceSummary, HypothesisCard, ResultRecord, TargetConstraint
from ..success_criteria import is_near_miss
from ..sequence_clusterer import STRICT_SEQUENCE_CLUSTER_KEY, strict_sequence_cluster_id
from .evidence_clustering import ResultClusteringResult


STRICT_SU_COLLAPSE_MIN_COUNT = 4


@dataclass(frozen=True)
class EvidenceAssemblyRequest:
    """All explicit scientific and runtime inputs to evidence reduction."""

    target: TargetConstraint
    tick_id: str
    tick_id_int: int
    elapsed_wall_h: float
    remaining_wall_h: float
    pending_children: int
    inflight_gpu_h: float
    results: list[ResultRecord]
    hypotheses: list[HypothesisCard]
    spawning_actions: dict[str, ActionCandidate]
    prior_evidence: list[EvidenceSummary]
    clustering: ResultClusteringResult
    window_size: int
    worker_wall_gpu_count: int
    enable_exemplars: bool
    charged_gpu_count: float | None
    charged_gpu_h_total: float | None
    charged_gpu_h_recent: float | None
    charged_gpu_h_scope: str
    recent_ticks_history: list[dict[str, Any]]
    execution_realization: dict[str, Any]
    evaluation_state: dict[str, Any] = field(default_factory=dict)
    # Whole-archive invalid finals by rejection label and by family. Defaulted (empty) for
    # callers without a tranche ledger.
    invalid_final_health: dict[str, Any] = field(default_factory=dict)
    evaluation_policy: object | None = None
    # Wall-clock recent window (hours) and its worker-wall GPU-h; None = record window.
    recent_window_h: float | None = None
    recent_allocated_worker_gpu_h: float | None = None
    archive_id: str | None = None
    source_result_refs: dict = field(default_factory=dict)
    recent_window: dict | None = None


@dataclass(frozen=True)
class EvidenceAssemblyResult:
    """Evidence records and stable counters used by user-facing summaries."""

    evidence: EvidenceSummary
    all_result_count: int
    window_result_count: int
    strict_total: int
    strict_window: int
    family_signals: dict = field(default_factory=dict)


def _su_bin_key(result: ResultRecord) -> str | None:
    value = result.bins.get("foldseek_su") if result.bins else None
    return str(value) if value else None


def _tick_to_int(tick_id: str | None) -> int | None:
    if not tick_id:
        return None
    # Reviews and checkpoints carry the controller round.
    tick_id = tick_id.removesuffix("_control")
    for prefix in ("checkpoint", "tick"):
        if tick_id.startswith(prefix) and tick_id[len(prefix):].isdigit():
            return int(tick_id[len(prefix):])
    if tick_id.startswith("t_") and tick_id[2:].isdigit():
        return int(tick_id[2:])
    if tick_id.isdigit():
        return int(tick_id)
    return None


def _anchor_observed_tick(prior_evidence, *, anchor_gpu_h: float, current_tick: int,
                          founder_tick: int) -> int:
    """The evidence tick that first observed the record anchor of ``gpu_h_since_last_su``.

    The anchor is the completed worker GPU-h, in archive order, through the last strict record
    that founded a new structural cluster. That record's tick_id is the tick that launched it; its
    result is observed one or more ticks later. The observing tick is the
    earliest prior evidence whose ``recorded_gpu_h_total`` (the same sum over the same target's
    results) covers the anchor; if none does, this tick observed it. ``prior_evidence`` is the
    target's history in archive order, which is tick order: one decision call runs at a time and
    the round number resumes from the archive. Collection-time windows are selected separately.
    Used for a history without recorded anchors, and for an anchor that is older than the
    previous row's recorded anchor (``_recorded_anchor_tick``)."""
    for previous in prior_evidence:
        total = getattr(previous, "recorded_gpu_h_total", None)
        if total is None:
            # A row without recorded_gpu_h_total (a hand-built row, or an archive that does not
            # record it; the field is required, so current archives carry it) cannot say
            # whether it had observed the record: count from the founder record's own tick_id,
            # its launch tick.
            return founder_tick
        if float(total) >= anchor_gpu_h - 1e-9:
            tick = _tick_to_int(getattr(previous, "tick_id", None))
            return founder_tick if tick is None else tick
    return current_tick


def _recorded_anchor_tick(prior_evidence, anchor_result_id: str, results, *, current_tick: int) -> int | None:
    """The evidence tick that first observed ``anchor_result_id`` as the record anchor.

    Proton blinding withholds lambda>0 L rows and reveals them later at their earlier archive
    position, so an earlier tick's GPU-h total does not show which records it saw. Each evidence row
    records its anchor (``su_anchor_result_id``) and the tick that first observed it
    (``su_anchor_tick``): the earliest prior row with the same anchor gives that tick (its own tick
    when it recorded none). An anchor no prior row recorded is placed, in this tick's archive order
    (``results``, the list the anchor was found in), against the anchor P the previous row recorded:
    (a) after P (a newly archived founder, or one revealed after P): this tick first observes it;
    also when P is not in ``results`` (e.g. withheld again), as it cannot be placed: newer.
    (b) before P (a reclustering merge made an older record the archive-last founder): an earlier
    tick observed it. None: the caller dates it by GPU-h coverage, as gpu_h_since_last_su measures
    it (exact without blinding; a blinded older record revealed now may be dated too early).
    (c) no P (before any SU, or a previous row that recorded no anchor): this tick when every prior row
    records an anchor tick; else None and the caller keeps the GPU-h coverage rule."""
    for previous in prior_evidence:
        if getattr(previous, "su_anchor_result_id", None) == anchor_result_id:
            tick = getattr(previous, "su_anchor_tick", None)
            return tick if tick is not None else _tick_to_int(getattr(previous, "tick_id", None))
    previous_anchor = getattr(prior_evidence[-1], "su_anchor_result_id", None) if prior_evidence else None
    if previous_anchor is not None:
        position: dict[str, int] = {}
        for index, result in enumerate(results):
            position.setdefault(result.result_id, index)
        if previous_anchor in position and position[anchor_result_id] < position[previous_anchor]:
            return None  # (b)
        return current_tick  # (a)
    if all(getattr(previous, "su_anchor_tick", None) is not None for previous in prior_evidence):
        return current_tick
    return None


def assemble_tick_evidence(
    request: EvidenceAssemblyRequest,
) -> EvidenceAssemblyResult:
    """Reduce clustered results into the immutable live-tick evidence record."""

    results = request.results
    clustering = request.clustering
    from ..evidence.recent_window import select, new_su
    window_results = (select(results,request.recent_window,request.spawning_actions)
                      if request.recent_window is not None else results[len(results)-request.window_size:])

    def is_strict(result: ResultRecord) -> bool:
        return is_canonical_su_record(result, request.spawning_actions)

    def su_bins(records: list[ResultRecord]) -> set[str]:
        return {
            key
            for result in records
            if is_strict(result)
            for key in [_su_bin_key(result)]
            if key is not None
        }

    def sequence_bins(records: list[ResultRecord]) -> set[str]:
        return {
            str(value)
            for result in records
            if is_strict(result)
            for value in [
                strict_sequence_cluster_id(result)
            ]
            if value
        }

    def strict_records(records: list[ResultRecord]) -> list[ResultRecord]:
        return [result for result in records if is_strict(result)]

    strict_window = sum(1 for result in window_results if is_strict(result))
    strict_total = sum(1 for result in results if is_strict(result))

    structure_bin_counts: dict[str, int] = {}
    for result in window_results:
        structure_bin = result.bins.get("foldseek") if result.bins else None
        if structure_bin:
            structure_bin_counts[structure_bin] = (
                structure_bin_counts.get(structure_bin, 0) + 1
            )
    binned_result_count = sum(structure_bin_counts.values())
    duplicate_fraction = (
        1.0 - len(structure_bin_counts) / max(1, binned_result_count)
        if structure_bin_counts
        else None
    )
    top_bin_share = (
        max(structure_bin_counts.values()) / max(1, binned_result_count)
        if structure_bin_counts
        else None
    )

    tm06 = tm06_only()

    def near_miss_key(result: ResultRecord) -> str:
        bins = result.bins or {}
        if tm06:
            # Dedup inside the near-miss pool only.
            return near_miss_pool_key(result, clustering.near_miss_cluster_by_result_id)
        return (
            bins.get("foldseek_near_miss")
            or bins.get("foldseek")
            or bins.get("refilter_source")
            or result.result_id
        )

    window_near_miss = [result for result in window_results if is_near_miss_credit(result)]
    near_miss_count = len({near_miss_key(result) for result in window_near_miss})
    # The cumulative near-miss rows/clusters beside the windowed cluster count.
    total_near_miss = [result for result in results if is_near_miss_credit(result)]
    near_miss_clusters_total = len({near_miss_key(result) for result in total_near_miss})

    run_su_count = len(su_bins(results))
    window_ids = {r.result_id for r in window_results}
    pre_window_results = ([r for r in results if r.result_id not in window_ids]
                          if request.recent_window is not None else
                          results[:len(results)-request.window_size] if len(results)>request.window_size else [])
    run_su_count_delta = max(
        0,
        run_su_count - len(su_bins(pre_window_results)),
    )
    # An untrusted SU pass (failed, partial coverage) is unknown, not
    # zero. The last trusted evidence is carried forward and marked as such.
    previous_evidence = request.prior_evidence[-1] if request.prior_evidence else None
    strict_now = strict_records(results)
    if all(_su_bin_key(result) is not None for result in strict_now):
        su_basis = "trusted"           # no strict record (SU is 0), or every one has its SU key
    elif clustering.foldseek_su_status == "disabled":
        su_basis = "disabled"          # no SU pass configured: no SU credit
    else:
        su_basis = "carried_forward" if previous_evidence is not None else "untrusted_no_prior"
    su_carried = False
    if su_basis == "carried_forward":
        # The keyed records give a lower bound; a count above the previous one is new SU.
        previous_su = int(previous_evidence.run_su_count or 0)
        su_carried = run_su_count <= previous_su
        run_su_count = max(previous_su, run_su_count)
        run_su_count_delta = 0 if su_carried else run_su_count_delta

    strict_su_window_counts: dict[str, int] = {}
    for result in strict_records(window_results):
        structure_su_bin = (result.bins or {}).get("foldseek_su")
        if structure_su_bin:
            strict_su_window_counts[structure_su_bin] = (
                strict_su_window_counts.get(structure_su_bin, 0) + 1
            )
    strict_su_top_bin_share: float | None = None
    strict_su_window_total = sum(strict_su_window_counts.values())
    if strict_su_window_total >= STRICT_SU_COLLAPSE_MIN_COUNT:
        strict_su_top_bin_share = (
            max(strict_su_window_counts.values())
            / max(1, strict_su_window_total)
        )

    seq_unique_strict_count = clustering.seq_unique_strict_count
    seq_unique_strict_delta = clustering.seq_unique_strict_delta
    joint_struct_seq_unique_count = clustering.joint_struct_seq_unique_count
    seq_duplicate_fraction = clustering.seq_duplicate_fraction
    top_seq_bin_share = clustering.top_seq_bin_share
    if (
        clustering.strict_result_ids
        and clustering.sequence_dedup_status == "ok"
    ):
        all_sequence_bins = sequence_bins(results)
        sequence_binned_count = sum(
            1
            for result in strict_records(results)
            if strict_sequence_cluster_id(result)
        )
        sequence_has_full_coverage = (
            sequence_binned_count == len(clustering.strict_result_ids)
        )
        if sequence_has_full_coverage:
            seq_unique_strict_count = len(all_sequence_bins)
            seq_unique_strict_delta = max(
                0,
                len(all_sequence_bins) - len(sequence_bins(pre_window_results)),
            )
            if (
                clustering.foldseek_su_status == "ok"
                and clustering.foldseek_su_coverage is not None
                and clustering.foldseek_su_coverage >= 0.999
            ):
                structure_sequence_pairs = {
                    (
                        (result.bins or {}).get("foldseek_su"),
                        strict_sequence_cluster_id(result),
                    )
                    for result in strict_records(results)
                    if (result.bins or {}).get("foldseek_su")
                    and strict_sequence_cluster_id(result)
                }
                joint_struct_seq_unique_count = len(structure_sequence_pairs)

        sequence_window_counts: dict[str, int] = {}
        for result in strict_records(window_results):
            sequence_bin = (
                strict_sequence_cluster_id(result)
            )
            if sequence_bin:
                sequence_window_counts[sequence_bin] = (
                    sequence_window_counts.get(sequence_bin, 0) + 1
                )
        sequence_binned_window_count = sum(sequence_window_counts.values())
        if sequence_window_counts:
            sequence_repeats = sum(
                count
                for count in sequence_window_counts.values()
                if count > 1
            )
            seq_duplicate_fraction = (
                sequence_repeats / max(1, sequence_binned_window_count)
            )
            top_seq_bin_share = (
                max(sequence_window_counts.values())
                / max(1, sequence_binned_window_count)
            )

    recorded_gpu_h_total = sum(result.gpu_h for result in results)
    scientific_su_seen: set[str] = set()
    scientific_su_hwm_gpu_h = 0.0
    hwm_tick = 0
    su_anchor_result_id = None  # The archive-last founder, the record of scientific_su_hwm_gpu_h
    cumulative_gpu_h = 0.0
    for result in results:
        cumulative_gpu_h += float(result.gpu_h or 0.0)
        if not is_strict(result):
            continue
        su_key = _su_bin_key(result)
        if su_key is None or su_key in scientific_su_seen:
            continue
        scientific_su_seen.add(su_key)
        scientific_su_hwm_gpu_h = cumulative_gpu_h
        hwm_tick = _tick_to_int(result.tick_id) or hwm_tick
        su_anchor_result_id = result.result_id

    previous_run_su_hwm = max(
        (
            int(
                getattr(previous, "run_su_hwm", None)
                or getattr(previous, "run_su_count", 0)
                or 0
            )
            for previous in request.prior_evidence
        ),
        default=0,
    )
    run_su_hwm = max(previous_run_su_hwm, run_su_count)
    run_su_hwm_delta = max(0, run_su_hwm - previous_run_su_hwm)
    worker_wall_gpu_count = float(max(1, int(request.worker_wall_gpu_count or 3)))
    allocated_worker_gpu_h_total = max(
        0.0,
        float(request.elapsed_wall_h or 0.0) * worker_wall_gpu_count,
    )
    hwm_advanced_this_tick = bool(request.prior_evidence) and run_su_hwm_delta > 0
    new_scientific_su_this_tick = hwm_advanced_this_tick or (
        bool(scientific_su_seen)
        and (
            hwm_tick == request.tick_id_int
            or (
                hwm_tick == 0
                and run_su_count > previous_run_su_hwm
            )
        )
    )
    if hwm_advanced_this_tick:
        scientific_su_hwm_gpu_h = recorded_gpu_h_total
    inflight_gpu_h = max(0.0, request.inflight_gpu_h)
    dry_gpu_h_total = (
        recorded_gpu_h_total
        if new_scientific_su_this_tick
        else recorded_gpu_h_total + inflight_gpu_h
    )
    gpu_h_since_last_su = max(
        0.0,
        dry_gpu_h_total - scientific_su_hwm_gpu_h,
    )
    # The tick count uses the GPU-h anchor above, counted from the evidence tick that first
    # observed it. A rise of the high-water mark resets both at this tick only. Before any SU both
    # count from the run start (0 GPU-h, tick 0). That tick is read from the anchor each earlier
    # evidence row recorded (proton blinding can reveal a row later at an earlier archive position):
    # a recovery to an anchor recorded before counts from its recorded tick. A record no earlier
    # row recorded counts from this tick when it follows the previous row's anchor in archive order
    # (newly archived or revealed), and from the tick whose GPU-h total covers it when it precedes
    # it (a merge made an older record the archive-last founder, as gpu_h counts from it). A
    # history without recorded anchors keeps the GPU-h coverage rule. A row revealed before the
    # founder in archive order changes neither field's anchor.
    if hwm_advanced_this_tick:
        su_tick = request.tick_id_int
    elif scientific_su_seen:
        su_tick = _recorded_anchor_tick(request.prior_evidence, su_anchor_result_id, results,
                                        current_tick=request.tick_id_int)
        if su_tick is None:
            su_tick = _anchor_observed_tick(request.prior_evidence, anchor_gpu_h=scientific_su_hwm_gpu_h,
                                            current_tick=request.tick_id_int, founder_tick=hwm_tick)
    else:
        su_tick = 0
    ticks_since_last_su = max(0, request.tick_id_int - su_tick)
    su_anchor_tick = su_tick
    if su_carried:
        # Without SU keys for every strict record the high-water mark cannot be located
        # in this tick's records; advance the previous values by this tick's work.
        # (completed + in-flight now) - (completed + in-flight then), so a job in
        # flight at the previous tick is not counted again when it completes.
        previous_tick = _tick_to_int(previous_evidence.tick_id)
        gpu_h_since_last_su = (float(previous_evidence.gpu_h_since_last_su or 0.0)
                               + max(0.0, recorded_gpu_h_total + inflight_gpu_h
                                     - float(previous_evidence.recorded_gpu_h_total or 0.0)
                                     - float(previous_evidence.inflight_gpu_h or 0.0)))
        ticks_since_last_su = (int(previous_evidence.ticks_since_last_su or 0)
                               + max(0, request.tick_id_int - (previous_tick or request.tick_id_int)))
        su_anchor_result_id = getattr(previous_evidence, "su_anchor_result_id", None)  # Carried too
        su_anchor_tick = getattr(previous_evidence, "su_anchor_tick", None)

    family_signals = {}
    evidence = reduce_evidence(
        _family_signals_out=family_signals,
        archive_id=request.archive_id,
        source_result_refs=request.source_result_refs,
        policy=request.evaluation_policy,
        recent_allocated_worker_gpu_h=(request.recent_allocated_worker_gpu_h if request.recent_allocated_worker_gpu_h is not None
                                 else 0. if request.recent_window is not None else None),
        tick_id=request.tick_id,
        target_id=request.target.target_id,
        target_class=request.target.target_class,
        elapsed_wall_h=request.elapsed_wall_h,
        remaining_wall_h=request.remaining_wall_h,
        pending_children=request.pending_children,
        execution_realization=request.execution_realization,
        recorded_gpu_h_total=recorded_gpu_h_total,
        worker_wall_gpu_count=worker_wall_gpu_count,
        allocated_worker_gpu_h_total=allocated_worker_gpu_h_total,
        run_su_hwm=run_su_hwm,
        run_su_hwm_delta=run_su_hwm_delta,
        gpu_h_since_last_su=gpu_h_since_last_su,
        ticks_since_last_su=ticks_since_last_su,
        all_results=results,
        window_results=window_results,
        run_su_count=run_su_count,
        run_su_count_delta=run_su_count_delta,
        duplicate_fraction=duplicate_fraction,
        near_miss_count=near_miss_count,
        top_bin_share=top_bin_share,

        spawning_actions=request.spawning_actions,
        enable_exemplars=request.enable_exemplars,
        foldseek_su_status=clustering.foldseek_su_status,
        foldseek_su_coverage=clustering.foldseek_su_coverage,
        strict_su_top_bin_share=strict_su_top_bin_share,
        clustering_receipts=clustering.clustering_receipts,
        structure_dedup_scope=clustering.structure_dedup_scope,
        structure_dedup_fallback_count=clustering.structure_dedup_fallback_count,
        foldseek_archive_status=clustering.foldseek_archive_status,
        foldseek_archive_coverage=clustering.foldseek_archive_coverage,
        foldseek_archive_result_scope=clustering.foldseek_archive_result_scope,
        whole_archive_structure_dedup_scope=(
            clustering.whole_archive_structure_dedup_scope
        ),
        whole_archive_structure_dedup_fallback_count=(
            clustering.whole_archive_structure_dedup_fallback_count
        ),
        sequence_dedup_status=clustering.sequence_dedup_status,
        sequence_dedup_coverage=clustering.sequence_dedup_coverage,
        near_miss_dedup_status=clustering.near_miss_dedup_status,
        near_miss_dedup_coverage=clustering.near_miss_dedup_coverage,
        near_miss_cluster_by_result_id=(
            clustering.near_miss_cluster_by_result_id
        ),
        seq_unique_strict_count=seq_unique_strict_count,
        seq_unique_strict_delta=seq_unique_strict_delta,
        joint_struct_seq_unique_count=joint_struct_seq_unique_count,
        seq_duplicate_fraction=seq_duplicate_fraction,
        top_seq_bin_share=top_seq_bin_share,
        charged_gpu_count=request.charged_gpu_count,
        charged_gpu_h_total=request.charged_gpu_h_total,
        charged_gpu_h_recent=request.charged_gpu_h_recent,
        charged_gpu_h_scope=request.charged_gpu_h_scope,
        hypotheses=request.hypotheses,
    )
    evidence = replace(
        evidence,
        recent_ticks_history=(
            request.recent_ticks_history
            if request.recent_ticks_history
            else evidence.recent_ticks_history
        ),

        invalid_final_health=request.invalid_final_health,
        evaluation_state=request.evaluation_state,
        recent_window_size=request.window_size,
        recent_window_records=len(window_results),
        near_miss_rows_recent=len(window_near_miss),
        near_miss_rows_total=len(total_near_miss),
        near_miss_clusters_total=near_miss_clusters_total,
        su_basis=su_basis,
        inflight_gpu_h=inflight_gpu_h,
        su_anchor_result_id=su_anchor_result_id,  # never shown to an LLM
        su_anchor_tick=su_anchor_tick,
        recent_window_h=request.recent_window_h,
        recent_allocated_worker_gpu_h=request.recent_allocated_worker_gpu_h,
    )
    if request.recent_window is not None:
        delta = new_su(results,request.recent_window,request.spawning_actions,
                       su_status=clustering.foldseek_su_status)
        denominator = request.recent_allocated_worker_gpu_h
        evidence = replace(evidence,route_ledger={'recent_window':dict(request.recent_window)},
            run_su_count_delta=delta,
            su_per_gpu_h_recent=(delta/denominator if delta is not None and denominator is not None and denominator>0 else None),
            run_su_per_charged_gpu_h_recent=(delta/request.charged_gpu_h_recent if delta is not None
                and request.charged_gpu_h_recent is not None and request.charged_gpu_h_recent>0 else None))
    return EvidenceAssemblyResult(
        evidence=evidence,
        all_result_count=len(results),
        window_result_count=len(window_results),
        strict_total=strict_total,
        strict_window=strict_window,
        family_signals=family_signals,
    )


__all__ = [
    "EvidenceAssemblyRequest",
    "EvidenceAssemblyResult",
    "assemble_tick_evidence",
]
