"""Construct EvidenceSummary records; the advisory state label is the Planner's (trex.state_assessment).

Deterministic rules summarize archived results, lineage, unfinished work, and
resources for the Planner and Supervisor.
"""

from __future__ import annotations
from .output_identity import structure_file
from .evaluation_policy import record_policy

import hashlib
import json
import math
import statistics
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable

from .diversity_profile import active_profile, tm06_only
from .dedup_trust import near_miss_dedup_trusted as _near_miss_dedup_trusted
from .refilter_roles import (
    CANONICAL_SCORE_CONVERSION,
    PARENT_MODEL_REFOLD,
    infer_refilter_role,
)
from .success_criteria import (
    NEAR_PASS_MARGINS,
    STRICT_SUCCESS,
    is_joint_fail,
    is_near_miss,
    is_strict_success,
)
from .score_conversion import high_value_pending_score_conversion
from .panel import strict_margin_quality, strict_margin_units
from .evidence.family_signals import FamilySignals
from .execution_diagnostics import with_failure_counts
from .design_examples import RECENT_PATTERN, LIFETIME_BEST, LIFETIME_NEAR_MISS
from .schemas import ActionCandidate, AxisStat, DiagnosticMetricStat, EvidenceSummary, DesignExample, JointPatternCount, RouteValueSummary, ResultRecord

from .evidence.attribution import (
    _canonical_observation_scope,
    _infer_refilter_role_for_record,
    is_canonical_su_record as _is_canonical_su_record,
    is_near_miss_credit as _is_near_miss_credit,
    structural_label_conflict as _structural_label_conflict,
    structural_label_conflicts as _structural_label_conflicts,
    _lineage_parent_records,
    _refilter_role_for_record,
    _score_conversion_lineage_records,
    _score_conversion_parent_record,
    _su_key,
    _strict_su_owned,
    resolve_generating_family,
    resolve_generating_record,
)
from .evidence.route_identity import (
    _route_identity_for_record,
    canonical_config_signature,
    route_component_key,
    route_role_label,
)
from .evidence.route_values import build_route_value_summaries
from .evidence.sources import RouteSources


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StateClassifierConfig:
    profile: str = "legacy"
    eps_gpu_h: float = 0.5
    # Use cumulative worker compute for the cold-start gate; record-count windows can
    # contain many inexpensive outputs.
    min_cumulative_gpu_h: float = 1.0
    # Minimum recent SU per worker GPU-hour for productive classification.
    productive_su_rate: float = 0.04
    productive_max_dup: float = 0.60
    rescue_min_near_miss: int = 3
    rescue_axis_concentration: float = 0.50
    stalled_max_near_miss: int = 2
    stalled_top_bin_share: float = 0.75
    # Worker GPU-hours without a new SU required for deep-stall classification.
    deep_stall_gpu_h: float = 12.0
    # Worker GPU-hours without a new SU required to escalate near-miss-rich campaigns to deep stall.
    rescue_deep_stall_gpu_h: float = 12.0
    # Detect abundant qualified designs with little structural novelty. Productive
    # duplication still yields new SUs; near-miss enrichment concerns failed qualification.
    strict_duplicate_min_strict_total: int = 40
    strict_duplicate_min_su_total: int = 2
    strict_duplicate_min_strict_per_su: float = 8.0
    strict_duplicate_max_total_su_per_gpu_h: float = 0.30
    strict_duplicate_max_recent_su_delta: int = 1
    # Exact route/config duplicate-pressure evidence. These numeric cutoffs are
    # NOT launch bans and are never meant to kill a route by themselves: the
    # route-status logic combines them with recent new-SU decay, low total
    # SU/GPU-h, or no pending score-conversion evidence. A cheap duplicate-heavy
    # route can keep "promote" only when it is still buying new official SU.
    route_duplicate_min_strict_count: int = 8
    route_duplicate_min_strict_per_su: float = 8.0
    route_duplicate_min_duplicate_fraction: float = 0.80
    route_diversify_min_strict_per_su: float = 4.0
    route_diversify_min_duplicate_fraction: float = 0.55
    route_promote_max_strict_per_su_without_recent_su: float = 8.0
    route_promote_max_duplicate_fraction_without_recent_su: float = 0.70
    route_zero_su_defer_gpu_h: float = 3.0
    # Cheap direct-scored routes can generate many fully scored samples before
    # accumulating much worker GPU-h. Do not leave an exact route/config marked
    # "under_tested" forever just because it is cheap: two Complexa batches with
    # no official SU and no trusted near-miss is enough to cool down that exact
    # config. This applies to exact route rows only; family rollups stay alive so
    # a bad reward-weight retry does not become "complexa_beam is bad".
    route_zero_su_defer_completions: int = 32
    # A lifetime-success route that is dry in the recent window should not stay
    # healthy/promoted forever. This is a soft label demotion only; the LLM can
    # still propose the route manually when other evidence supports it.
    route_stale_recent_gpu_h: float = 1.0
    # Cost-normalized recent route window, separate from the last-N-record view.
    # This window is the suffix of the archive spanning roughly
    # this many worker GPU-hours, so high-throughput cheap routes and slower
    # diagnostic routes are compared on a common budget scale.
    route_gpu_recent_window_h: float = 3.0
    # Secondary delayed-feedback window. It protects slow routes from premature
    # cooldown when the short window is empty, but it must not replace the short
    # gpu_recent signal as the primary exploit-rank score.
    route_gpu_medium_window_h: float = 6.0
    # If a duplicate-heavy route GPU-window marginal rate falls below this
    # fraction of its lifetime rate, mark it as dry_duplicate. Duplicate metrics
    # alone never trigger action changes.
    route_marginal_decay_fraction: float = 0.35


@dataclass(frozen=True)
class ReducerConfig:
    """All threshold + margin fields default to `success_criteria` constants.
    Override only at run-config level for ablations; do not change inline.
    """
    state: StateClassifierConfig = StateClassifierConfig()
    # near-pass margins (one source: success_criteria.NEAR_PASS_MARGINS)
    near_pass_margin_pLDDT: float = NEAR_PASS_MARGINS["pLDDT"]
    near_pass_margin_iPAE: float = NEAR_PASS_MARGINS["iPAE"]
    near_pass_margin_binder_scRMSD: float = NEAR_PASS_MARGINS["binder_scRMSD"]
    # strict_success thresholds (one source: success_criteria.STRICT_SUCCESS)
    pLDDT_threshold: float = STRICT_SUCCESS["pLDDT"][0]            # 90.0
    iPAE_threshold: float = STRICT_SUCCESS["iPAE"][0]              # 7/31 = 0.2258..
    binder_scRMSD_threshold: float = STRICT_SUCCESS["binder_scRMSD"][0]  # 1.5
    max_examples: int = 6
    max_exemplars_best: int = 5      # best-K proven binders (full setup + metrics)
    max_exemplars_near: int = 5  # Balance diagnostics across each active family recent records so a dominant family
    # does not erase other evidence.
    diagnostic_window_per_family: int = 40


# ---------------------------------------------------------------------------
# Per-axis labeling
# ---------------------------------------------------------------------------


def label_axis(
    value: float | None,
    threshold: float,
    direction: str,
    near_pass_margin: float,
    *,
    exclusive: bool | None = None,
) -> tuple[str, float]:
    """Return (label, deficit). label ∈ {"pass","near_pass","fail","missing"}.

    deficit is signed-positive: 0 if pass, otherwise distance from threshold.
    With ``exclusive`` (scRMSD < 1.5), a value exactly at the threshold is not a
    pass: numeric deficit 0, labelled near_pass. When omitted, only
    the strict scRMSD boundary (lower-is-better at the SSOT threshold) is
    exclusive.
    """
    if exclusive is None:
        exclusive = (threshold == STRICT_SUCCESS["binder_scRMSD"][0] and direction == "decrease")
        if exclusive:
            from .campaign_profiles import goal_profile
            goal_profile()  # profile validation: raises on an unsupported value
    # Treat None AND non-finite (NaN/±inf) as missing. Without the finite guard
    # a NaN metric slips through `max(0.0, thr - nan) -> 0.0 -> "pass"` and is
    # silently counted as a PASS, inflating pass_count. Production parsers
    # (complexa _safe_float) reject NaN, so this guards against any
    # parser that does not sanitize.
    if value is None or not math.isfinite(value):
        return "missing", 0.0
    if direction == "increase":  # higher-is-better (pLDDT)
        d = max(0.0, threshold - value)
        if d <= 0:
            return "pass", 0.0
        if d <= near_pass_margin:
            return "near_pass", d
        return "fail", d
    # direction == "decrease" → lower-is-better (iPAE, scRMSD)
    d = max(0.0, value - threshold)
    if exclusive and value == threshold:
        return "near_pass", 0.0
    if d <= 0:
        return "pass", 0.0
    if d <= near_pass_margin:
        return "near_pass", d
    return "fail", d


def _axis_metric_for(result: ResultRecord, axis: str) -> float | None:
    return result.metrics.get(axis)


def _axis_exclusive(axis: str) -> bool:
    """Strict scRMSD is exclusive (< 1.5), matching success_criteria."""
    if axis != "binder_scRMSD":
        return False
    from .campaign_profiles import goal_profile
    goal_profile()  # profile validation: raises on an unsupported value
    return True


def near_miss_pool_key(r: ResultRecord, clusters: dict[str, str] | None = None) -> str:
    """Single-threshold-profile near-miss dedup key from the near-miss pool only.

    All-scored, strict-SU and lineage bins are other pools and are never joined.
    An unclustered near miss stays its own namespaced key, never another pool's ID.
    """
    bins = r.bins or {}
    return ((clusters or {}).get(r.result_id) or bins.get("foldseek_near_miss")
            or f"near_miss_unclustered:{r.result_id}")


def _axis_threshold(cfg: ReducerConfig, axis: str) -> tuple[float, str, float]:
    """Return (threshold, direction, near_pass_margin) for axis."""
    if axis == "pLDDT":
        return cfg.pLDDT_threshold, "increase", cfg.near_pass_margin_pLDDT
    if axis == "iPAE":
        return cfg.iPAE_threshold, "decrease", cfg.near_pass_margin_iPAE
    if axis == "binder_scRMSD":
        return (
            cfg.binder_scRMSD_threshold,
            "decrease",
            cfg.near_pass_margin_binder_scRMSD,
        )
    raise ValueError(f"unknown axis: {axis}")


def build_axis_stat(results: Iterable[ResultRecord], axis: str, cfg: ReducerConfig) -> AxisStat:
    thr, direction, margin = _axis_threshold(cfg, axis)
    p = nf = f = 0
    raws: list[float] = []
    deficits: list[float] = []
    for r in results:
        v = _axis_metric_for(r, axis)
        lbl, d = label_axis(v, thr, direction, margin, exclusive=_axis_exclusive(axis))
        if lbl == "missing":
            continue
        raws.append(v)  # type: ignore[arg-type]
        deficits.append(d)
        if lbl == "pass":
            p += 1
        elif lbl == "near_pass":
            nf += 1
        else:
            f += 1
    n = p + nf + f
    return AxisStat(
        pass_count=p,
        near_pass_count=nf,
        fail_count=f,
        median_raw=statistics.median(raws) if raws else None,
        median_deficit=statistics.median(deficits) if deficits else None,
        calibration_status="provisional" if n > 0 else "uncalibrated",
        n=n,
    )


# Each diagnostic threshold specifies tool acceptance, quality, direction, and near-pass
# margin. A missing acceptance threshold denotes a quality-only measurement. These
# advisory thresholds never determine qualification or SU credit.
DIAGNOSTIC_AXIS_THRESHOLDS: dict[str, tuple[float | None, float, str, float]] = {
    # ---- BindCraft-native (8); src: subgit/BindCraft/settings_filters/
    #      default_filters.json (pass) + 893-design pool p25 (quality) ----
    # interface_dG — Rosetta interface energy (REU), lower better.
    "interface_dG":            (0.0,   -56.0,  "decrease", 9.0),
    # shape_complementarity — Lawrence-Colman SC (0-1), higher better.
    # quality 0.65 = Lawrence & Colman 1993 well-packed band (≈ pool median).
    "shape_complementarity":   (0.60,   0.65,  "increase", 0.04),
    # interface_hbonds — count, higher better.
    "interface_hbonds":        (3.0,    5.0,   "increase", 2.0),
    # interface_unsat_hbonds — buried unsatisfied count, lower better.
    "interface_unsat_hbonds":  (4.0,    2.0,   "decrease", 1.0),
    # Interface dSASA in square angstroms; higher is better. This diagnostic uses a
    # quality threshold without a separate acceptance gate.
    "buried_sasa":             (None,   1650.0,"increase", 330.0),
    # binder_pLDDT_avg — BindCraft Average_Binder_pLDDT on a 0-1 scale (its own
    # key; NOT the 0-100 strict pLDDT). pass 0.80 = default_filters floor.
    "binder_pLDDT_avg":        (0.80,   0.90,  "increase", 0.03),
    # hotspot_rmsd — Å, lower better; coverage-gated to hotspot targets.
    "hotspot_rmsd":            (6.0,    2.0,   "decrease", 0.6),
    # Mean binder pTM; a quality-only diagnostic on a zero-to-one scale.
    "binder_pTM_avg":          (None,   0.79,  "increase", 0.05),

    # Complexa interface-confidence diagnostics use their own measurement
    # thresholds.
    "ipTM":                    (0.50,   0.75,  "increase", 0.27),
    # avg_ipsae / max_ipsae — Dunbrack ipSAE (0-1, distinct from ipTM), higher
    # better. Not in the strict gate → pass=None; quality = strict p25.
    "avg_ipsae":               (None,   0.55,  "increase", 0.25),
    "max_ipsae":               (None,   0.60,  "increase", 0.26),
    # Minimum normalized interface PAE uses the qualification scale and a
    # diagnostic-pool margin.
    "min_ipae":                (STRICT_SUCCESS["iPAE"][0], 0.07, "decrease", 0.21),

}

# MARGIN_POLICY: near_pass_margin = ~1 std-dev of the metric across the
# DIAGNOSTIC POOL (all records carrying the axis), rounded to a metric-friendly
# value. The strict-success subset std collapses (e.g. min_ipae strict 0.011 vs
# pool 0.21) and would make near-miss never fire, so the pool std is the
# meaningful spread the LLM sees. Two bounded exceptions where the raw pool std
# is pathological: the fape fail tail uses a robust within-good-designs std.


# Map diagnostic axes to available remediation settings, or None for corroborating
# evidence. Shared by prompt guidance and actionable-axis selection.
DIAGNOSTIC_AXIS_REMEDIATION: dict[str, str | None] = {
    # List only settings supported by both the registry and executor. Canonical score
    # conversion is automatic; parent_model_refold is an optional proposed action.
    "ipTM":                     "complexa_beam.sc_scale_noise↑ OR complexa_beam.reward_i_ptm_weight↑ OR complexa_best_of_n.sc_scale_noise↑ OR complexa_best_of_n.reward_i_ptm_weight↑ OR complexa_fk_steering.sc_scale_noise↑ OR complexa_fk_steering.reward_i_ptm_weight↑ OR complexa_fk_steering.temperature↓ OR complexa_mcts.sc_scale_noise↑ OR complexa_mcts.reward_i_ptm_weight↑",
    "min_ipae":                 "complexa_beam.sc_scale_noise↑ OR complexa_beam.refinement_algorithm=sequence_hallucination OR complexa_beam.reward_i_pae_weight↓ OR complexa_beam.reward_min_ipae_weight↓ OR complexa_best_of_n.sc_scale_noise↑ OR complexa_best_of_n.reward_i_pae_weight↓ OR complexa_best_of_n.reward_min_ipae_weight↓ OR complexa_fk_steering.sc_scale_noise↑ OR complexa_fk_steering.reward_i_pae_weight↓ OR complexa_fk_steering.reward_min_ipae_weight↓ OR complexa_mcts.sc_scale_noise↑ OR complexa_mcts.reward_i_pae_weight↓ OR complexa_mcts.reward_min_ipae_weight↓",
    "binder_pLDDT_avg":         "complexa_beam.reward_plddt_weight↑ OR complexa_best_of_n.reward_plddt_weight↑ OR complexa_fk_steering.reward_plddt_weight↑ OR complexa_mcts.reward_plddt_weight↑",
    "avg_ipsae":                "complexa_beam.reward_avg_ipsae_weight↑ OR complexa_best_of_n.reward_avg_ipsae_weight↑ OR complexa_fk_steering.reward_avg_ipsae_weight↑ OR complexa_mcts.reward_avg_ipsae_weight↑",
    "max_ipsae":                "complexa_beam.reward_max_ipsae_weight↑ OR complexa_best_of_n.reward_max_ipsae_weight↑ OR complexa_fk_steering.reward_max_ipsae_weight↑ OR complexa_mcts.reward_max_ipsae_weight↑",
    # corroboration-only: no direct config_delta lever any executor reads. Cite to
    # explain the failure mode, then act through a related real lever above. These
    # are NEVER surfaced as a per-design blocker (worst_actionable_diagnostic_axis
    # skips None-lever axes), so the LLM is never routed to a lever it cannot pull.
    "interface_dG":             None,  # Rosetta energy
    "shape_complementarity":    None,
    "buried_sasa":              None,
    "interface_hbonds":         None,
    "interface_unsat_hbonds":   None,
    "hotspot_rmsd":             None,
    "binder_pTM_avg":           None,
}


#: Native score prefix of sequence-redesign (ProteinMPNN parser) rows.
REDESIGN_ADVISORY_SCORE_PREFIX = "mpnn_"

ADVISORY_SCORE_DIRECTIONS: dict[str, str] = {
    "aggregate_score": "increase",
    "confidence_score": "increase",
    "ptm": "increase",
    "iptm": "increase",
    "complex_plddt": "increase",
    "complex_iplddt": "increase",
    "design_iptm": "increase",
    "seq_recovery": "increase",
    "native_pLDDT": "increase",
    "rank_iptm": "increase",
    "complex_pde": "decrease",
    "complex_ipde": "decrease",
    "native_iPAE": "decrease",
    "native_binder_RMSD": "decrease",
    "global_score": "decrease",
    "final_rank": "decrease",
    "secondary_rank": "decrease",
    "max_rank": "decrease",
}

ADVISORY_SCORE_INVERT_SCALES: dict[str, float] = {
    # Generator pDE/ipDE are PAE-like unbounded docking-error quantities. Preserve
    # raw values, but also expose an advisory 0-1 "quality-like" transform so
    # the LLM does not compare raw Å-scale errors directly against ipTM-style
    # confidence scores. This does NOT feed strict_success or SU.
    "complex_pde": 5.0,
    "complex_ipde": 5.0,
}


def _advisory_score_direction(score_key: str) -> str:
    direct = ADVISORY_SCORE_DIRECTIONS.get(score_key)
    if direct:
        return direct
    k = score_key.lower()
    if any(tok in k for tok in ("pde", "pae", "pdae", "rmsd", "clash", "unsat", "loss")):
        return "decrease"
    return "increase"


def _advisory_quality_like(score_key: str, raw_value: float) -> float | None:
    scale = ADVISORY_SCORE_INVERT_SCALES.get(score_key)
    if scale is None or scale <= 0:
        return None
    return 1.0 / (1.0 + max(0.0, float(raw_value)) / scale)


def _record_advisory_scores(r: ResultRecord) -> dict[str, float]:
    from .backend_extensions import is_design_redesign
    prefix = REDESIGN_ADVISORY_SCORE_PREFIX if is_design_redesign(r.method_family) else None
    sources = (r.bins or {},)
    allowed_scores = {}
    if prefix is None:
        from .backend_extensions import get_backend_adapter
        adapter = get_backend_adapter(r.method_family)
        if adapter is None:
            return {}
        prefix = getattr(adapter, "advisory_score_prefix", "") or f"{r.method_family}_native_"
        sources = (r.metrics or {}, r.bins or {})
        allowed_scores = adapter.advisory_score_directions
    out: dict[str, float] = {}
    for source in sources:
        for k, v in source.items():
            if not k.startswith(prefix) or (allowed_scores and k[len(prefix):] not in allowed_scores):
                continue
            try:
                value = float(v)
                if math.isfinite(value):
                    out[k[len(prefix):]] = value
            except (TypeError, ValueError):
                continue
    return out


def _summarize_advisory_scores(
    score_values: dict[str, list[float]],
    min_n: int = 1,
    family: str = "",
) -> dict[str, dict[str, Any]]:
    # Require the configured minimum count for advisory summaries; route feedback can
    # retain individual observations.
    out: dict[str, dict[str, Any]] = {}
    from .backend_extensions import get_backend_adapter
    adapter = get_backend_adapter(family) if family else None
    directions = adapter.advisory_score_directions if adapter else {}
    for key, vals in sorted(score_values.items()):
        if len(vals) < max(1, min_n):
            continue
        out[key] = {
            "median": float(statistics.median(vals)),
            "min": float(min(vals)),
            "max": float(max(vals)),
            "count": float(len(vals)),
            "direction": directions.get(key, _advisory_score_direction(key)),
        }
        q_vals = [
            q for q in (_advisory_quality_like(key, v) for v in vals)
            if q is not None
        ]
        if q_vals:
            scale = ADVISORY_SCORE_INVERT_SCALES[key]
            out[key].update({
                "quality_like_median": float(statistics.median(q_vals)),
                "quality_like_transform": f"1/(1+raw/{scale:g})",
                "quality_like_note": "advisory_only_not_success_score",
            })
    return out


def _diagnostic_axis_value(r: ResultRecord, axis: str) -> float | None:
    """Read an axis from its recorded native diagnostic carrier."""
    from .output_parsers.native_metrics import native_diagnostic_value
    return native_diagnostic_value(r, axis)


def balanced_diagnostic_window(
    all_results: list[ResultRecord],
    recent: list[ResultRecord],
    k_per_family: int,
) -> list[ResultRecord]:
    """Records to aggregate DIAGNOSTICS over: each family's last `k_per_family`
    records UNION the recent state window.

    The flat last-N-records window makes a family's diagnostics VANISH whenever it
    is absent from the recent window (e.g. the controller specialized to another
    family for a few ticks, or one cheap family floods the window). This keeps
    every ACTIVE family's interface read present and recency-aware (last-K per
    family), well-balanced between past and recent, and bounded at
    ~n_families * k_per_family + |recent|. Order: per-family-recent first, then any
    remaining recent-window records, so de-dup is stable.
    """
    by_family: dict[str, list[ResultRecord]] = {}
    for r in all_results:
        by_family.setdefault(r.method_family, []).append(r)
    seen: set[str] = set()
    out: list[ResultRecord] = []
    for rs in by_family.values():
        for r in rs[-max(1, k_per_family):]:
            if r.result_id not in seen:
                seen.add(r.result_id)
                out.append(r)
    for r in recent:
        if r.result_id not in seen:
            seen.add(r.result_id)
            out.append(r)
    return out


def worst_actionable_diagnostic_axis(r: ResultRecord) -> str | None:
    """The worst ACTIONABLE (levered) diagnostic axis for a record, vs its quality
    band, margin-normalized — or None if all levered diagnostics pass.

    Corroboration-only axes (DIAGNOSTIC_AXIS_REMEDIATION[axis] is None) are never
    returned, so a per-design exemplar's diagnostic blocker is always something the
    planner can actually remediate via the lever map. This is the diagnostic
    analogue of dominant_deficit_axis (which is strict-only), letting the LLM tie
    'this near-miss is blocked by ipTM=0.65' to a specific design + its lever.
    """
    worst_axis: str | None = None
    worst_norm = 0.0
    for axis, lever in DIAGNOSTIC_AXIS_REMEDIATION.items():
        if lever is None:
            continue
        v = _diagnostic_axis_value(r, axis)
        if v is None:
            continue
        _pass_thr, quality_thr, direction, margin = DIAGNOSTIC_AXIS_THRESHOLDS[axis]
        _lbl, d = label_axis(v, quality_thr, direction, margin)
        if d <= 0:  # passes its quality band → not a blocker
            continue
        norm = d / (margin or 1.0)
        if norm > worst_norm:
            worst_norm = norm
            worst_axis = axis
    return worst_axis


def _route_diagnostic_improvement(
    records: list[ResultRecord],
    recent_ids: set[str],
) -> tuple[float, list[str], int]:
    """Normalized auxiliary diagnostic progress for one route.

    This is evidence only. It cannot mint SU and it must not outrank route
    new-SU/GPU-h. It exists to prevent a no-SU route with clearly improving or
    near-pass scientific diagnostics from being misclassified as low-quality dry
    before canonical score conversion or a longer probe has had a chance to pay.
    """
    import os
    if os.environ.get("TREX_DIAGNOSTIC_CREDIT", "legacy") == "bounded_progress_v1":
        from .diagnostic_progress import progress_summary, as_legacy_signal
        return as_legacy_signal(progress_summary(
            records, recent_ids, DIAGNOSTIC_AXIS_THRESHOLDS, _diagnostic_axis_value))
    if not records or not recent_ids:
        return 0.0, [], 0
    axis_rows: list[tuple[float, int, str, str]] = []
    total_recent_obs = 0
    for axis, (_pass_thr, quality_thr, direction, margin) in DIAGNOSTIC_AXIS_THRESHOLDS.items():
        recent: list[tuple[float, str]] = []
        prior: list[tuple[float, str]] = []
        for r in records:
            v = _diagnostic_axis_value(r, axis)
            if v is None or not math.isfinite(v):
                continue
            lbl, deficit = label_axis(v, quality_thr, direction, margin)
            if lbl == "missing":
                continue
            norm_deficit = max(0.0, float(deficit) / max(float(margin or 1.0), 1e-9))
            item = (norm_deficit, lbl)
            if r.result_id in recent_ids:
                recent.append(item)
            else:
                prior.append(item)
        if not recent:
            continue
        # A single noisy advisory metric should not rescue an otherwise dry route
        # unless it actually hits the quality band. Under-tested routes are already
        # protected by marginal_status, so this guard is for mature dry routes.
        pass_n = sum(1 for _d, lbl in recent if lbl == "pass")
        near_n = sum(1 for _d, lbl in recent if lbl == "near_pass")
        if len(recent) < 2 and pass_n == 0:
            continue
        total_recent_obs += len(recent)
        quality_support = (pass_n + 0.5 * near_n) / max(1, len(recent))
        trend_support = 0.0
        if prior:
            prior_med = statistics.median(d for d, _lbl in prior)
            recent_med = statistics.median(d for d, _lbl in recent)
            trend_support = max(0.0, (prior_med - recent_med) / max(1.0, prior_med))
        score = max(float(quality_support), float(trend_support))
        if score <= 0.0:
            continue
        lever = DIAGNOSTIC_AXIS_REMEDIATION.get(axis)
        levered = lever is not None
        # Corroboration-only axes are useful scientific context, but weaker as an
        # automatic launch guard because no executor has a direct knob for them.
        weighted = min(1.0, score * (1.0 if levered else 0.6))
        label = (
            f"{axis}:{'levered' if levered else 'corroboration'}:"
            f"score={weighted:.2f}:quality={quality_support:.2f}:"
            f"trend={trend_support:.2f}:n={len(recent)}"
        )
        axis_rows.append((weighted, 1 if levered else 0, axis, label))
    if not axis_rows:
        return 0.0, [], total_recent_obs
    axis_rows.sort(key=lambda x: (-x[0], -x[1], x[2]))
    top = axis_rows[:3]
    # Use the strongest axis as the route-level support score. Averaging can hide
    # a single actionable bottleneck, while max keeps the threshold interpretable.
    return round(float(top[0][0]), 3), [row[3] for row in top], total_recent_obs


# These names describe execution/config metadata, not scientific measurements.
_DIAGNOSTIC_METADATA_KEYS = frozenset({
    "seed", "sample", "sample_id", "sample_index", "step", "steps", "nsteps",
    "num_samples", "sample_count", "return_topk", "rank", "elapsed_seconds",
    "solver_seed", "lambda", "combined_lambda",
    "runtime_seconds", "gpu_h",
    "upstream_ranked_count", "upstream_pass_count", "upstream_pass_count_beyond_topk",
})


def _diagnostic_metric_prefix(family: str) -> str:
    """Existing measurement namespaces; Proton uses its native short prefix."""
    from .output_parsers.native_metrics import native_prefix
    return "proton_" if family == "proton_pottsmpnn_redesign" else native_prefix(family) or family + "_"


def _record_diagnostic_metrics(record: ResultRecord) -> dict[str, float]:
    """Read measured metrics once, preserving native names and declared bin carriers.

    ResultRecord.metrics is the measurement carrier. Arbitrary numeric bin metadata
    is not a diagnostic: only native-prefixed fields and established score carriers
    are read there. Metrics owns a repeated key; bins supplies only absent values.
    """
    from .output_parsers.native_metrics import native_prefix
    family = str(record.method_family or "unknown")
    prefix = _diagnostic_metric_prefix(family)
    bin_prefix = native_prefix(family) or family + "_"
    from .backend_extensions import is_design_redesign
    redesign = is_design_redesign(family)
    main_axes = {"pLDDT", "iPAE", "binder_scRMSD"}
    out: dict[str, float] = {}

    def add(key, value):
        if not isinstance(key, str) or key in main_axes or isinstance(value, bool):
            return
        suffix = key[len(prefix):] if key.startswith(prefix) else key.removeprefix(family + "_")
        if suffix in _DIAGNOSTIC_METADATA_KEYS:
            return
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return
        if not math.isfinite(number):
            return
        name = key if (key.startswith(prefix) or key.startswith(family + "_")
                       or redesign and key.startswith(REDESIGN_ADVISORY_SCORE_PREFIX)) else family + "_" + key
        out.setdefault(name, number)

    for key, value in (record.metrics or {}).items():
        add(key, value)
    for key, value in (record.bins or {}).items():
        if not isinstance(key, str):
            continue
        if key.startswith(bin_prefix):
            add(key, value)
        elif redesign and key in {"mpnn_score", "mpnn_global_score", "mpnn_seq_recovery"}:
            add(key, value)
    return out


def build_diagnostic_metric_stats(results: list[ResultRecord]) -> dict[str, DiagnosticMetricStat]:
    """Describe all finite emitted diagnostics in the existing balanced window.

    One result/metric observation is counted once. Native metrics are never merged
    into the three canonical success axes, graded, or used as SU credit. A singleton
    has a median but no observed inter-sample distribution, so quartiles stay null.
    """
    values: dict[str, list[float]] = {}
    sources: dict[str, dict[str, int]] = {}
    seen = set()
    for record in results:
        family = str(record.method_family or "unknown")
        for key, value in _record_diagnostic_metrics(record).items():
            identity = (record.target_id, record.result_id, key)
            if identity in seen:
                continue
            seen.add(identity)
            values.setdefault(key, []).append(value)
            counts = sources.setdefault(key, {})
            counts[family] = counts.get(family, 0) + 1
    out = {}
    for key, raw in sorted(values.items()):
        p25 = p75 = None
        if len(raw) > 1:
            p25, _, p75 = statistics.quantiles(raw, n=4, method="inclusive")
        out[key] = DiagnosticMetricStat(
            median_raw=statistics.median(raw), p25_raw=p25, p75_raw=p75,
            source_families=sources[key],
        )
    return out


def joint_patterns(
    results: Iterable[ResultRecord], cfg: ReducerConfig
) -> list[JointPatternCount]:
    """Currently only computes (pLDDT, iPAE) pair."""
    counts = {
        "both_pass": 0,
        "both_fail": 0,
        "A_pass_B_fail": 0,
        "A_fail_B_pass": 0,
        "both_near_pass": 0,
    }
    thr_a, dir_a, mar_a = _axis_threshold(cfg, "pLDDT")
    thr_b, dir_b, mar_b = _axis_threshold(cfg, "iPAE")
    for r in results:
        a = _axis_metric_for(r, "pLDDT")
        b = _axis_metric_for(r, "iPAE")
        la, _ = label_axis(a, thr_a, dir_a, mar_a)
        lb, _ = label_axis(b, thr_b, dir_b, mar_b)
        if la == "missing" or lb == "missing":
            continue
        if la == "pass" and lb == "pass":
            counts["both_pass"] += 1
        elif la == "fail" and lb == "fail":
            counts["both_fail"] += 1
        elif la == "pass" and lb == "fail":
            counts["A_pass_B_fail"] += 1
        elif la == "fail" and lb == "pass":
            counts["A_fail_B_pass"] += 1
        elif la == "near_pass" and lb == "near_pass":
            counts["both_near_pass"] += 1
    return [
        JointPatternCount(axes=("pLDDT", "iPAE"), pattern=p, count=c)  # type: ignore[arg-type]
        for p, c in counts.items()
    ]


# ---------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------


def _has_usable_parent_artifact(r: ResultRecord) -> bool:
    return structure_file(r.artifacts or {}) is not None


def dominant_deficit_axis(axis_deficits: dict[str, float]) -> str | None:
    """Return the failing qualification axis with the largest normalized deficit.

    Normalize by the near-pass margins so measurement units do not determine the
    ranking. Return None when no positive deficit is found.
    """
    norm = {
        ax: d / (NEAR_PASS_MARGINS.get(ax, 1.0) or 1.0)
        for ax, d in axis_deficits.items()
        if d and d > 0
    }
    if not norm:
        return None
    return max(norm, key=norm.get)


def _select_recent_designs(
    results: list[ResultRecord], cfg: ReducerConfig,
    *,
    by_result_id: dict[str, ResultRecord] | None = None,
    spawning_actions: dict[str, ActionCandidate] | None = None,
) -> list[ResultRecord]:
    """Select examples of distinct outcome patterns with recency tiebreaks. Resolve
    evaluated results to their generating families when lineage is available.
    """
    buckets: dict[str, list[ResultRecord]] = {}
    thr_a, dir_a, mar_a = _axis_threshold(cfg, "pLDDT")
    thr_b, dir_b, mar_b = _axis_threshold(cfg, "iPAE")
    for r in results:
        a = _axis_metric_for(r, "pLDDT")
        b = _axis_metric_for(r, "iPAE")
        la, _ = label_axis(a, thr_a, dir_a, mar_a)
        lb, _ = label_axis(b, thr_b, dir_b, mar_b)
        key = f"{la}/{lb}"
        buckets.setdefault(key, []).append(r)

    chosen: list[ResultRecord] = []
    for key in sorted(buckets.keys()):
        bucket = buckets[key]
        # most recent by tick_id (or result_id lex order as proxy)
        bucket.sort(key=lambda r: (r.tick_id or "", r.result_id), reverse=True)
        chosen.append(bucket[0])
        if len(chosen) >= cfg.max_examples:
            break

    return chosen


# ---------------------------------------------------------------------------
# Health summaries
# ---------------------------------------------------------------------------


def refilter_role_health(
    results: Iterable[ResultRecord],
    spawning_actions: dict[str, ActionCandidate] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compact role-level accounting for refilter-like work.

    This is advisory evidence for the LLM/audit trail. It does not change the
    primary SU attribution ledger; canonical score-conversion SU continues to be
    credited to the upstream generating family through resolve_generating_family.
    """
    rs = list(results)
    sp = spawning_actions or {}
    by_id = {r.result_id: r for r in rs}
    out: dict[str, dict[str, Any]] = {}
    su_sets: dict[str, set[str]] = {}
    for r in rs:
        role = _refilter_role_for_record(r, spawning_actions=sp)
        if role is None:
            continue
        row = out.setdefault(role, {
            "attempts": 0,
            "ok": 0,
            "strict_yield": 0,
            "strict_yield_su": 0,
            "gpu_h": 0.0,
            "method_families": {},
            "source_families": {},
            "credit_policy": (
                "strict_su_credited_to_upstream_generator"
                if role == CANONICAL_SCORE_CONVERSION else
                "intentional_refold_action_advisory_role_credit"
            ),
        })
        row["attempts"] += 1
        row["gpu_h"] = round(float(row["gpu_h"]) + float(r.gpu_h or 0.0), 6)
        row["method_families"][r.method_family] = row["method_families"].get(r.method_family, 0) + 1
        source_family = (r.bins or {}).get("refilter_source_family")
        if not source_family:
            source_id = ((r.bins or {}).get("refilter_source")
                         or (r.parent_ids[1] if len(r.parent_ids or []) >= 2 else None))
            if source_id and source_id in by_id:
                source_family = by_id[source_id].method_family
        if source_family:
            row["source_families"][source_family] = row["source_families"].get(source_family, 0) + 1
        if r.exit_status == "ok":
            row["ok"] += 1
        if r.exit_status == "ok" and is_strict_success(r.metrics, policy=record_policy(r)):
            row["strict_yield"] += 1
            if _is_canonical_su_record(r, sp):
                key = _su_key(r)
                if key is not None:
                    su_sets.setdefault(role, set()).add(key)
    for role, keys in su_sets.items():
        out[role]["strict_yield_su"] = len(keys)
    return out


def _diagnostic_parent_family(
    r: ResultRecord,
    *,
    by_result_id: dict[str, ResultRecord],
    spawning_actions: dict[str, ActionCandidate],
) -> str | None:
    """Return upstream diagnostic generator family for canonical AF2 refilter.

    Non-canonical refilter records are advisory second opinions. They must
    remain their own strategy rows and must not charge canonical chained
    SU/GPU-h. Only structure_refilter is the AF2-calibrated path that can convert a
    diagnostic-only generator output into strict/SU evidence.
    """
    if r.method_family != "structure_refilter":
        return None
    if _refilter_role_for_record(r, spawning_actions=spawning_actions) != CANONICAL_SCORE_CONVERSION:
        return None
    parent = _score_conversion_parent_record(
        r, by_result_id=by_result_id, spawning_actions=spawning_actions,
    )
    if parent is None:
        return None
    from .capability_registry import default_registry as _dr_chain
    cap = _dr_chain().get(parent.method_family)
    if cap is None:
        return None
    # Include sequence redesign as well as generation when attributing evaluated
    # descendants.
    if getattr(cap, "outputs_diagnostic_only", False) and getattr(
        cap, "role", ""
    ) in ("generator", "seq_redesign"):
        return parent.method_family
    return None


def strict_su_clusters(
    results: Iterable[ResultRecord],
    spawning_actions: dict[str, ActionCandidate] | None = None,
) -> dict[str, dict[str, Any]]:
    """``{su_key: {"owner": family, "members": [ResultRecord, ...]}}`` -- the SU attribution.

    The same one-owner rule ``_family_signals`` applies to ``strict_yield_su`` (one owner per
    strict SU cluster at the profile's SU TM, so per-family counts sum to the campaign SU). Members are every
    canonical SU record carrying that cluster key, in archive order. A strict record
    without a cluster key earns no SU and is not listed.
    """
    results = list(results)
    spawning_actions = spawning_actions or {}
    by_result_id = {r.result_id: r for r in results}
    out: dict[str, dict[str, Any]] = {}
    for r, owner_fam in _strict_su_owned(results, by_result_id, spawning_actions):
        su_key = _su_key(r)
        if su_key is None:
            continue
        out.setdefault(su_key, {"owner": owner_fam, "members": []})["members"].append(r)
    order = {r.result_id: i for i, r in enumerate(results)}
    for entry in out.values():
        entry["members"].sort(key=lambda r: order[r.result_id])
    return out


def direct_su_rate(family: str, count: int, gpu_h: float) -> float | None:
    """Per-family direct productivity ``count / family GPU-h`` (``FamilySignals.su_per_gpu_h``).

    Unset for unevaluated diagnostic outputs and evaluation-only families: their
    contributions are represented through route-level accounting.
    """
    from .capability_registry import default_registry as _dr_role
    _cap = _dr_role().get(family)
    _exclude_rate = _cap is not None and (
        getattr(_cap, "role", "generator") == "refilter"
        or getattr(_cap, "outputs_diagnostic_only", False)
    )
    return None if _exclude_rate else ((count / gpu_h) if gpu_h > 0 else None)


def _family_signals(
    results: Iterable[ResultRecord],
    spawning_actions: dict[str, ActionCandidate] | None = None,
    near_miss_cluster_by_result_id: dict[str, str] | None = None,
    near_miss_dedup_trusted: bool = True,
) -> dict[str, FamilySignals]:
    results = list(results)
    spawning_actions = spawning_actions or {}
    near_miss_cluster_by_result_id = near_miss_cluster_by_result_id or {}
    by_result_id = {r.result_id: r for r in results}
    by_family: dict[str, list[ResultRecord]] = {}
    for r in results:
        by_family.setdefault(r.method_family, []).append(r)
    # Assign each strict structural cluster one owner so family counts sum to the
    # campaign SU count.
    _cluster_owner: dict[str, str] = {}
    _chain_credit: dict[str, set[str]] = {}
    for r, owner_fam in _strict_su_owned(results, by_result_id, spawning_actions):
        su_key = _su_key(r)
        if su_key is None:
            continue
        _cluster_owner.setdefault(su_key, owner_fam)
        parent_fam = _diagnostic_parent_family(
            r, by_result_id=by_result_id, spawning_actions=spawning_actions,
        )
        if parent_fam is not None:
            _chain_credit.setdefault(parent_fam, set()).add(su_key)
    # Charge downstream evaluation, including failed evaluations, to the originating
    # route. Count each cost once so direct and separately evaluated routes are
    # comparable.
    _chain_downstream_gpu_h: dict[str, float] = {}
    for r in results:
        pf = _diagnostic_parent_family(
            r, by_result_id=by_result_id, spawning_actions=spawning_actions,
        )
        if pf is not None:
            _chain_downstream_gpu_h[pf] = _chain_downstream_gpu_h.get(pf, 0.0) + r.gpu_h
    _chain_upstream_parent_gpu_h: dict[str, float] = {}
    _chain_upstream_parent_ids: dict[str, set[str]] = {}
    from .capability_registry import default_registry as _dr_parent_cost
    _parent_cost_registry = _dr_parent_cost()
    for r in results:
        _cap_parent_cost = _parent_cost_registry.get(r.method_family)
        if _cap_parent_cost is None:
            continue
        if not (
            getattr(_cap_parent_cost, "outputs_diagnostic_only", False)
            and getattr(_cap_parent_cost, "role", "") in ("generator", "seq_redesign")
        ):
            continue
        for parent in _lineage_parent_records(
            r, by_result_id=by_result_id, spawning_actions=spawning_actions,
        ):
            seen = _chain_upstream_parent_ids.setdefault(r.method_family, set())
            if parent.result_id in seen:
                continue
            seen.add(parent.result_id)
            _chain_upstream_parent_gpu_h[r.method_family] = (
                _chain_upstream_parent_gpu_h.get(r.method_family, 0.0)
                + float(parent.gpu_h or 0.0)
            )
    # Under a canonical observation profile the
    # canonical L metrics exist only on the evaluator (structure_refilter) rows, so the
    # per-family outcome counts below (strict_yield, near_miss_yield) are credited to the
    # family that generated the design, through the same lineage the strict-SU owner above
    # and the recent near-miss count (build_evidence_summary) use. Rows outside a canonical
    # scope (archives whose generator rows carry the metrics) keep the row family.
    outcome_rows: dict[str, list[ResultRecord]] = {}
    canonical_nm: list[tuple[ResultRecord, str]] = []
    legacy_nm_bins: dict[str, set[str]] = {}

    def _nm_key(r: ResultRecord) -> str:
        if tm06_only():
            return near_miss_pool_key(r, near_miss_cluster_by_result_id)
        # Near-miss is rescue evidence, not official SU. Include refilter_source only
        # as a coarse same-parent dedup fallback when the near-miss dedup channel
        # itself is trusted.
        _b = r.bins or {}
        return (near_miss_cluster_by_result_id.get(r.result_id) or _b.get("foldseek_near_miss")
                or _b.get("foldseek") or _b.get("refilter_source") or r.result_id)
    for r in results:
        canonical = _canonical_observation_scope(r)
        owner = (resolve_generating_family(r, by_result_id=by_result_id, spawning_actions=spawning_actions)
                 if canonical else r.method_family)
        outcome_rows.setdefault(owner, []).append(r)
        if near_miss_dedup_trusted and _is_near_miss_credit(r):
            if canonical:
                canonical_nm.append((r, owner))
            else:
                legacy_nm_bins.setdefault(owner, set()).add(_nm_key(r))
    # Canonical-scope near-miss clusters are credited once, with the strict-SU one-owner
    # rule above (generating-family owners before any unresolved evaluator row, then
    # archive order) -- the rule the recent count applies over its window -- so the
    # cumulative and recent counts agree. Rows outside a canonical scope keep their
    # per-family bins.
    nm_owner: dict[str, str] = {}
    for r, owner in sorted(canonical_nm, key=lambda ro: ro[1] == "structure_refilter"):
        nm_owner.setdefault(_nm_key(r), owner)
    out: dict[str, FamilySignals] = {}
    from .campaign_profiles import goal_profile
    goal_profile()  # profile validation: raises on an unsupported value
    for fam, rs in by_family.items():
        owned = outcome_rows.get(fam, [])
        # Accounting-only rows are excluded from the attempt count.
        observed_results = [r for r in rs if (r.bins or {}).get("accounting_only") != "1"]
        timeouts = sum(1 for r in observed_results if r.exit_status == "timeout")
        # Use the same successful-exit eligibility for strict and structure-unique
        # counts.
        strict = sum(
            1 for r in owned if _is_canonical_su_record(r, spawning_actions)
        )
        # Count strict-only clusters owned by this family.
        su_keys = {k for k, owner in _cluster_owner.items() if owner == fam}
        # Use the shared near-miss predicate and structural deduplication.
        _nm_bins = set(legacy_nm_bins.get(fam, ())) | {k for k, owner in nm_owner.items() if owner == fam}
        near_miss = len(_nm_bins)
        gpu_h = float(sum(r.gpu_h for r in rs))
        su_per_gpu_h = direct_su_rate(fam, len(su_keys), gpu_h)
        chained_su = len(_chain_credit.get(fam, set()))
        # Route cost includes generation and the downstream evaluation it requires.
        chained_route_gpu_h = (
            gpu_h
            + _chain_downstream_gpu_h.get(fam, 0.0)
            + _chain_upstream_parent_gpu_h.get(fam, 0.0)
        )
        chained_su_per_gpu_h = (
            (chained_su / chained_route_gpu_h)
            if chained_su and chained_route_gpu_h > 0 else None
        )
        out[fam] = FamilySignals(
            timeouts=timeouts,
            strict_yield=strict,
            near_miss_yield=near_miss,
            cumulative_gpu_h=gpu_h,
            strict_yield_su=len(su_keys),
            su_per_gpu_h=su_per_gpu_h,
            chained_strict_yield_su=chained_su,
            chained_su_per_gpu_h=chained_su_per_gpu_h,
        )
    return out


def _recipe_signature(config_delta: dict[str, Any], *, family: str | None = None,
                      source_recorded: bool = True, refilter_role: str | None = None) -> str:
    identity = {"schema": "method_recipe_v2" if source_recorded else "unrecorded_recipe_v1",
                "family": family, "cfg": config_delta, "refilter_role": refilter_role}
    payload = json.dumps(identity, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _recipe_identity_context(r, *, by_result_id, spawning_actions, sources=None):
    """Use the actual design action; canonical evaluation is not another recipe."""
    gen = (sources.generating(r) if sources is not None else
           resolve_generating_record(r, by_result_id=by_result_id, spawning_actions=spawning_actions))
    candidate = spawning_actions.get(gen.result_id)
    return {'family': gen.method_family, 'source_recorded': candidate is not None, 'refilter_role': infer_refilter_role(candidate)}


def _effective_provenance(r: ResultRecord, *, by_result_id: dict[str, ResultRecord], spawning_actions: dict[str, ActionCandidate], sources: RouteSources | None = None) -> tuple[str, str | None, dict[str, Any], str | None]:
    """Resolve generating family, operator, and configuration through evaluation lineage.
    Evaluation settings must not replace the design settings in route evidence.
    """
    gen = (sources.generating(r) if sources is not None else
           resolve_generating_record(r, by_result_id=by_result_id, spawning_actions=spawning_actions))
    gen_ac = spawning_actions.get(gen.result_id)
    family = gen.method_family
    operator_id = None
    config_delta = dict(gen_ac.config_delta or {} if gen_ac is not None else {})
    if gen.result_id != r.result_id:
        parent_result_id = gen.result_id
    else:
        parent_result_id = gen_ac.parent_result_id if gen_ac is not None and gen_ac.parent_result_id else r.parent_ids[0] if r.parent_ids else None
    return (family, operator_id, config_delta, parent_result_id)


def build_route_values(
    results: list[ResultRecord],
    window_results: list[ResultRecord],
    spawning_actions: dict[str, ActionCandidate] | None,
    cfg: StateClassifierConfig | None = None,
    near_miss_dedup_trusted: bool = True,
    gpu_h_since_last_su: float | None = None,
    *, sources: RouteSources | None = None,
) -> list[RouteValueSummary]:
    """Build route summaries through the focused evidence component.

    This public entry point delegates to :mod:`trex.evidence.route_values`,
    which holds the implementation.
    """
    return build_route_value_summaries(
        sources=sources,
        results=results,
        window_results=window_results,
        spawning_actions=spawning_actions,
        config=cfg or StateClassifierConfig(),
        route_diagnostic_improvement=_route_diagnostic_improvement,
        near_miss_dedup_trusted=near_miss_dedup_trusted,
        gpu_h_since_last_su=gpu_h_since_last_su,
    )


def _record_deficits(r: ResultRecord, cfg: ReducerConfig) -> dict[str, float]:
    """Signed-positive deficit per strict axis for one record (0 = passes)."""
    out: dict[str, float] = {}
    for axis in ("pLDDT", "iPAE", "binder_scRMSD"):
        v = _axis_metric_for(r, axis)
        if v is None:
            continue
        thr, direction, margin = _axis_threshold(cfg, axis)
        _, d = label_axis(v, thr, direction, margin, exclusive=_axis_exclusive(axis))
        out[axis] = d
    return out


def _select_lifetime_designs(
    results: list[ResultRecord],
    spawning_actions: dict[str, ActionCandidate] | None,
    cfg: ReducerConfig,
    *,
    k_best: int = 5,
    k_near: int = 5,
) -> dict[str, list[ResultRecord]]:
    """Select lifetime best and near misses with the existing order and dedup rules.

    Only result identities are selected here; shared facts are materialized once
    by build_design_examples after all selection memberships are known.
    """
    sp = spawning_actions or {}
    by_result_id = {r.result_id: r for r in results}

    def _quality(r: ResultRecord) -> float:
        p = _axis_metric_for(r, "pLDDT"); i = _axis_metric_for(r, "iPAE")
        s = _axis_metric_for(r, "binder_scRMSD")
        if p is None or i is None or s is None:
            return float("-inf")
        # Use the shared qualification thresholds and margins.
        return (
            (p - cfg.pLDDT_threshold) / NEAR_PASS_MARGINS["pLDDT"]
            + (cfg.iPAE_threshold - i) / NEAR_PASS_MARGINS["iPAE"]
            + (cfg.binder_scRMSD_threshold - s) / NEAR_PASS_MARGINS["binder_scRMSD"]
        )

    def _su_bin(r: ResultRecord):
        # Official SU exemplar bin; no fallback on raw/offline reducer replay.
        return _su_key(r)

    # BEST: strict+ok, deduped by SU bin (distinct structures), ranked by quality.
    strict = [r for r in results if r.exit_status == "ok" and is_strict_success(r.metrics, policy=record_policy(r))]
    strict.sort(key=lambda r: (-_quality(r), r.result_id))
    best: list[ResultRecord] = []
    seen_bin: set = set()
    for r in strict:
        b = _su_bin(r)
        if b is None or b in seen_bin:
            continue
        seen_bin.add(b)
        best.append(r)
        if len(best) >= k_best:
            break

    # NEAR-MISS: closest-to-passing failures, deduped by the recorded recipe.
    def _closeness(r: ResultRecord) -> float:
        defs = _record_deficits(r, cfg)
        dom = dominant_deficit_axis(defs)
        if dom is None:
            return float("inf")
        return defs[dom] / (NEAR_PASS_MARGINS.get(dom, 1.0) or 1.0)

    nm = [r for r in results if r.exit_status == "ok" and is_near_miss(r.metrics, policy=record_policy(r))]
    nm.sort(key=lambda r: (_closeness(r), r.result_id))
    near: list[ResultRecord] = []
    seen_sig: set = set()
    for r in nm:
        _fam, op, cd, _parent_rid = _effective_provenance(
            r, by_result_id=by_result_id, spawning_actions=sp)
        sig = _recipe_signature(cd, **_recipe_identity_context(
            r, by_result_id=by_result_id, spawning_actions=sp))
        if sig in seen_sig:
            continue
        seen_sig.add(sig)
        near.append(r)
        if len(near) >= k_near:
            break

    return {LIFETIME_BEST: best, LIFETIME_NEAR_MISS: near}


def build_design_examples(
    all_results: list[ResultRecord],
    window_results: list[ResultRecord],
    spawning_actions: dict[str, ActionCandidate] | None,
    cfg: ReducerConfig,
    *,
    enable_exemplars: bool = True,
    source_result_refs: dict | None = None,
    archive_id: str | None = None,
) -> list[DesignExample]:
    """Preserve selected identities/ranks; materialize each exact result once."""
    from copy import deepcopy
    from .identity import RecordRef, digest
    from .schemas import to_jsonable
    sp = spawning_actions or {}
    by_id = {row.result_id: row for row in all_results}
    selections = {RECENT_PATTERN: _select_recent_designs(
        window_results, cfg, by_result_id=by_id, spawning_actions=sp)}
    if enable_exemplars:
        selections.update(_select_lifetime_designs(
            all_results, sp, cfg, k_best=cfg.max_exemplars_best,
            k_near=cfg.max_exemplars_near))
    members = {}
    for role, records in selections.items():
        for rank, record in enumerate(records):
            # Do not collapse distinct revisions merely because their local IDs match.
            key = (record.result_id, digest(to_jsonable(record)))
            if key not in members:
                members[key] = (record, {})
            members[key][1][role] = rank
    output = []
    for record, selected_as in members.values():
        gen = resolve_generating_record(record, by_result_id=by_id, spawning_actions=sp)
        candidate = sp.get(gen.result_id)
        source = (source_result_refs or {}).get(record.result_id)
        if not (isinstance(source, RecordRef) and source.kind == "result"
                and source.local_id == record.result_id and source.archive_id == archive_id):
            source = None  # Unbound library data has no invented archive/hash authority.
        label = None
        if RECENT_PATTERN in selected_as:
            labels = []
            for axis in ("pLDDT", "iPAE"):
                value = _axis_metric_for(record, axis)
                if value is None:
                    break
                threshold, direction, margin = _axis_threshold(cfg, axis)
                labels.append(f"{axis}={label_axis(value, threshold, direction, margin)[0]}")
            if len(labels) == 2:
                label = "/".join(labels)
        deficits = _record_deficits(record, cfg)
        has_lifetime = LIFETIME_BEST in selected_as or LIFETIME_NEAR_MISS in selected_as
        contract = (candidate.intent_contract or {}) if candidate else {}
        output.append(DesignExample(
            result_id=record.result_id, family=gen.method_family,
            selected_as=dict(selected_as), metrics=dict(record.metrics or {}),
            axis_deficits=deficits, dominant_deficit_axis=dominant_deficit_axis(deficits),
            result_ref=source, config_delta=dict(candidate.config_delta or {}) if candidate else {},
            record_parent_ids=list(record.parent_ids or []), generating_result_id=gen.result_id,
            execution_parent_result_id=candidate.parent_result_id if candidate else None,
            execution_parent_ref=deepcopy(contract.get("execution_parent_ref")),
            joint_pattern_label=label,
            diagnostic_blocking_axis=worst_actionable_diagnostic_axis(gen) if has_lifetime else None,
            su_bin=_su_key(record) if LIFETIME_BEST in selected_as else None))
    return output


def _accumulate_canonical_axis_outcomes(summary, record):
    """Count measured axis outcomes, not model prose or execution eligibility.

    Each denominator is completed canonical-primary records of one scoring
    protocol. Missing/held/native observations never become failed measurements.
    """
    from .structural_progress import progress
    bins = record.bins or {}
    reason = None
    if bins.get("observation_profile") != summary["observation_profile"]:
        reason = "other_profile_or_native"
    elif bins.get("canonical_primary") not in (True, "true"):
        reason = "nonprimary"
    elif bins.get("evaluation_status") != "complete":
        reason = "not_complete"
    elif record.exit_status != "ok":
        reason = "execution_not_ok"
    else:
        detail = progress({"bins": bins, "metrics": record.metrics})
        if detail["status"] not in ("strict", "valid_nonstrict"):
            reason = detail["status"]
        elif not bins.get("scoring_protocol_sha256"):
            reason = "missing_protocol_identity"
    if reason:
        excluded = summary["excluded_records"]
        excluded[reason] = excluded.get(reason, 0) + 1
        return
    protocol = bins["scoring_protocol_sha256"]
    group = summary["by_protocol"].setdefault(protocol, {
        "complete_records": 0,
        "all_failed_axis_counts": {axis: 0 for axis in STRICT_SUCCESS},
        "largest_positive_deficit_counts": {},
    })
    group["complete_records"] += 1
    for axis, values in detail["axes"].items():
        group["all_failed_axis_counts"][axis] += int(not values["meets_target"])
    dominant = dominant_deficit_axis({axis: values["gap_to_boundary"]
                                     for axis, values in detail["axes"].items()})
    if dominant is not None:
        counts = group["largest_positive_deficit_counts"]
        counts[dominant] = counts.get(dominant, 0) + 1


def build_strategy_feedback(
    results: list[ResultRecord],
    spawning_actions: dict[str, ActionCandidate] | None,
    cfg: ReducerConfig,
    *,
    max_per_class: int = 4,
    near_miss_dedup_trusted: bool = True,
    sources: RouteSources | None = None,
) -> list[dict[str, Any]]:
    """Compact outcome ledger by strategy.

    Planner feedback should not be success-only: it needs to know which
    strategies nearly worked, which failed on which axes, and which consumed
    budget without producing canonical signal. Diagnostic-only generator records
    that do not carry the strict AF2 axes are counted as diagnostic artifacts,
    not failures; their canonical pass/fail signal is attributed through the
    downstream structure_refilter record by _effective_provenance().
    """
    sp = spawning_actions or {}
    from .af2_protocol import selected_observation_profile
    from .campaign_profiles import CANONICAL_OBSERVATION_PROFILES
    observation_profile = selected_observation_profile()
    canonical_outcomes = observation_profile in CANONICAL_OBSERVATION_PROFILES
    sources = sources if sources is not None else RouteSources(results, sp)
    by_result_id = sources.by_result_id

    from .capability_registry import default_registry as _dr_strategy
    _strategy_registry = _dr_strategy()

    def _tick_int(tick_id: str | None) -> int:
        if not tick_id:
            return -1
        if tick_id.startswith("tick") and tick_id[4:].isdigit():
            return int(tick_id[4:])
        if tick_id.isdigit():
            return int(tick_id)
        return -1

    def _has_strict_axes(r: ResultRecord) -> bool:
        return all(_axis_metric_for(r, ax) is not None for ax in ("pLDDT", "iPAE", "binder_scRMSD"))

    def _near_miss_key(r: ResultRecord) -> str:
        bins = r.bins or {}
        if tm06_only():
            return near_miss_pool_key(r)
        # Prefer full near-miss clustering over the recent scored-window clustering.
        return (
            bins.get("foldseek_near_miss")
            or bins.get("foldseek")
            or bins.get("foldseek_su")
            or bins.get("refilter_source")
            or r.result_id
        )

    def _rate_rankable_family(family: str) -> bool:
        cap = _strategy_registry.get(family)
        if cap is None:
            return True
        return (
            getattr(cap, "role", "generator") != "refilter"
            and not getattr(cap, "outputs_diagnostic_only", False)
        )

    def _closeness(r: ResultRecord) -> float:
        defs = _record_deficits(r, cfg)
        dom = dominant_deficit_axis(defs)
        if dom is None:
            return float("inf")
        return defs[dom] / (NEAR_PASS_MARGINS.get(dom, 1.0) or 1.0)

    buckets: dict[str, dict[str, Any]] = {}
    route_info_by_result_id: dict[str, dict[str, Any]] = {}
    for r in results:
        info = sources.identity(r)
        route_info_by_result_id[r.result_id] = info
        fam = str(info["action_family"])
        identity_context = _recipe_identity_context(r, by_result_id=by_result_id, spawning_actions=sp, sources=sources)
        cd = dict(info.get("config_delta") or {})
        sig = str(info["strategy_key"])
        b = buckets.setdefault(
            sig,
            {
                "strategy_key": sig,
                "family": fam,
                "root_family": info.get("root_family"),
                "parent_strategy_key": info.get("parent_strategy_key"),
                "refilter_role": info.get("refilter_role"),
                "source_recorded": identity_context["source_recorded"],
                "action_refilter_role": identity_context["refilter_role"],
                "config_delta": dict(cd or {}),
                "attempts": 0,
                "attempt_keys": set(),
                "result_count": 0,
                "gpu_h": 0.0,
                "lineage_charge_ids": set(),
                "strict_count": 0,
                "strict_su_bins": set(),
                "near_miss_bins": set(),
                "joint_fail_count": 0,
                "other_failure_count": 0,
                "timeout_count": 0,
                "operator_interruptions": 0,
                "scientific_stops": 0, "resource_stops": 0,
                "nonzero_exit_count": 0,
                "no_artifacts_count": 0,
                "diagnostic_only_count": 0,
                "dominant_failure_axes": {},
                **({"canonical_axis_outcomes": {
                    "observation_profile": observation_profile,
                    "by_protocol": {}, "excluded_records": {},
                }} if canonical_outcomes else {}),
                "advisory_score_values": {},
                "near_miss_reps_by_bin": {},
                "failure_reps": [],
                "last_tick": -1,
            },
        )
        ac = sp.get(r.result_id)
        b["attempt_keys"].add(ac.candidate_id if ac is not None else r.result_id)
        b["result_count"] += 1
        b["gpu_h"] += float(r.gpu_h or 0.0)
        for parent in sources.lineage(r):
            parent_info = route_info_by_result_id.get(parent.result_id)
            if parent_info is None:
                parent_info = sources.identity(parent)
                route_info_by_result_id[parent.result_id] = parent_info
            parent_sig = str(parent_info["strategy_key"])
            if parent_sig == sig:
                continue
            charged = b["lineage_charge_ids"]
            if parent.result_id in charged:
                continue
            charged.add(parent.result_id)
            b["gpu_h"] += float(parent.gpu_h or 0.0)
        b["last_tick"] = max(b["last_tick"], _tick_int(r.tick_id))
        for score_key, score_value in _record_advisory_scores(r).items():
            b["advisory_score_values"].setdefault(score_key, []).append(score_value)

        if canonical_outcomes:
            _accumulate_canonical_axis_outcomes(b["canonical_axis_outcomes"], r)

        # A typed label/raw-value conflict is held (reported in
        # structural_label_conflicts): no strict, near-miss or failure classification.
        if _structural_label_conflict(r) is not None:
            continue
        ok = r.exit_status == "ok"
        has_axes = _has_strict_axes(r)
        if ok and is_strict_success(r.metrics, policy=record_policy(r)):
            b["strict_count"] += 1
            key = _su_key(r)
            if key is not None:
                b["strict_su_bins"].add(key)
            continue

        defs = _record_deficits(r, cfg)
        dom = dominant_deficit_axis(defs)
        if dom is not None:
            axes = b["dominant_failure_axes"]
            axes[dom] = axes.get(dom, 0) + 1

        if ok and near_miss_dedup_trusted and is_near_miss(r.metrics, policy=record_policy(r)):
            nm_key = _near_miss_key(r)
            b["near_miss_bins"].add(nm_key)
            rep = (_closeness(r), r.result_id)
            old = b["near_miss_reps_by_bin"].get(nm_key)
            if old is None or rep < old:
                b["near_miss_reps_by_bin"][nm_key] = rep
        elif ok and is_near_miss(r.metrics, policy=record_policy(r)):
            # The design is scientifically close, but its structural near-miss
            # dedup is untrusted this tick. Do not count it as a near-miss basin,
            # and do not demote it to ordinary failure. The raw exemplar/metrics
            # remain available with dedup_trust=degraded in the prompt.
            b["diagnostic_only_count"] += 1
        elif ok and is_joint_fail(r.metrics, policy=record_policy(r)):
            b["joint_fail_count"] += 1
            b["failure_reps"].append((b["last_tick"], r.result_id))
        elif not ok:
            if r.exit_status == "timeout":
                b["timeout_count"] += 1
            elif r.exit_status == "interrupted":
                category = (r.bins or {}).get("failure_category")
                count_key = {"scientific_stop": "scientific_stops", "resource_limit": "resource_stops"}.get(category, "operator_interruptions")
                b[count_key] += 1
                continue
            elif r.exit_status == "nonzero_exit":
                b["nonzero_exit_count"] += 1
            elif r.exit_status == "no_artifacts":
                b["no_artifacts_count"] += 1
            b["failure_reps"].append((b["last_tick"], r.result_id))
        elif has_axes:
            b["other_failure_count"] += 1
            b["failure_reps"].append((b["last_tick"], r.result_id))
        else:
            b["diagnostic_only_count"] += 1

    def _render(b: dict[str, Any]) -> dict[str, Any]:
        strict_su = len(b["strict_su_bins"])
        near_miss_count = len(b["near_miss_bins"])
        failure_count = (
            b["joint_fail_count"]
            + b["other_failure_count"]
            + b["timeout_count"]
            + b["nonzero_exit_count"]
            + b["no_artifacts_count"]
        )
        near_reps = [
            rid for _score, rid in sorted(
                b["near_miss_reps_by_bin"].values(),
                key=lambda x: (x[0], x[1]),
            )[:3]
        ]
        fail_reps = [
            rid for _tick, rid in sorted(b["failure_reps"], key=lambda x: (-x[0], x[1]))[:3]
        ]
        gpu_h = float(b["gpu_h"])
        rate_rankable = _rate_rankable_family(b["family"])
        return {
            "strategy_key": b["strategy_key"],
            "family": b["family"],
            "root_family": b.get("root_family"),
            "parent_strategy_key": b.get("parent_strategy_key"),
            "refilter_role": b.get("refilter_role"),
            "config_delta": b["config_delta"],
            "feedback_scope": "exact_route_method_config",
            "repeat_policy": "not_a_ban_single_failure_is_insufficient",
            "attempts": len(b["attempt_keys"]),
            "result_count": b["result_count"],
            "gpu_h": round(gpu_h, 4),
            "strict_count": b["strict_count"],
            "strict_su": strict_su,
            "su_per_gpu_h": (
                round(strict_su / gpu_h, 4)
                if rate_rankable and strict_su and gpu_h > 0 else None
            ),
            "near_miss_count": near_miss_count,
            "failure_count": failure_count,
            "joint_fail_count": b["joint_fail_count"],
            "other_failure_count": b["other_failure_count"],
            "timeout_count": b["timeout_count"],
            "operator_interruptions": b["operator_interruptions"],
            "scientific_stops": b["scientific_stops"], "resource_stops": b["resource_stops"],
            "nonzero_exit_count": b["nonzero_exit_count"],
            "no_artifacts_count": b["no_artifacts_count"],
            "diagnostic_only_count": b["diagnostic_only_count"],
            "dominant_failure_axes": dict(sorted(b["dominant_failure_axes"].items())),
            **({"canonical_axis_outcomes": b["canonical_axis_outcomes"]} if canonical_outcomes else {}),
            "advisory_scores": _summarize_advisory_scores(b["advisory_score_values"], family=b["family"]),
            "representative_near_miss_ids": near_reps,
            "representative_failure_ids": fail_reps,
            "last_tick": b["last_tick"],
        }

    rendered = [_render(b) for b in buckets.values()]
    success_pool = [x for x in rendered if x["strict_su"] > 0]
    primary_success = sorted(
        success_pool,
        key=lambda x: (-(x["su_per_gpu_h"] or 0.0), -x["strict_su"], -x["last_tick"]),
    )[:max_per_class]
    # Retain diagnostic-route successes even when direct productivity is unset.
    diagnostic_success = sorted(
        [
            x for x in success_pool
            if x["su_per_gpu_h"] is None and x.get("diagnostic_only_count", 0) > 0
        ],
        key=lambda x: (-x["strict_su"], -x["last_tick"]),
    )[:max_per_class]
    success_by_key: dict[str, dict[str, Any]] = {}
    for x in primary_success + diagnostic_success:
        success_by_key.setdefault(x["strategy_key"], x)
    success = list(success_by_key.values())
    near = sorted(
        [x for x in rendered if x["near_miss_count"] > 0],
        key=lambda x: (-x["near_miss_count"], x["failure_count"], -x["last_tick"]),
    )[:max_per_class]
    failed = sorted(
        [x for x in rendered if x["failure_count"] > 0 and x["strict_su"] == 0],
        key=lambda x: (-x["failure_count"], -x["gpu_h"], -x["last_tick"]),
    )[:max_per_class]
    diagnostic = sorted(
        [
            x for x in rendered
            if (x["diagnostic_only_count"] > 0 or x["advisory_scores"])
            and x["strict_su"] == 0
            and x["near_miss_count"] == 0
        ],
        key=lambda x: (
            -x["diagnostic_only_count"],
            -x["failure_count"],
            -x["gpu_h"],
            -x["last_tick"],
        ),
    )[:max(1, max_per_class // 2)]

    chosen: dict[tuple, dict[str, Any]] = {}
    for item in success + near + failed + diagnostic:
        key = (item["family"], json.dumps(item["config_delta"], sort_keys=True))
        identity = buckets[item["strategy_key"]]
        key += (False if identity["source_recorded"] else None, identity["action_refilter_role"])
        chosen.setdefault(key, item)
    return list(chosen.values())


# ---------------------------------------------------------------------------
# Top-level reducer
# ---------------------------------------------------------------------------


def _compute_diagnosis_outcomes_safe(
    all_results: list[ResultRecord],
    spawning_actions: dict[str, ActionCandidate] | None = None,
    hypotheses: list[HypothesisCard] | None = None,
    *, archive_id: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute advisory diagnosis outcomes, returning an explicit _status row on error.

    Import lazily to avoid the evidence_reducer/diagnosis_outcome dependency cycle.
    """
    try:
        from .diagnosis_outcome import compute_diagnosis_outcomes
        return compute_diagnosis_outcomes(
            all_results, spawning_actions=spawning_actions, hypotheses=hypotheses, archive_id=archive_id)
    except Exception as exc:  # noqa: BLE001
        return {
            "_status": {
                "status": "error",
                "error_type": type(exc).__name__,
                "error": str(exc)[:200],
            }
        }


def build_refold_probe_outcomes(
    window_results: list[ResultRecord],
    all_results: list[ResultRecord],
) -> dict[str, Any]:
    """Summarize advisory refolds relative to their recorded parents.

    Join refold_pLDDT/iPAE/binder_scRMSD to the parent identified by
    bins["refilter_source"] and count four mutually exclusive outcomes:
      - structure_limited: the parent does not qualify, but the advisory refold
        measurements satisfy the same numeric thresholds.
      - confirmed_limited: neither the parent nor the advisory refold qualifies.
      - parent_already_passes: the parent's canonical measurements qualify.
      - unjoined: the parent identifier cannot be resolved.
    These labels describe measurement comparisons, not established causes.
    Their counts sum to `probed`; return {} when there are no advisory probes.
    Advisory refolds never change qualification or run_su_count, and parent
    qualification alone does not establish structural uniqueness.
    """
    by_rid = {r.result_id: r for r in all_results}
    probed = 0
    structure_limited = 0
    confirmed_limited = 0
    parent_already_passes = 0
    unjoined = 0
    examples: list[str] = []
    for r in window_results:
        m = r.metrics or {}
        if not all(
            k in m for k in ("refold_pLDDT", "refold_iPAE", "refold_binder_scRMSD")
        ):
            continue
        probed += 1
        parent_rid = (r.bins or {}).get("refilter_source")
        parent = by_rid.get(parent_rid) if parent_rid else None
        if parent is None:
            # refilter_source empty OR a basename/path (degraded no-Foldseek path):
            # the parent's canonical score is unknown, so we cannot classify this
            # probe as structure-limited. Count as unjoined and move on.
            unjoined += 1
            continue
        if parent.metrics and is_strict_success(parent.metrics, policy=record_policy(parent)):
            # The parent already qualifies under its canonical measurements.
            parent_already_passes += 1
            continue
        refold_pass = is_strict_success(
            {
                "pLDDT": m["refold_pLDDT"],
                "iPAE": m["refold_iPAE"],
                "binder_scRMSD": m["refold_binder_scRMSD"],
            }, policy=record_policy(r)
        )
        if refold_pass:
            structure_limited += 1
            if parent_rid and parent_rid not in examples and len(examples) < 5:
                examples.append(parent_rid)
        else:
            confirmed_limited += 1
    if probed == 0:
        return {}
    out: dict[str, Any] = {
        "probed": probed,
        "structure_limited": structure_limited,
        "confirmed_limited": confirmed_limited,
    }
    if parent_already_passes:
        out["parent_already_passes"] = parent_already_passes
    if unjoined:
        out["unjoined"] = unjoined
    if examples:
        out["example_parent_ids"] = examples
    return out


def reduce_evidence(
    *,
    archive_id: str | None = None,
    source_result_refs: dict | None = None,
    tick_id: str,
    target_id: str,
    target_class: str,
    elapsed_wall_h: float,
    remaining_wall_h: float,
    pending_children: int,
    recorded_gpu_h_total: float,
    worker_wall_gpu_count: float | None = None,
    allocated_worker_gpu_h_total: float | None = None,
    run_su_hwm: int | None = None,
    run_su_hwm_delta: int | None = None,
    gpu_h_since_last_su: float | None = None,
    ticks_since_last_su: int | None = None,
    all_results: list[ResultRecord],
    window_results: list[ResultRecord],
    run_su_count: int,
    run_su_count_delta: int,
    duplicate_fraction: float | None,
    near_miss_count: int,
    top_bin_share: float | None,

    spawning_actions: dict[str, ActionCandidate] | None = None,
    enable_exemplars: bool = True,
    foldseek_su_status: str = "ok",
    foldseek_su_coverage: float | None = None,
    strict_su_top_bin_share: float | None = None,
    clustering_receipts: dict | None = None,
    structure_dedup_scope: str = "legacy_or_unknown",
    structure_dedup_fallback_count: int = 0,
    foldseek_archive_status: str = "legacy_or_unknown",
    foldseek_archive_coverage: float | None = None,
    foldseek_archive_result_scope: str = "lifetime_or_unknown",
    whole_archive_structure_dedup_scope: str = "legacy_or_unknown",
    whole_archive_structure_dedup_fallback_count: int = 0,
    sequence_dedup_status: str = "disabled",
    sequence_dedup_coverage: float | None = None,
    near_miss_dedup_status: str = "legacy_or_unknown",
    near_miss_dedup_coverage: float | None = None,
    near_miss_cluster_by_result_id: dict[str, str] | None = None,
    seq_unique_strict_count: int | None = None,
    seq_unique_strict_delta: int | None = None,
    joint_struct_seq_unique_count: int | None = None,
    seq_duplicate_fraction: float | None = None,
    top_seq_bin_share: float | None = None,
    charged_gpu_count: float | None = None,
    charged_gpu_h_total: float | None = None,
    charged_gpu_h_recent: float | None = None,
    charged_gpu_h_scope: str = "unavailable",
    execution_realization: dict[str, Any] | None = None,
    hypotheses: list[HypothesisCard] | None = None,
    cfg: ReducerConfig | None = None,
    policy=None,
    recent_allocated_worker_gpu_h: float | None = None,
    _family_signals_out: dict | None = None,
) -> EvidenceSummary:
    cfg = cfg or ReducerConfig()
    from .evaluation_policy import (records_policy, thresholds, baseline,
                                    RECORD_POLICY, ResolvedEvaluationPolicy)
    from dataclasses import replace
    values = records_policy(all_results, policy)
    # A current declared policy stays explicit; unmeasured source-free input stays absent.
    policy_document = policy.document() if isinstance(policy, ResolvedEvaluationPolicy) else None
    if values.axes != baseline().axes:
        limits = thresholds(values)
        cfg = replace(cfg, pLDDT_threshold=limits['pLDDT'][0], iPAE_threshold=limits['iPAE'][0],
                      binder_scRMSD_threshold=limits['binder_scRMSD'][0])
    if policy_document is None:
        import json
        policy_document = next((json.loads(r.bins[RECORD_POLICY]) for r in all_results
                                if RECORD_POLICY in (r.bins or {})), None)
    near_miss_signal_trusted = _near_miss_dedup_trusted(
        near_miss_dedup_status,
        near_miss_dedup_coverage,
        near_miss_count=near_miss_count,
    )

    axis_stats = {
        a: build_axis_stat(window_results, a, cfg)
        for a in ("pLDDT", "iPAE", "binder_scRMSD")
    }
    # Combine recent observations from every active family for diagnostic summaries.
    _diag_window = balanced_diagnostic_window(
        all_results, window_results, cfg.diagnostic_window_per_family
    )
    diagnostic_metric_stats = build_diagnostic_metric_stats(_diag_window)
    from .methods.evidence import evaluation_feedback
    independent_evaluations = evaluation_feedback(
        [r for r in all_results if r.target_id == target_id])
    jps = joint_patterns(window_results, cfg)
    mh = _family_signals(
        all_results,
        spawning_actions,
        near_miss_cluster_by_result_id=near_miss_cluster_by_result_id,
        near_miss_dedup_trusted=near_miss_signal_trusted,
    )
    # Overlay recent productivity on cumulative family evidence.
    mh_window = _family_signals(
        window_results,
        spawning_actions,
        near_miss_cluster_by_result_id=near_miss_cluster_by_result_id,
        near_miss_dedup_trusted=near_miss_signal_trusted,
    )
    # Credit only clusters first seen in the window; rediscovering an older cluster is
    # not a new SU.
    _window_ids = {r.result_id for r in window_results}
    _win_owner: dict[str, str] = {}
    _win_gpu_h: dict[str, float] = {}
    _by_rid_recent = {r.result_id: r for r in all_results}
    _spawn_recent = spawning_actions or {}
    _prewindow_su = {
        key for r in all_results
        if r.result_id not in _window_ids
        and _is_canonical_su_record(r, _spawn_recent)
        for key in [_su_key(r)]
        if key is not None
    }
    for r in window_results:
        _win_gpu_h[r.method_family] = _win_gpu_h.get(r.method_family, 0.0) + r.gpu_h
    # Match cumulative SU ownership when calculating recent rates: attribute canonical
    # evaluation outcomes to the generating family before considering advisory refolds.
    _win_strict_owned = [
        (r, resolve_generating_family(
            r, by_result_id=_by_rid_recent, spawning_actions=_spawn_recent))
        for r in window_results
        if _is_canonical_su_record(r, _spawn_recent)
    ]
    for r, _owner in sorted(
        _win_strict_owned, key=lambda ro: ro[1] == "structure_refilter"
    ):
        _key = _su_key(r)
        if _key is not None:
            _win_owner.setdefault(_key, _owner)
    _fam_marginal_su: dict[str, int] = {}
    for _k, _owner in _win_owner.items():
        if _k not in _prewindow_su:
            _fam_marginal_su[_owner] = _fam_marginal_su.get(_owner, 0) + 1
    def _near_miss_key_for_recent(r: ResultRecord) -> str:
        _b = r.bins or {}
        if tm06_only():
            return near_miss_pool_key(r, near_miss_cluster_by_result_id)
        return (
            (near_miss_cluster_by_result_id or {}).get(r.result_id)
            or _b.get("foldseek_near_miss")
            or _b.get("foldseek")
            or _b.get("refilter_source")
            or r.result_id
        )
    _by_all = {r.result_id: r for r in all_results}
    _spawn = spawning_actions or {}
    _score_lineage_cache: dict[str, tuple[ResultRecord, ...]] = {}

    def _cached_score_lineage_all(r: ResultRecord) -> tuple[ResultRecord, ...]:
        cached = _score_lineage_cache.get(r.result_id)
        if cached is None:
            cached = tuple(_score_conversion_lineage_records(
                r, by_result_id=_by_all, spawning_actions=_spawn,
            ))
            _score_lineage_cache[r.result_id] = cached
        return cached
    _prewindow_nm = {
        _near_miss_key_for_recent(r) for r in all_results
        if near_miss_signal_trusted
        and r.result_id not in _window_ids
        and _is_near_miss_credit(r)
    }
    _win_nm_owner: dict[str, str] = {}
    if near_miss_signal_trusted:
        for r in window_results:
            if _is_near_miss_credit(r):
                _owner = resolve_generating_family(
                    r, by_result_id=_by_all, spawning_actions=_spawn,
                )
                _win_nm_owner.setdefault(_near_miss_key_for_recent(r), _owner)
    _fam_marginal_nm: dict[str, int] = {}
    for _k, _owner in _win_nm_owner.items():
        if _k not in _prewindow_nm:
            _fam_marginal_nm[_owner] = _fam_marginal_nm.get(_owner, 0) + 1
    # Resolve evaluated outputs against the full archive because their generating
    # parents may predate the recent window.
    _win_chain_downstream_gpu_h: dict[str, float] = {}
    _win_chain_parent_gpu_h: dict[str, float] = {}
    _win_chain_parent_ids: dict[str, set[str]] = {}
    _win_chain_owner: dict[str, str] = {}  # chained cluster key -> upstream family
    for r in window_results:
        _pf = _diagnostic_parent_family(r, by_result_id=_by_all, spawning_actions=_spawn)
        if _pf is None:
            continue
        # Include failed evaluations and charge an out-of-window parent once when its
        # evaluated child falls within the window.
        _win_chain_downstream_gpu_h[_pf] = _win_chain_downstream_gpu_h.get(_pf, 0.0) + r.gpu_h
        for _parent in _cached_score_lineage_all(r):
            if _parent.result_id in _window_ids:
                continue
            _seen = _win_chain_parent_ids.setdefault(_pf, set())
            if _parent.result_id in _seen:
                continue
            _seen.add(_parent.result_id)
            _win_chain_parent_gpu_h[_pf] = (
                _win_chain_parent_gpu_h.get(_pf, 0.0)
                + float(_parent.gpu_h or 0.0)
            )
        if _is_canonical_su_record(r, _spawn):
            _key = _su_key(r)
            if _key is not None:
                _win_chain_owner.setdefault(_key, _pf)
    _fam_marginal_chained: dict[str, int] = {}
    for _k, _pf in _win_chain_owner.items():
        if _k not in _prewindow_su:
            _fam_marginal_chained[_pf] = _fam_marginal_chained.get(_pf, 0) + 1
    for fam, s in list(mh.items()):
        w = mh_window.get(fam)
        g = _win_gpu_h.get(fam, 0.0)
        if w is not None and w.su_per_gpu_h is None:
            recent = None          # refilter / diagnostic-only: not rate-rankable
        elif g > 0:
            recent = _fam_marginal_su.get(fam, 0) / g
        else:
            recent = None
        # chained-recent: marginal chained SU / recent ROUTE gpu_h (upstream window
        # gpu_h + downstream refilter window gpu_h). None when the lane produced no
        # NEW chained SU this window — so a dry diagnostic lane reads as dry.
        chained_n = _fam_marginal_chained.get(fam, 0)
        chained_route_g = (
            g
            + _win_chain_downstream_gpu_h.get(fam, 0.0)
            + _win_chain_parent_gpu_h.get(fam, 0.0)
        )
        chained_recent = (chained_n / chained_route_g) if (chained_n and chained_route_g > 0) else None
        mh[fam] = replace(
            s,
            su_per_gpu_h_recent=recent,
            near_miss_yield_recent=_fam_marginal_nm.get(fam, 0),
            chained_strict_yield_su_recent=chained_n,
            chained_su_per_gpu_h_recent=chained_recent,
        )
    if _family_signals_out is not None:
        _family_signals_out.update(mh)

    # With a wall-clock window the recent rate's denominator is that window's
    # worker-wall GPU-h (the objective's denominator), not the GPU-h recorded on its
    # result rows (record time is 0.51-0.78 of wall time, which would read rates 1.3-2x high).
    gpu_h_window = (recent_allocated_worker_gpu_h if recent_allocated_worker_gpu_h is not None
                    else sum(r.gpu_h for r in window_results))
    strict_count_total = sum(m.strict_yield for m in mh.values())
    state = None  # Planner owns the advisory state; these are scientific observations.

    su_per_gpu_h = run_su_count_delta / gpu_h_window if gpu_h_window > 0 else None
    # Cumulative route-attributed worker-compute rate.
    run_su_per_recorded_gpu_h_total = (
        run_su_count / recorded_gpu_h_total
        if recorded_gpu_h_total and recorded_gpu_h_total > 0
        else None
    )
    run_su_per_allocated_worker_gpu_h_total = (
        run_su_count / allocated_worker_gpu_h_total
        if allocated_worker_gpu_h_total is not None and allocated_worker_gpu_h_total > 0
        else None
    )
    run_su_hwm_per_allocated_worker_gpu_h_total = (
        run_su_hwm / allocated_worker_gpu_h_total
        if run_su_hwm is not None and allocated_worker_gpu_h_total is not None and allocated_worker_gpu_h_total > 0
        else None
    )
    run_su_per_charged_gpu_h_total = (
        run_su_count / charged_gpu_h_total
        if charged_gpu_h_total is not None and charged_gpu_h_total > 0
        else None
    )
    run_su_per_charged_gpu_h_recent = (
        run_su_count_delta / charged_gpu_h_recent
        if charged_gpu_h_recent is not None and charged_gpu_h_recent > 0
        else None
    )

    route_sources = RouteSources(all_results, spawning_actions or {}, by_result_id=_by_all)
    parent_artifact_result_ids = sorted(
        r.result_id for r in all_results if _has_usable_parent_artifact(r)
    )

    # best-K / near-miss-K concrete binders WITH their full setup + metrics,
    # over the WHOLE run (best = all-time strongest to build on; near-miss =
    # closest failures to diagnose). spawning_actions supplies the config/operator.
    # enable_exemplars=False is the ablation OFF arm (the Planner sees no
    # best/near-miss exemplar block) — for the with/without A/B.
    design_examples = build_design_examples(
        all_results, window_results, spawning_actions, cfg,
        enable_exemplars=enable_exemplars, source_result_refs=source_result_refs,
        archive_id=archive_id)
    strategy_feedback = build_strategy_feedback(
        all_results, spawning_actions, cfg, sources=route_sources,
        near_miss_dedup_trusted=near_miss_signal_trusted,
    )
    route_values = build_route_values(
        all_results, window_results, spawning_actions, cfg.state, sources=route_sources,
        near_miss_dedup_trusted=near_miss_signal_trusted,
        gpu_h_since_last_su=gpu_h_since_last_su,
    )
    from .route_feedback import attach_feedback
    route_values = attach_feedback(route_values, strategy_feedback)
    refilter_roles = refilter_role_health(all_results, spawning_actions)

    axis_generating_families: dict[str, dict[str, int]] = {}
    for r in window_results:
        carried = [a for a in axis_stats if a in (r.metrics or {})]
        if not carried:
            continue
        owner = resolve_generating_family(r, by_result_id=_by_all, spawning_actions=_spawn)
        for a in carried:
            counts = axis_generating_families.setdefault(a, {})
            counts[owner] = counts.get(owner, 0) + 1

    return EvidenceSummary(
        tick_id=tick_id,
        resolved_evaluation_policy=policy_document,
        target_id=target_id,
        target_class=target_class,
        axis_generating_families={a: dict(sorted(c.items())) for a, c in sorted(axis_generating_families.items())},
        elapsed_wall_h=elapsed_wall_h,
        remaining_wall_h=remaining_wall_h,
        completed_children=len(all_results),
        pending_children=pending_children,
        recorded_gpu_h_total=recorded_gpu_h_total,
        recent_allocated_worker_gpu_h=recent_allocated_worker_gpu_h,
        gpu_h_since_last_su=gpu_h_since_last_su,
        ticks_since_last_su=ticks_since_last_su,
        strict_count=strict_count_total,
        run_su_count=run_su_count,
        run_su_count_delta=run_su_count_delta,


        foldseek_su_status=foldseek_su_status,
        foldseek_su_coverage=foldseek_su_coverage,
        strict_su_top_bin_share=strict_su_top_bin_share,
        top_bin_sample_count=sum(bool((r.bins or {}).get("foldseek")) for r in window_results),
        strict_su_sample_count=sum(
            bool((r.bins or {}).get("foldseek_su"))
            and _is_canonical_su_record(r, spawning_actions)
            for r in window_results
        ),
        structural_diversity_profile=active_profile() if tm06_only() else "legacy",
        clustering_receipts=clustering_receipts or {},
        structure_dedup_scope=structure_dedup_scope,
        structure_dedup_fallback_count=structure_dedup_fallback_count,
        foldseek_archive_status=foldseek_archive_status,
        foldseek_archive_coverage=foldseek_archive_coverage,
        foldseek_archive_result_scope=foldseek_archive_result_scope,
        whole_archive_structure_dedup_scope=whole_archive_structure_dedup_scope,
        whole_archive_structure_dedup_fallback_count=whole_archive_structure_dedup_fallback_count,
        near_miss_dedup_status=near_miss_dedup_status,
        near_miss_dedup_coverage=near_miss_dedup_coverage,
        sequence_dedup_status=sequence_dedup_status,
        sequence_dedup_coverage=sequence_dedup_coverage,
        seq_unique_strict_count=seq_unique_strict_count,
        seq_unique_strict_delta=seq_unique_strict_delta,
        joint_struct_seq_unique_count=joint_struct_seq_unique_count,
        seq_duplicate_fraction=seq_duplicate_fraction,
        top_seq_bin_share=top_seq_bin_share,
        run_su_per_recorded_gpu_h_total=run_su_per_recorded_gpu_h_total,
        worker_wall_gpu_count=worker_wall_gpu_count,
        allocated_worker_gpu_h_total=allocated_worker_gpu_h_total,
        run_su_per_allocated_worker_gpu_h_total=run_su_per_allocated_worker_gpu_h_total,
        run_su_hwm=run_su_hwm,
        run_su_hwm_delta=run_su_hwm_delta,
        run_su_hwm_per_allocated_worker_gpu_h_total=run_su_hwm_per_allocated_worker_gpu_h_total,
        charged_gpu_count=charged_gpu_count,
        charged_gpu_h_total=charged_gpu_h_total,
        charged_gpu_h_recent=charged_gpu_h_recent,
        charged_gpu_h_scope=charged_gpu_h_scope,
        run_su_per_charged_gpu_h_total=run_su_per_charged_gpu_h_total,
        run_su_per_charged_gpu_h_recent=run_su_per_charged_gpu_h_recent,
        parent_artifact_result_ids=parent_artifact_result_ids,
        su_per_gpu_h_recent=su_per_gpu_h,
        duplicate_fraction=duplicate_fraction,
        top_bin_share=top_bin_share,
        axis_stats=axis_stats,
        joint_patterns=jps,
        near_miss_count=near_miss_count,
        structural_label_conflicts=_structural_label_conflicts(all_results),
        diagnostic_metric_stats=diagnostic_metric_stats,
        independent_evaluations=independent_evaluations,
        # Use a lazy import to avoid the evidence_reducer/diagnosis_outcome dependency cycle.
        diagnosis_outcomes=_compute_diagnosis_outcomes_safe(
            all_results, spawning_actions, hypotheses, archive_id=archive_id),
        # Join advisory refolds to canonical parent scores for subsequent planning.
        refold_probe_outcomes=build_refold_probe_outcomes(
            window_results, all_results),
        refilter_role_health=refilter_roles,

        state_label=state,
        design_examples=design_examples,

        route_values=route_values,
        execution_realization=with_failure_counts(execution_realization, all_results),
    )
