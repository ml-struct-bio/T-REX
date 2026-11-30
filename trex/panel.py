"""Strict candidate panel selection, quality and diversity reporting."""

from __future__ import annotations
from .output_identity import structure_file
from .evaluation_policy import record_policy

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .schemas import PanelSelection, ResultRecord
from .sequence_clusterer import STRICT_SEQUENCE_CLUSTER_KEY, strict_sequence_cluster_id
from .success_criteria import (
    NEAR_PASS_MARGINS,
    STRICT_SUCCESS,
    is_near_miss,
    is_strict_success,
)


@dataclass(frozen=True)
class ProductionPanelConfig:
    """Archive-level selector from verified strict measurements and deduplication."""

    K: int = 8
    near_miss_K: int = 4
    require_structure_artifact: bool = True
    require_trusted_structure_bin: bool = True
    allow_structural_duplicates_when_underfilled: bool = False
    calibration_ref: str = "complexa_strict_panel_selector"
    bin_keys: tuple[str, ...] = (
        "structure",
        STRICT_SEQUENCE_CLUSTER_KEY,
        "contact",
        "epitope",
        "family",
    )


def _has_structure_artifact(candidate: ResultRecord) -> bool:
    return structure_file(candidate.artifacts or {}) is not None


def strict_margin_units(candidate: ResultRecord) -> dict[str, float]:
    """Positive strict-pass margin in near-pass units; missing axes score 0."""
    m = candidate.metrics or {}
    from .evaluation_policy import thresholds
    strict = thresholds(record_policy(candidate))
    out: dict[str, float] = {}
    for axis, (thr, direction) in strict.items():
        v = m.get(axis)
        if not isinstance(v, (int, float)):
            out[axis] = 0.0
            continue
        if direction == "increase":
            raw = float(v) - thr
        else:
            raw = thr - float(v)
        out[axis] = max(0.0, raw / (NEAR_PASS_MARGINS.get(axis, 1.0) or 1.0))
    return out


def strict_margin_quality(candidate: ResultRecord) -> float:
    """Comparable quality from the three canonical strict axes only."""
    margins = strict_margin_units(candidate)
    return sum(min(v, 3.0) for v in margins.values()) / (3.0 * len(STRICT_SUCCESS))


def production_quality(candidate: ResultRecord) -> float:
    """Transparent wet-lab panel rank score for strict-success records.

    The base is the strict-margin score on the same three Complexa axes used
    for success. Secondary terms are small bonuses only when already present;
    they must not convert a non-strict candidate into a selected success.
    """
    # /(3.0*len(STRICT_SUCCESS)) tracks the axis set automatically (each axis is
    # clamped to min(v,3.0)); hardcoding /9.0 silently mis-normalizes if a 4th
    # strict axis is ever added to success_criteria.STRICT_SUCCESS.
    base = strict_margin_quality(candidate)
    metrics = candidate.metrics or {}

    def _optional_score(*keys: str) -> float | None:
        for key in keys:
            v = metrics.get(key)
            if isinstance(v, (int, float)):
                return max(0.0, min(1.0, float(v)))
        return None

    bonuses = []
    for keys in (
        ("clash_developability_score", "developability_score"),
        ("hotspot_contact_satisfaction", "contact_satisfaction"),
        ("multi_verifier_agreement",),
    ):
        v = _optional_score(*keys)
        if v is not None:
            bonuses.append(v)
    bonus = (sum(bonuses) / len(bonuses)) if bonuses else 0.0
    # Keep strict margins dominant. Optional panel metrics can reorder close
    # strict winners but cannot overwhelm weak strict margins.
    return 0.85 * base + 0.15 * bonus


def production_bins(candidate: ResultRecord) -> dict[str, str]:
    b = candidate.bins or {}
    out = {
        # `foldseek_su` is the only trusted production structural bin. The
        # fallback remains available for explicitly provisional/near-miss views,
        # but ProductionPanelConfig requires the trusted key by default.
        "structure": (
            b.get("foldseek_su") or b.get("refilter_source") or candidate.result_id
        ),
        # Resolve the generating family so evaluation records preserve family diversity.
        "family": b.get("refilter_source_family") or candidate.method_family,
    }
    seq_bin = strict_sequence_cluster_id(candidate)
    if seq_bin:
        out[STRICT_SEQUENCE_CLUSTER_KEY] = seq_bin
    for key in ("contact", "epitope"):
        if b.get(key):
            out[key] = b[key]
    return out


def _hard_gate_failure(
    candidate: ResultRecord, cfg: ProductionPanelConfig
) -> str | None:
    if candidate.exit_status != "ok":
        return f"exit_status:{candidate.exit_status}"
    if candidate.bins.get("output_chain_identity") == "unresolved":
        return "unresolved_output_chain_identity"
    if not is_strict_success(candidate.metrics, policy=record_policy(candidate)):
        return "not_strict_success"
    if cfg.require_structure_artifact and not _has_structure_artifact(candidate):
        return "missing_structure_artifact"
    if cfg.require_trusted_structure_bin and not (candidate.bins or {}).get(
        "foldseek_su"
    ):
        return "missing_trusted_structure_bin"
    return None


def _summarize_failures(failures: list[str]) -> list[str]:
    counts: dict[str, int] = {}
    for reason in failures:
        counts[reason] = counts.get(reason, 0) + 1
    return [f"{reason}:{n}" for reason, n in sorted(counts.items())]


def _new_bin_count(
    candidate: ResultRecord,
    selected: list[ResultRecord],
    keys: tuple[str, ...],
) -> int:
    bins = production_bins(candidate)
    seen: dict[str, set[str]] = {k: set() for k in keys}
    for s in selected:
        for k, v in production_bins(s).items():
            if k in seen:
                seen[k].add(v)
    return sum(1 for k, v in bins.items() if k in seen and v not in seen[k])


def select_production_panel(
    pool: list[ResultRecord],
    *,
    cfg: ProductionPanelConfig | None = None,
    panel_id: str = "production_panel_0001",
) -> PanelSelection:
    """Select strict-success wet-lab candidates from the whole archive.

    Primary objective remains SU/GPU-h; this deterministic selector is the
    panel-facing artifact: high-quality strict candidates, structurally
    deduped first, with sequence/contact/epitope/source diversity as tie-breaks.
    """
    cfg = cfg or ProductionPanelConfig()
    failures: list[str] = []
    eligible: list[ResultRecord] = []
    for r in pool:
        reason = _hard_gate_failure(r, cfg)
        if reason is None:
            eligible.append(r)
        else:
            failures.append(reason)

    eligible.sort(key=lambda r: (-production_quality(r), r.result_id))
    selected: list[ResultRecord] = []
    history: list[tuple[str, float, float]] = []
    pareto_audit: list[dict] = []
    selected_structure_bins: set[str] = set()

    while len(selected) < cfg.K and eligible:
        best: ResultRecord | None = None
        best_score = float("-inf")
        best_dweight = 0.0
        for cand in eligible:
            bins = production_bins(cand)
            struct_bin = bins["structure"]
            structural_new = struct_bin not in selected_structure_bins
            if (
                not structural_new
                and not cfg.allow_structural_duplicates_when_underfilled
            ):
                continue
            q = production_quality(cand)
            new_bins = _new_bin_count(cand, selected, cfg.bin_keys)
            dweight = 1.0 if structural_new else 0.25
            score = q * dweight + 0.03 * new_bins
            if score > best_score:
                best = cand
                best_score = score
                best_dweight = dweight
        if best is None:
            break
        selected.append(best)
        selected_structure_bins.add(production_bins(best)["structure"])
        q = production_quality(best)
        history.append((best.result_id, best_dweight, q))
        pareto_audit.append(
            {
                "step": len(selected),
                "candidate_id": best.result_id,
                "quality": q,
                "quality_margins": strict_margin_units(best),
                "dweight": best_dweight,
                "new_bins_covered": _new_bin_count(best, selected[:-1], cfg.bin_keys),
                "bins": production_bins(best),
                "method_family": best.method_family,
            }
        )
        eligible = [r for r in eligible if r.result_id != best.result_id]

    diversity_bins = {
        k: len({production_bins(s)[k] for s in selected if k in production_bins(s)})
        for k in cfg.bin_keys
    }
    return PanelSelection(
        panel_id=panel_id,
        K=cfg.K,
        selected_ids=[s.result_id for s in selected],
        pareto_audit=pareto_audit,
        diversity_bins=diversity_bins,
        hard_gate_failures=_summarize_failures(failures),
        calibration_ref=cfg.calibration_ref,
        panel_value=sum(q * w for (_, w, q) in history),
    )


def best_near_miss_backups(
    pool: list[ResultRecord],
    *,
    K: int = 4,
    require_structure_artifact: bool = True,
) -> list[str]:
    """Return best near-miss backup candidates for operator review.

    These are not counted as strict successes or panel value; they are a
    separate rescue/back-up list when the strict panel has fewer than K entries.
    """
    cands = [
        r
        for r in pool
        if r.exit_status == "ok"
        and is_near_miss(r.metrics, policy=record_policy(r))
        and r.bins.get("output_chain_identity") != "unresolved"
        and (not require_structure_artifact or _has_structure_artifact(r))
    ]
    cands.sort(key=lambda r: (-production_quality(r), r.result_id))
    out: list[str] = []
    seen_struct: set[str] = set()
    for r in cands:
        b = production_bins(r)["structure"]
        if b in seen_struct:
            continue
        seen_struct.add(b)
        out.append(r.result_id)
        if len(out) >= K:
            break
    return out
