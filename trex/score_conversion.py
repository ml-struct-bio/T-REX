"""Shared guards for canonical score-conversion candidates."""

from __future__ import annotations

from typing import Any

from .evaluation_policy import record_policy
from .success_criteria import passes_strict_thresholds


def _metric_float(record: Any, key: str) -> float | None:
    try:
        value = (getattr(record, "metrics", None) or {}).get(key)
        if value is None:
            return None
        out = float(value)
        return out if out == out and out not in (float("inf"), float("-inf")) else None
    except (TypeError, ValueError):
        return None


def _bin_float(record: Any, key: str) -> float | None:
    try:
        value = (getattr(record, "bins", None) or {}).get(key)
        if value is None:
            return None
        out = float(value)
        return out if out == out and out not in (float("inf"), float("-inf")) else None
    except (TypeError, ValueError):
        return None


def _native_passes_run_strict(record: Any, plddt_key: str, ipae_key: str, rmsd_key: str) -> bool:
    """Native values against the run's strict thresholds (the policy the
    row is bound to; the packaged baseline when it is not), not restated literals."""
    plddt, ipae, rmsd = (_metric_float(record, key) for key in (plddt_key, ipae_key, rmsd_key))
    return (plddt is not None and ipae is not None and rmsd is not None
            and passes_strict_thresholds(pLDDT=plddt, iPAE=ipae, binder_scRMSD=rmsd, policy=record_policy(record)))


def complexa_native_strict_like(record: Any) -> bool:
    """Native Complexa signal worth official canonical AF2 scoring."""
    return _native_passes_run_strict(record, "complexa_native_pLDDT", "complexa_native_iPAE",
                                     "complexa_native_binder_scRMSD")


def proteinmpnn_proxy_promising(record: Any) -> bool:
    """ProteinMPNN-native proxy signal for prioritizing official AF2 scoring."""
    global_score = _bin_float(record, "mpnn_global_score")
    local_score = _bin_float(record, "mpnn_score")
    seq_recovery = _bin_float(record, "mpnn_seq_recovery")
    score_ok = (
        (global_score is not None and global_score <= 1.20)
        or (local_score is not None and local_score <= 1.20)
    )
    recovery_ok = seq_recovery is None or 0.15 <= seq_recovery <= 0.85
    return bool(score_ok and recovery_ok)


def native_strict_like_pending_score_conversion(record: Any) -> bool:
    """Native/reward-gate near-official pass that still needs canonical scoring."""
    family = str(getattr(record, "method_family", "") or "")
    if family.startswith("complexa_"):
        return complexa_native_strict_like(record)
    return False


def proxy_promising_pending_score_conversion(record: Any) -> bool:
    """Weaker native-model signal used for queue ordering, not strict credit."""
    family = str(getattr(record, "method_family", "") or "")
    from .backend_extensions import is_design_redesign
    if is_design_redesign(family):
        return proteinmpnn_proxy_promising(record)
    return False


def high_value_pending_score_conversion(record: Any) -> bool:
    """Return True for unscored artifacts that should protect awaiting status."""
    return native_strict_like_pending_score_conversion(record) or proxy_promising_pending_score_conversion(record)


def pending_score_conversion_parents(
    results: list[Any], spawning_actions: dict[str, Any],
) -> dict[str, bool]:
    """Transient result-ID -> promising flag for candidates without a returned canonical result.

    A returned attempt, including failure/incomplete metrics, removes its exact
    immediate parent from this pool. This is not success, registered queue state,
    a retry request or launch authority. Use the existing role/explicit-parent
    resolver; never match a family, timestamp or candidate-name prefix.
    """
    from .capability_registry import default_registry
    from .evidence.attribution import _refilter_role_for_record, _score_conversion_parent_record
    from .output_identity import structure_file
    from .refilter_roles import CANONICAL_SCORE_CONVERSION

    by_id = {record.result_id: record for record in results}
    returned: set[str] = set()
    for record in results:
        if (record.method_family == "structure_refilter"
                and _refilter_role_for_record(record, spawning_actions=spawning_actions)
                == CANONICAL_SCORE_CONVERSION):
            parent = _score_conversion_parent_record(
                record, by_result_id=by_id, spawning_actions=spawning_actions)
            if parent is not None:
                returned.add(parent.result_id)
    registry = default_registry()
    pending: dict[str, bool] = {}
    for record in results:
        capability = registry.get(record.method_family)
        if (record.exit_status != "ok" or record.result_id in returned
                or "inline_evaluation_status" in (record.bins or {})  # judged inline; never converted
                or (capability is not None and capability.role == "refilter")):
            continue
        axes = record.metrics or {}
        needs_scoring = (capability is not None and capability.outputs_diagnostic_only) or (
            str(record.method_family).startswith("complexa_")
            and not all(isinstance(axes.get(key), (int, float))
                        for key in ("pLDDT", "iPAE", "binder_scRMSD")))
        if needs_scoring and structure_file(record.artifacts or {}) is not None:
            pending[record.result_id] = high_value_pending_score_conversion(record)
    return pending
