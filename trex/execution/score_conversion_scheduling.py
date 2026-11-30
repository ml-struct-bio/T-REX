"""Decide whether a generated result still needs canonical AF2 score conversion.

Scientific signal functions live in :mod:`trex.score_conversion`.  This module
does not build candidates, write to the archive or launch workers.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Protocol

from ..backend_extensions import get_backend_adapter
from ..capability_registry import Capability, CapabilityRegistry, default_registry
from ..refilter_roles import CANONICAL_SCORE_CONVERSION
from ..schemas import ResultRecord


DIRECT_COMPLEXA_METHOD_FAMILIES = frozenset(
    {
        "complexa_beam",
        "complexa_best_of_n",
        "complexa_fk_steering",
        "complexa_mcts",
    }
)


class CapabilityLookup(Protocol):
    """Small registry surface required by the scheduling boundary."""

    def get(self, family: str) -> Capability | None: ...


@lru_cache(maxsize=1)
def _default_capability_registry() -> CapabilityRegistry:
    """Construct the default lookup once for repeated eligibility checks."""

    return default_registry()


def canonical_strict_metrics_present(result_record: ResultRecord) -> bool:
    """Return whether all official AF2 strict-score axes are numeric."""

    metrics = result_record.metrics or {}
    return all(
        isinstance(metrics.get(metric_name), (int, float))
        for metric_name in ("pLDDT", "iPAE", "binder_scRMSD")
    )


def is_canonical_score_conversion_result(result_record: ResultRecord) -> bool:
    """Return whether a result already came from canonical score conversion."""

    bins = result_record.bins or {}
    return (
        result_record.method_family == "structure_refilter"
        and bins.get("refilter_role") == CANONICAL_SCORE_CONVERSION
        and bool(bins.get("refilter_source"))
    )


def result_requires_score_conversion(
    source_method_family: str,
    result_record: ResultRecord,
    *,
    capability_registry: CapabilityLookup | None = None,
) -> bool:
    """Return whether a generated structure still needs official AF2 scoring."""

    if result_record.exit_status != "ok":
        return False
    if is_canonical_score_conversion_result(result_record):
        return False
    if source_method_family == "structure_refilter":
        return False

    artifacts = result_record.artifacts or {}
    if not (
        artifacts.get("pdb_path")
        or artifacts.get("cif_path")
    ):
        return False
    if source_method_family in DIRECT_COMPLEXA_METHOD_FAMILIES:
        return not canonical_strict_metrics_present(result_record)

    registry = capability_registry or _default_capability_registry()
    source_capability = registry.get(source_method_family)
    if source_capability is not None and source_capability.role == "refilter":
        return False  # Advisory evaluation cannot recursively start canonical jobs.
    if source_capability is not None and source_capability.outputs_diagnostic_only:
        return True

    backend_adapter = get_backend_adapter(source_method_family)
    return bool(
        backend_adapter is not None
        and backend_adapter.capability.outputs_diagnostic_only
        and backend_adapter.capability.role != "refilter"
    )
