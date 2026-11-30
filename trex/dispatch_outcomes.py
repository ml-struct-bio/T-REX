"""Interpret current immutable dispatch events and exact launch links."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

from .schemas import launch_mode, launch_status_is_selected


def _record_value(record: object, field_name: str) -> Any:
    if isinstance(record, Mapping):
        return record.get(field_name)
    return getattr(record, field_name, None)


def dispatch_recorded_reason(record: object) -> Any:
    """Read the actual dispatch event's system_reason."""
    return _record_value(record, "system_reason")


def is_dispatch_deferred(record: object) -> bool:
    """Temporary execution deferral is an explicit dispatch status."""
    return _record_value(record, "status") == "dispatch_deferred"


def classify_dispatch_outcome(record: object) -> str:
    """Return an interpreted outcome without changing the archived row."""
    if is_dispatch_deferred(record):
        return "dispatch_deferred"
    status = str(_record_value(record, "status") or "<missing>")
    if status != "dispatch_failed":
        return status

    dispatch_id = str(_record_value(record, "dispatch_id") or "")
    why = str(dispatch_recorded_reason(record) or "")
    if (
        dispatch_id.startswith("stale_prefetch_")
        or why.startswith("stale scientific prefetch")
        or "cancelled deterministic diagnostic score-conversion reserve before dispatch"
        in why
    ):
        return "cancelled_before_start"
    return status


def count_dispatch_outcomes(records: Iterable[object]) -> dict[str, int]:
    """Count derived outcomes using deterministic key order."""
    counts = Counter(classify_dispatch_outcome(record) for record in records)
    return dict(sorted(counts.items()))


def unambiguous_launch_index(launches: Iterable[object]) -> dict[str, Any]:
    """Index recorded source IDs; duplicates remain unresolved, never latest-wins."""
    index: dict[str, Any] = {}
    for launch in launches:
        launch_id = _record_value(launch, "launch_id")
        if isinstance(launch_id, str) and launch_id:
            index[launch_id] = None if launch_id in index else launch
    return index


def resolve_dispatch_launch(dispatch: object, index: Mapping[str, Any]) -> Any:
    """Resolve only an explicit unique selected launch for the same candidate."""
    launch_id = _record_value(dispatch, "launch_id")
    candidate_id = _record_value(dispatch, "candidate_id")
    if not isinstance(launch_id, str) or not launch_id or not isinstance(candidate_id, str) or not candidate_id:
        return None
    launch = index.get(launch_id)
    if (launch is None or _record_value(launch, "candidate_id") != candidate_id
            or not launch_status_is_selected(_record_value(launch, "status"))):
        return None
    return launch


def dispatch_mode(dispatch: object, index: Mapping[str, Any]) -> str | None:
    """Read the confirmed selection mode from the resolved launch; raw hints are not a source."""
    try:
        mode = launch_mode(resolve_dispatch_launch(dispatch, index))
    except (TypeError, ValueError, AttributeError):
        return None
    return mode if isinstance(mode, str) and mode else None


__all__ = ["dispatch_recorded_reason", "is_dispatch_deferred", "classify_dispatch_outcome", "count_dispatch_outcomes",
           "unambiguous_launch_index", "resolve_dispatch_launch", "dispatch_mode"]
