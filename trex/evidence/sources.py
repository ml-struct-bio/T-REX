"""One invocation's source lookups, shared by the three route-summary builders.

This is transient lookup state, not an archive record. It references the fixed
input records; no measurements, selection policies or cross-tick state live here.
"""
from __future__ import annotations

from ..schemas import ActionCandidate, ResultRecord
from .attribution import (
    resolve_generating_record,
    _lineage_parent_records,
    _score_conversion_lineage_records,
)


class RouteSources:
    def __init__(self, results: list[ResultRecord], spawning_actions: dict[str, ActionCandidate],
                 *, by_result_id: dict[str, ResultRecord] | None = None):
        self.by_result_id = by_result_id if by_result_id is not None else {r.result_id: r for r in results}
        self.spawning_actions = spawning_actions
        # Record object identity keeps distinct revisions with equal local IDs apart.
        self._generating: dict[int, ResultRecord] = {}
        self._identities: dict[int, dict] = {}
        # Lineage caches are keyed by local ID, as the route-summary builders expect.
        self._lineages: dict[str, tuple[ResultRecord, ...]] = {}
        self._score_lineages: dict[str, tuple[ResultRecord, ...]] = {}

    def generating(self, record: ResultRecord) -> ResultRecord:
        key = id(record)
        if key not in self._generating:
            self._generating[key] = resolve_generating_record(
                record, by_result_id=self.by_result_id, spawning_actions=self.spawning_actions)
        return self._generating[key]

    def identity(self, record: ResultRecord) -> dict:
        from .route_identity import _route_identity_for_record
        key = id(record)
        if key not in self._identities:
            self._identities[key] = _route_identity_for_record(
                record, by_result_id=self.by_result_id, spawning_actions=self.spawning_actions,
                sources=self)
        return self._identities[key]

    def lineage(self, record: ResultRecord) -> tuple[ResultRecord, ...]:
        key = record.result_id
        if key not in self._lineages:
            self._lineages[key] = tuple(_lineage_parent_records(
                record, by_result_id=self.by_result_id, spawning_actions=self.spawning_actions))
        return self._lineages[key]

    def score_lineage(self, record: ResultRecord) -> tuple[ResultRecord, ...]:
        key = record.result_id
        if key not in self._score_lineages:
            self._score_lineages[key] = tuple(_score_conversion_lineage_records(
                record, by_result_id=self.by_result_id, spawning_actions=self.spawning_actions))
        return self._score_lineages[key]
