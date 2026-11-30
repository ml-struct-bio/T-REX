"""Fixtures and helpers that ``test_execution_dispatch.py`` shares with other test modules."""
from __future__ import annotations

from trex.schemas import ActionCandidate
from trex.execution.dispatch import DispatchQueueDependencies
from trex.schemas import ActionCandidate


def _candidate(candidate_id: str='candidate-1') -> ActionCandidate:
    return ActionCandidate(candidate_id=candidate_id, parent_result_id=None, method_family='complexa_beam', config_delta={}, hypothesis_refs=[])


def _dependencies() -> DispatchQueueDependencies:
    return DispatchQueueDependencies(prioritize_pending_queue=lambda archive, pending, candidates: None, high_cost_defer_reason=lambda slots, candidate, archive: None, latest_launch_decision=lambda archive, candidate_id: None, dispatch_record_metadata=lambda **kwargs: {}, short_id=lambda value: value[:10], process_start_ticks=lambda process_id: 123 if process_id else None)
