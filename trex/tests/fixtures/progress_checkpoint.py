"""Fixtures and helpers that ``test_progress_checkpoint.py`` shares with other test modules."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock
from trex.execution.progress_checkpoint import ProgressCheckpointDependencies, build_cheap_checkpoint_evidence
from trex.schemas import ActionCandidate, EvidenceSummary


class FakeArchive:
    root = Path("/unused")

    def latest_evidence(self):
        return None

    def iter_records(self, record_type: type):
        if record_type in (ActionCandidate, EvidenceSummary):
            return iter(())
        raise AssertionError(f"unexpected archive record type: {record_type}")


def _dependencies(**overrides) -> ProgressCheckpointDependencies:
    values = {
        "score_conversion_feedback_inflight": MagicMock(return_value=False),
        "capture_current_work": MagicMock(return_value={}),
        "run_live_tick": MagicMock(return_value={"evidence": {}}),
        "charged_gpu_count": MagicMock(return_value=4.0),
        "build_cheap_evidence": build_cheap_checkpoint_evidence,
        "write_checkpoint": MagicMock(return_value=Path("checkpoint.json")),
    }
    values.update(overrides)
    return ProgressCheckpointDependencies(**values)
