"""Fixtures and helpers that ``test_worker_supervision.py`` shares with other test modules."""
from __future__ import annotations

from trex.schemas import ActionCandidate
import subprocess
from pathlib import Path
from unittest.mock import MagicMock
from trex.campaign.runtime import WorkerSlot
from trex.execution.worker_supervision import WorkerSupervisionDependencies
from trex.schemas import ActionCandidate


def _candidate(method_family: str) -> ActionCandidate:
    return ActionCandidate(candidate_id=f'candidate-{method_family}', parent_result_id=None, method_family=method_family, config_delta={}, hypothesis_refs=[])


class FakeProcess:

    def __init__(self, *, return_code: int | None, wait_times_out: bool=False) -> None:
        self.returncode = return_code
        self.wait_times_out = wait_times_out

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float) -> int:
        if self.wait_times_out:
            raise subprocess.TimeoutExpired('worker', timeout)
        return int(self.returncode or 0)


def _worker_slot(method_family: str, process: FakeProcess, *, launched_at: float=100.0) -> WorkerSlot:
    worker_slot = WorkerSlot(slot_id=0, gpu_id='1')
    worker_slot.proc = process
    worker_slot.cand = _candidate(method_family)
    worker_slot.out_dir = Path('/tmp/worker-output')
    worker_slot.launched_at = launched_at
    return worker_slot


def _dependencies(*, parse_worker_output: MagicMock | None=None, record_parse_failure: MagicMock | None=None, parse_incremental: MagicMock | None=None, terminate: MagicMock | None=None, hard_ceiling_seconds: float=10000.0) -> WorkerSupervisionDependencies:
    return WorkerSupervisionDependencies(parse_worker_output=parse_worker_output or MagicMock(return_value=0), record_parse_failure=record_parse_failure or MagicMock(), parse_incremental_output=parse_incremental or MagicMock(return_value=0), resolve_hard_ceiling_seconds=lambda method_family: hard_ceiling_seconds, terminate_worker_process=terminate or MagicMock())
