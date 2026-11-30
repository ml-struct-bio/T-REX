"""Independent contracts for the worker dispatch state machine."""
from __future__ import annotations
from trex.schemas import ActionCandidate
from pathlib import Path
from trex.campaign.runtime import WorkerSlot
from trex.execution.dispatch import DispatchQueueDependencies, MAX_DISPATCH_RETRIES, PermanentDispatchSkip, dispatch_pending_to_free_slots
from trex.schemas import ActionCandidate

from trex.tests.fixtures.execution_dispatch import _candidate, _dependencies  # noqa: F401


def test_dispatch_api_is_exported_from_execution_package() -> None:
    assert MAX_DISPATCH_RETRIES == 3
    assert issubclass(PermanentDispatchSkip, RuntimeError)
    assert callable(dispatch_pending_to_free_slots)

def test_audit_failure_does_not_lose_a_running_worker(tmp_path: Path) -> None:
    """Process metadata is best-effort after the worker has already started."""

    class ProcessWithUnreadablePid:

        @property
        def pid(self) -> int:
            raise OSError('process metadata temporarily unavailable')

        def poll(self) -> None:
            return None

    class Archive:

        def append(self, record: object) -> None:
            raise AssertionError('unreachable when record construction fails')
    candidate = _candidate()
    worker_slot = WorkerSlot(slot_id=0, gpu_id='1')
    started = dispatch_pending_to_free_slots(worker_slots=[worker_slot], pending_candidate_ids=[candidate.candidate_id], candidates_by_id={candidate.candidate_id: candidate}, archive=Archive(), target=None, target_pdb=None, archive_root=tmp_path, round_id=1, dispatch_candidate=lambda candidate, **kwargs: (ProcessWithUnreadablePid(), tmp_path / 'worker-output', '', ''), dependencies=_dependencies())
    assert started == 1
    assert worker_slot.busy
    assert worker_slot.cand is candidate
