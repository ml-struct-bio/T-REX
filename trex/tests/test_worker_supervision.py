"""Independent worker completion, timeout, and drain contracts."""
from __future__ import annotations
from trex.schemas import ActionCandidate
import subprocess
from pathlib import Path
from unittest.mock import MagicMock
import pytest
from trex.campaign.runtime import WorkerSlot
from trex.execution.worker_supervision import WorkerSupervisionDependencies, drain_worker_slots, supervise_worker_slots
from trex.schemas import ActionCandidate
from trex.execution.worker_supervision import _complexa_refinement_progress
from trex.tests.fixtures.fake_generator_plugin import fake_generator  # noqa: F401

from trex.tests.fixtures.worker_supervision import (  # noqa: F401
    _candidate,
    FakeProcess,
    _worker_slot,
    _dependencies,
)


def test_completed_worker_is_parsed_and_freed() -> None:
    parse_worker_output = MagicMock(return_value=2)
    worker_slot = _worker_slot('complexa_beam', FakeProcess(return_code=0))
    report = supervise_worker_slots([worker_slot], archive=object(), target=MagicMock(target_id='target-1'), auto_chain_sequence=[0], dependencies=_dependencies(parse_worker_output=parse_worker_output), clock=lambda : 3700.0)
    assert report.completed_workers == 1
    assert report.workers_with_new_results == 1
    assert report.archived_results == 2
    assert not worker_slot.busy
    assert parse_worker_output.call_args.kwargs['return_code'] == 0
    assert parse_worker_output.call_args.kwargs['elapsed_gpu_hours'] == pytest.approx(1.0)

def test_operator_shutdown_is_distinct_from_backend_timeout() -> None:
    observed = []

    def parse(slot, **kwargs):
        observed.append((slot.interruption_reason, kwargs['return_code']))
        return 0
    slot = _worker_slot('complexa_beam', FakeProcess(return_code=None, wait_times_out=True))
    report = drain_worker_slots([slot], grace_seconds_per_slot=1.0, archive=object(), target=MagicMock(target_id='target-1'), auto_chain_sequence=[0], dependencies=_dependencies(parse_worker_output=MagicMock(side_effect=parse)), clock=lambda : 200.0, operator_shutdown_reason='controller received signal 15')
    assert report.timed_out_workers == 1
    assert observed == [('controller received signal 15', -1)]
    assert not slot.busy

def test_parse_failure_is_recorded_and_does_not_hold_slot() -> None:
    parse_worker_output = MagicMock(side_effect=ValueError('malformed output'))
    record_parse_failure = MagicMock()
    worker_slot = _worker_slot('complexa_beam', FakeProcess(return_code=1))
    report = supervise_worker_slots([worker_slot], archive=object(), target=MagicMock(target_id='target-1'), auto_chain_sequence=[0], dependencies=_dependencies(parse_worker_output=parse_worker_output, record_parse_failure=record_parse_failure), clock=lambda : 200.0)
    assert report.completed_workers == 1
    assert report.parse_failures == 1
    assert not worker_slot.busy
    assert 'clean-completion' in record_parse_failure.call_args.args[2]

def test_running_fake_generator_is_incrementally_parsed_without_being_freed(fake_generator) -> None:
    parse_incremental = MagicMock(return_value=3)
    worker_slot = _worker_slot('fake_generator', FakeProcess(return_code=None))
    report = supervise_worker_slots([worker_slot], archive=object(), target=MagicMock(target_id='target-1'), auto_chain_sequence=[0], dependencies=_dependencies(parse_incremental=parse_incremental), clock=lambda : 200.0)
    assert report.incremental_results == 3
    assert report.timed_out_workers == 0
    assert worker_slot.busy
    parse_incremental.assert_called_once()

def test_hard_ceiling_stops_writer_before_final_salvage(monkeypatch) -> None:
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    call_order: list[str] = []
    parse_worker_output = MagicMock(side_effect=lambda *args, **kwargs: call_order.append('parse') or 1)
    terminate = MagicMock(side_effect=lambda process: call_order.append('terminate'))
    worker_slot = _worker_slot('complexa_beam', FakeProcess(return_code=None), launched_at=0.0)
    report = supervise_worker_slots([worker_slot], archive=object(), target=MagicMock(target_id='target-1'), auto_chain_sequence=[0], dependencies=_dependencies(parse_worker_output=parse_worker_output, terminate=terminate, hard_ceiling_seconds=100.0), clock=lambda : 200.0)
    assert report.timed_out_workers == 1
    assert report.archived_results == 1
    assert call_order == ['terminate', 'parse']
    assert not worker_slot.busy
    assert parse_worker_output.call_args.kwargs['return_code'] == -1

def test_complexa_refinement_progress_gets_bounded_extension(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv('TREX_COMPLEXA_REFINEMENT_EXTENSION', '1')
    worker_slot = _worker_slot('complexa_beam', FakeProcess(return_code=None), launched_at=0.0)
    worker_slot.out_dir = tmp_path
    (tmp_path / 'worker.log').write_text('INFO Refined sample 22/32 in 121.0s\nINFO Refined sample 23/32 in 120.5s\nINFO Sample 24/32 - Stage 4\n')
    assert _complexa_refinement_progress(tmp_path) == 23
    report = supervise_worker_slots([worker_slot], archive=object(), target=MagicMock(target_id='target-1'), auto_chain_sequence=[0], dependencies=_dependencies(hard_ceiling_seconds=5400.0), clock=lambda : 5401.0)
    assert report.timed_out_workers == 0
    assert worker_slot.busy
    assert worker_slot.prev_yield_n == 23
    assert worker_slot.last_yield_at == 5401.0

@pytest.mark.parametrize('refined,prev_yield_n,last_yield_at,now', [
    (23, 23, 5000.0, 6801.0),
    (31, 30, 10700.0, 10801.0),
], ids=['stops_after_progress_stalls', 'has_absolute_maximum'])
def test_complexa_refinement_extension_times_out(tmp_path: Path, refined, prev_yield_n, last_yield_at, now) -> None:
    terminate = MagicMock()
    worker_slot = _worker_slot('complexa_beam', FakeProcess(return_code=None), launched_at=0.0)
    worker_slot.out_dir = tmp_path
    (tmp_path / 'worker.log').write_text(f'INFO Refined sample {refined}/32 in 120.5s\n')
    worker_slot.prev_yield_n = prev_yield_n
    worker_slot.last_yield_at = last_yield_at
    report = supervise_worker_slots([worker_slot], archive=object(), target=MagicMock(target_id='target-1'), auto_chain_sequence=[0], dependencies=_dependencies(hard_ceiling_seconds=5400.0, terminate=terminate), clock=lambda : now)
    assert report.timed_out_workers == 1
    terminate.assert_called_once()

def test_drain_timeout_frees_slot_after_final_salvage(monkeypatch) -> None:
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    call_order: list[str] = []
    parse_worker_output = MagicMock(side_effect=lambda *args, **kwargs: call_order.append('parse') or 1)
    terminate = MagicMock(side_effect=lambda process: call_order.append('terminate'))
    worker_slot = _worker_slot('boltzgen', FakeProcess(return_code=None, wait_times_out=True), launched_at=0.0)
    report = drain_worker_slots([worker_slot], grace_seconds_per_slot=60.0, archive=object(), target=MagicMock(target_id='target-1'), auto_chain_sequence=[0], dependencies=_dependencies(parse_worker_output=parse_worker_output, terminate=terminate), clock=lambda : 3600.0)
    assert report.drained_workers == 1
    assert report.timed_out_workers == 1
    assert report.archived_results == 1
    assert call_order == ['terminate', 'parse']
    assert not worker_slot.busy
    assert parse_worker_output.call_args.kwargs['elapsed_gpu_hours'] == pytest.approx(1.0)
