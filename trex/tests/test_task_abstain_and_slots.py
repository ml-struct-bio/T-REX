"""A one-tick abstention is not an irreversible campaign stop."""

from dataclasses import replace

import pytest

from trex.tasks.runtime import effective_pending_limit, evaluation_queue, ledger, snapshot, stop_requested
from trex.tests.fixtures.task_stop import record_stop
from trex.tests.fixtures.task_runtime import live_fixture


def test_worker_reservation_is_capped_by_real_worker_gpus(tmp_path, monkeypatch):
    control, archive, _, _, _ = live_fixture(tmp_path, monkeypatch)
    monkeypatch.setenv("TREX_WORKER_GPUS", "1,2,3")
    assert effective_pending_limit(replace(control, max_pending=4)) == 3
    monkeypatch.setenv("TREX_WORKER_GPUS", "1,1")
    with pytest.raises(ValueError, match="distinct"):
        effective_pending_limit(control)


def test_legacy_abstain_stop_marker_does_not_poison_resume(tmp_path, monkeypatch):
    control, archive, _, _, _ = live_fixture(tmp_path, monkeypatch)
    state, _ = snapshot(archive, control)
    record_stop(archive, state.snapshot_id, "Supervisor abstained")
    assert not stop_requested(archive, control)
    record_stop(archive, state.snapshot_id, "Operator requested stop")
    assert stop_requested(archive, control)


def test_waiting_evaluation_reserves_a_worker_slot(tmp_path, monkeypatch):
    control, archive, _, _, _ = live_fixture(tmp_path, monkeypatch)
    state, _ = snapshot(archive, control)
    budget = ledger(archive, control)
    budget["rows"] = {"generation": {"status": "started", "family": "complexa_beam"}}
    budget["pending"] = 1
    queue = evaluation_queue(archive, control, state, budget)
    assert queue["unevaluated_candidates"] == 1
    assert queue["generation_paused"]
    assert "evaluation_slot_reservation" in queue["pause_reasons"]
