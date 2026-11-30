"""A due review is not lost, and both kill paths record one lease reason.

CPU-only. Review timing, leases and caps stay the LLM's (control_actions contract); these tests
check only the controller's bookkeeping.
"""
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from trex import controller
from trex.execution import campaign_runtime
from trex.execution.worker_supervision import supervise_worker_slots
from trex.tests.fixtures.tranche_loop_async import VALID, harness  # noqa: F401 - pytest fixture
from trex.tests.fixtures.worker_supervision import FakeProcess, _dependencies, _worker_slot


def _due_review(monkeypatch, harness):
    ticks = []
    monkeypatch.setattr(controller, "run_live_tick", lambda _a, _t, *, tick_id, **kwargs: ticks.append(
        (tick_id, kwargs.get("review_batch_ids"), kwargs.get("control_review_only", False))) or VALID)
    monkeypatch.setattr(campaign_runtime, "review_schedule",
                        lambda adapter, pool: {"due": ["g"], "unchanged": [], "signatures": {"g": "sig"}})
    monkeypatch.setattr(controller, "_fold_review_into_planning", lambda **kwargs: True)
    harness.release.set()
    return harness.make("sync"), ticks


def test_a_folded_review_runs_on_its_own_when_planning_does_not_start(harness, monkeypatch):
    loop, ticks = _due_review(monkeypatch, harness)
    loop.retry_planning_at = time.time() + 60.0  # e.g. the transport-failure wait
    loop._decide(0.5)
    assert ticks == [("tick001_control", ("g",), True)]  # the due review is not lost


def test_a_folded_review_is_not_run_twice_when_planning_starts(harness, monkeypatch):
    loop, ticks = _due_review(monkeypatch, harness)
    loop._decide(0.5)
    assert ticks == [("tick001", ("g",), False)]


def _lease_slot(delta, launched_at=0.0):
    slot = _worker_slot("complexa_beam", FakeProcess(return_code=None), launched_at=launched_at)
    slot.cand = SimpleNamespace(**{**slot.cand.__dict__, "config_delta": delta})
    return slot


def _tranches(lease=None):
    return SimpleNamespace(config={"canonical_evaluation_attempt_cap_s": 100.0},
                           ledger=SimpleNamespace(lease=lambda candidate_id: dict(lease)),
                           observation_cap_s=lambda candidate: 100.0)


def test_a_supervision_lease_kill_records_the_lease_reason(monkeypatch):
    from trex.execution.resource_watch import RESOURCE_LEASE_EXPIRED
    slot = _lease_slot({"tranche_obligation_id": "o1"})
    archive = SimpleNamespace(_sequence_tranche_controller=_tranches())
    terminate, seen = MagicMock(), []
    parse = MagicMock(side_effect=lambda worker, **kwargs: seen.append(worker.interruption_reason) or 0)
    report = supervise_worker_slots([slot], archive=archive, target=MagicMock(target_id="t"),
                                    auto_chain_sequence=[0], clock=lambda: 200.0,
                                    dependencies=_dependencies(parse_worker_output=parse, terminate=terminate))
    assert report.timed_out_workers == 1 and terminate.called
    # The lease reason reaches the final parse, so the attempt reads as a lease expiry, not a process failure.
    assert len(seen) == 1 and seen[0].startswith(RESOURCE_LEASE_EXPIRED + ":")


def test_both_kill_paths_use_one_deadline_and_one_reason(monkeypatch):
    from trex.execution import resource_watch, worker_supervision
    lease = {"cap_gpu_h": 1.0, "lease_expires_at": 1000.0, "stop_requested": False}
    adapter = _tranches(lease)
    slot = _lease_slot({})
    assert resource_watch.lease_bounds(adapter, slot) == (3600.0, 1000.0, False)
    reason, cap_s = worker_supervision._lease_timeout_reason(slot, adapter, observed_at=999.0,
                                                             campaign_deadline=None)
    assert (reason, cap_s) == (resource_watch.RESOURCE_LEASE_EXPIRED, 3600.0)
    stopped = _tranches({**lease, "stop_requested": True})
    reason, _ = worker_supervision._lease_timeout_reason(_lease_slot({}), stopped, observed_at=0.0,
                                                         campaign_deadline=None)
    assert reason == resource_watch.SCIENTIFIC_STOP
