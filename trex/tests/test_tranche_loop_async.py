"""The tranche loop keeps working while an LLM decision is in flight.

The collaborators of ``controller._TrancheLoop`` are replaced by small fakes; the
archive is real. The decision call blocks on an event so the test controls when
it finishes.
"""
import json
import threading
import time
from types import SimpleNamespace

import pytest

from trex import controller
from trex.archive import Archive
from trex.campaign.runtime import ControllerLoopConfig
from trex.campaign.runtime.worker import WorkerSlot
from trex.execution.progress_checkpoint import ProgressCheckpointResult
from trex.schemas import LaunchDecision

from trex.tests.fixtures.tranche_loop_async import (  # noqa: F401
    VALID,
    _Ledger,
    _Tranches,
    _Budget,
    harness,
    _finish,
    _Running,
    _occupy,
    _Finished,
)


def test_async_decision_runs_in_a_thread_while_the_loop_keeps_reaping(harness):
    loop = harness.make("async")
    assert loop._iteration() is None
    assert loop.runner.busy and loop.round_id == 1
    reaped, replays = harness.calls["reaped"], harness.calls["replays"]
    for _ in range(3):  # the decision is still blocked: reaping and dispatch continue
        assert loop._iteration() is None
    assert harness.calls["reaped"] == reaped + 3
    # Outbox replay waits for the decision: its LaunchDecision rows follow its ledger commit.
    assert harness.calls["replays"] == replays
    assert loop.round_id == 1, "no second decision starts while one is in flight"
    harness.release.set()
    _finish(loop)
    loop._iteration()
    # The fake dispatch leaves both workers free, so the next tick may already start.
    assert harness.calls["decision_threads"][0] == "decision:tick001"
    assert "cand:tick001" in loop.pending
    assert ["cand:tick001"] in harness.calls["dispatched"]


def test_sync_mode_blocks_and_queues_the_launch_in_the_same_iteration(harness):
    harness.release.set()
    loop = harness.make("sync")
    loop._iteration()
    assert harness.calls["decision_threads"] == [threading.main_thread().name]
    assert loop.pending == ["cand:tick001"] and not loop.runner.busy


def test_valid_zero_approval_holds_and_transport_failure_retries_sooner(harness):
    harness.release.set()
    harness.calls["outcome"] = "nothing"
    loop = harness.make("sync")
    loop._iteration()
    assert loop.planning_hold is not None and loop.retry_planning_at == 0.
    loop._iteration()
    assert loop.round_id == 1, "the hold applies while the planning signature is unchanged"

    # A transport failure (no output; parse status call_error) keeps the 60 s wait.
    harness.calls["summary"] = {**VALID, "supervisor": {"valid": False},
                                "fallback_reason": "call_error:ConnectionError:fixture"}
    loop = harness.make("sync")
    before = time.time()
    loop._iteration()
    assert loop.planning_hold is None
    assert before + controller.DECISION_RETRY_S - 1 <= loop.retry_planning_at <= time.time() + controller.DECISION_RETRY_S
    loop._iteration()
    assert loop.round_id == 1, "no new planning tick during the transport-failure wait"
    assert controller._zero_approval_hold_applies(VALID)
    assert not controller._zero_approval_hold_applies({**VALID, "candidates": {"n_total": 0}})


@pytest.mark.parametrize("summary", [
    {**VALID, "planner": {"valid": False, "n_cards": 0, "fail_reason": "parse_fail"}},
    {**VALID, "candidates": {"n_total": 0}},  # every card rejected
])
def test_invalid_model_output_replans_at_the_next_poll(harness, summary):
    """An invalid model output re-plans at the next poll, no wait."""
    harness.release.set()
    harness.calls["outcome"], harness.calls["summary"] = "nothing", summary
    loop = harness.make("sync")
    loop._iteration()
    assert loop.planning_hold is None and loop.retry_planning_at <= time.time()
    loop._iteration()
    assert loop.round_id == 2, "the next poll starts a new planning tick"


def test_transport_failure_is_read_from_the_role_parse_status():
    from trex.controller import _decision_transport_failed as failed
    assert failed({**VALID, "planner": {"valid": False, "fail_reason": "call_error:TimeoutError:x"}})
    assert failed({**VALID, "supervisor": {"valid": False}, "fallback_reason": "call_error:OSError:x"})
    assert not failed({**VALID, "supervisor": {"valid": False}, "fallback_reason": "planner_invalid"})
    assert not failed({**VALID, "planner": {"valid": False, "fail_reason": "schema_fail:card[0]:x"}})
    assert not failed(VALID)


def test_decision_exception_is_recorded_and_planning_retries_after_the_delay(harness):
    harness.release.set()
    harness.calls["outcome"] = "raise"
    loop = harness.make("async")
    loop._iteration()
    _finish(loop)
    loop._iteration()
    rows = [json.loads(line) for line in (harness.root / "controller_errors.jsonl").read_text().splitlines()]
    assert [(r["tick_id"], r["phase"], r["error_type"]) for r in rows] == [("tick001", "live_tick", "RuntimeError")]
    assert loop.retry_planning_at > time.time() + controller.DECISION_RETRY_S - 5
    assert not loop.runner.busy and loop.round_id == 1


def test_launches_recorded_before_a_planning_tick_raised_join_pending(harness, monkeypatch):
    """The tick's recorded launches are queued as on success, not left for a restart."""
    def tick(archive_, target, *, tick_id, **kwargs):
        archive_.append(LaunchDecision(launch_id=f"L:{tick_id}", tick_id=tick_id, candidate_id=f"cand:{tick_id}",
                                       status='selected', mode=None, system_reason="fixture"))
        raise RuntimeError("fixture: failed after recording its launch")

    monkeypatch.setattr(controller, "run_live_tick", tick)
    loop = harness.make("sync")
    loop._iteration()
    assert loop.pending == ["cand:tick001"] and loop.consecutive_tick_errors == 1
    assert ["cand:tick001"] in harness.calls["dispatched"]
    assert loop.retry_planning_at > time.time() + controller.DECISION_RETRY_S - 5


def test_persistent_planning_tick_errors_keep_the_campaign_running(harness):
    """MAX_CONSECUTIVE_LOOP_ERRORS consecutive planning-tick exceptions record a planning fault, not an
    LLM outage: approved work keeps dispatching, planning is retried with a doubling delay, and a
    returned tick clears the fault. A returned tick also resets the count."""
    harness.release.set()
    loop = harness.make("sync")

    def ticks(outcome, n):
        harness.calls["outcome"] = outcome
        for _ in range(n):
            loop.retry_planning_at, loop.planning_hold = 0., None
            assert loop._iteration() is None

    limit = controller.MAX_CONSECUTIVE_LOOP_ERRORS
    ticks("raise", limit - 1)
    ticks("nothing", 1)
    assert loop.consecutive_tick_errors == 0
    ticks("raise", limit - 1)
    assert loop.planning_fault is None and loop.round_id == 2 * limit - 1
    ticks("raise", 1)
    assert loop.llm_stop is None
    assert loop.planning_fault.startswith(f"planning_tick_errors: {limit} consecutive planning-tick exceptions; "
                                          "last RuntimeError")
    fault = json.loads((harness.root / "planning_fault.json").read_text())
    assert fault["status"] == "planning_retrying" and fault["reason"] == loop.planning_fault
    assert not (harness.root / "context_integrity_stop.json").exists()
    assert loop.retry_planning_at > time.time() + 2 * controller.DECISION_RETRY_S - 5, "doubling delay"
    # Approved work still dispatches while planning waits for its retry.
    loop.pending.append("cand:approved")
    assert loop._iteration() is None and loop.round_id == 2 * limit, "no planning before the retry time"
    assert any("cand:approved" in batch for batch in harness.calls["dispatched"])
    loop.pending.clear()
    ticks("nothing", 1)
    assert loop.planning_fault is None and loop.consecutive_tick_errors == 0


def test_iteration_errors_are_recorded_and_bounded(harness, monkeypatch):
    harness.release.set()
    monkeypatch.setattr(controller, "MAX_CONSECUTIVE_LOOP_ERRORS", 3)
    loop = harness.make("sync", iterations=2)
    loop.tranches.maintain_error = OSError("fixture: stale NFS handle")
    loop.run()  # two failed iterations are absorbed; the bounded loop then ends
    rows = (harness.root / "controller_errors.jsonl").read_text().splitlines()
    assert len(rows) == 2 and all(json.loads(r)["phase"] == "loop_iteration" for r in rows)
    loop = harness.make("sync", iterations=10)
    loop.tranches.maintain_error = OSError("fixture: stale NFS handle")
    with pytest.raises(OSError):
        loop.run()
    assert loop.consecutive_errors == 3


def test_idle_backfill_needs_a_free_worker_and_an_empty_queue(harness, monkeypatch):
    """After planning had its turn, free workers with nothing queued start backfill L."""
    harness.release.set()
    harness.calls["outcome"] = "nothing"
    loop = harness.make("sync")
    loop._iteration()
    assert loop.tranches.backfills == [2], "both workers free and nothing queued"
    loop.pending.append("cand:approved")  # the fake dispatch leaves it queued
    loop._iteration()
    assert loop.tranches.backfills == [2], "queued work goes first"
    loop.pending.clear()
    _occupy(loop.pool[0], "cand:running")
    loop._iteration()
    assert loop.tranches.backfills == [2, 1], "one backfill per free worker"
    _occupy(loop.pool[1], "cand:running2")
    loop._iteration()
    assert loop.tranches.backfills == [2, 1], "no free worker"
    loop.pool[1].free()
    monkeypatch.setattr(_Budget, "exhausted", lambda self: True)
    loop._iteration()
    assert loop.tranches.backfills == [2, 1], "provider authority exhausted: the campaign drains"
    monkeypatch.setattr(_Budget, "exhausted", lambda self: False)
    loop.llm_stop = "fixture outage"
    loop._iteration()
    assert loop.tranches.backfills == [2, 1], "LLM outage: only admitted L drains"
    loop.llm_stop, loop.tranches.adaptive = None, False
    loop._iteration()
    assert loop.tranches.backfills == [2, 1], "fixed qualification never backfills"


def test_admitted_backfill_is_queued_and_dispatched_in_the_same_iteration(harness):
    harness.release.set()
    harness.calls["outcome"] = "nothing"
    loop = harness.make("sync")
    loop.tranches.backfill_admits = [{"obligation_ids": ["b1"]}, {"obligation_ids": ["b2"]}]
    loop._iteration()
    assert loop.tranches.backfills == [2]
    assert harness.calls["dispatched"][-1] == ["tranche_L_b1_a1", "tranche_L_b2_a1"]


def test_backfill_workers_count_as_free_for_planning(harness):
    """A running backfill L never lowers the slots a planning tick may fill."""
    harness.release.set()
    loop = harness.make("sync")
    _occupy(loop.pool[0], "tranche_L_ordinary_a1", tranche_obligation_id="ordinary")
    loop._iteration()
    loop = harness.make("sync")
    _occupy(loop.pool[0], "tranche_L_backfill_a1", tranche_obligation_id="backfill")
    loop.tranches.backfill_running = {"backfill"}
    loop._iteration()
    assert harness.calls["slots"] == [1, 2]


@pytest.mark.parametrize("outage", [False, True])
def test_finished_worker_takes_queued_work_before_its_output_is_parsed(harness, monkeypatch, outage):
    """The freed slot is dispatched before the parse; each output is parsed once."""
    from trex.execution import worker_supervision
    events = []

    def parse(slot, **kwargs):
        events.append(("parse", slot.cand.candidate_id, slot.out_dir, [s.cand and s.cand.candidate_id for s in loop.pool]))
        return 1

    def dispatch(pool, queue, *args, **kwargs):
        events.append(("dispatch", list(queue), sum(not s.busy for s in pool)))
        for slot in pool:
            if not slot.busy and queue:
                _occupy(slot, queue.pop(0))
        return 0

    monkeypatch.setattr(controller, "supervise_worker_slots", worker_supervision.supervise_worker_slots)
    monkeypatch.setattr(controller, "_dispatch_pending_to_free_slots", dispatch)
    harness.release.set()
    harness.calls["outcome"] = "nothing"
    loop = harness.make("sync")
    loop.worker_supervision = worker_supervision.WorkerSupervisionDependencies(
        parse_worker_output=parse, record_parse_failure=lambda *a, **k: None,
        parse_incremental_output=lambda *a, **k: 0,
        resolve_hard_ceiling_seconds=lambda family: 1e9, terminate_worker_process=lambda proc: None)
    for n, slot in enumerate(loop.pool):
        _occupy(slot, f"worker:done{n}")
        slot.proc, slot.out_dir = _Finished(), harness.root / f"out{n}"
    loop.pending[:] = ["tranche_L_x_a1", "cand:launch"]
    loop.llm_stop = "fixture outage" if outage else None
    loop._iteration()
    # Admitted L first, then (no LLM outage) the rest of the queue: both before any parse.
    dispatched = [("dispatch", ["tranche_L_x_a1"], 2)] + ([] if outage else [("dispatch", ["cand:launch"], 1)])
    assert events[:len(dispatched)] == dispatched
    hosted = ["tranche_L_x_a1", None if outage else "cand:launch"]
    assert events[len(dispatched):] == [("parse", f"worker:done{n}", harness.root / f"out{n}", hosted)
                                        for n in range(2)], "each finished output parsed once, after dispatch"
    assert [s.cand and s.cand.candidate_id for s in loop.pool] == hosted
    assert loop.pending == (["cand:launch"] if outage else [])


def test_fixed_qualification_keeps_parse_before_dispatch(harness, monkeypatch):
    """Without a resource watcher the charge is the reap time, so the order stays."""
    order = []
    monkeypatch.setattr(controller, "supervise_worker_slots", lambda pool, **kw: order.append(
        ("reap", [s.cand.candidate_id for s in pool if s.busy])) or [s.free() for s in pool if s.is_done()])
    monkeypatch.setattr(controller, "_dispatch_pending_to_free_slots",
                        lambda pool, queue, *a, **kw: order.append(("dispatch", list(queue))) or 0)
    harness.release.set()
    harness.calls["outcome"] = "nothing"
    loop = harness.make("sync")
    loop.tranches.adaptive = False
    _occupy(loop.pool[0], "worker:done")
    loop.pool[0].proc = _Finished()
    loop.pending[:] = ["tranche_L_x_a1"]
    loop._iteration()
    assert order[0] == ("reap", ["worker:done"]) and order[1][0] == "dispatch"


def test_planning_mode_option_is_typed():
    from trex.execution.tranche_controller import _config_options, planning_mode
    assert planning_mode({}) == "async" and planning_mode({"planning_mode": "sync"}) == "sync"
    with pytest.raises(ValueError, match="planning_mode"):
        _config_options({"planning_mode": "parallel"})


def test_completion_during_iteration_wakes_loop_without_poll_delay(harness, monkeypatch):
    from dataclasses import replace
    loop = harness.make()
    loop.loop_config = replace(loop.loop_config, poll_interval_seconds=5.)
    iterations = []
    def iteration():
        iterations.append(time.monotonic())
        if len(iterations) == 1:
            # The same event is set by resource_watch and the decision runner.
            loop.tranches.wake_event.set()
        else:
            return "stop"
    monkeypatch.setattr(loop, "_iteration", iteration)
    monkeypatch.setattr(loop, "_exit_records", lambda: None)
    loop.run()
    assert iterations[1] - iterations[0] < 1.


def test_decision_completion_notifies_but_does_not_start_another_decision():
    event = threading.Event()
    runner = controller._DecisionRunner(asynchronous=True, wake_event=event)
    runner.start({"tick_id": "test"}, lambda: {"observed": 1})
    assert event.wait(2.)
    assert runner.busy
    assert runner.collect() == ({"tick_id": "test"}, {"observed": 1}, None)
    assert not runner.busy


def test_first_eight_leave_planning_available_with_af2_queue(harness):
    loop = harness.make("async")
    loop.tranches.config["evaluation_tail_policy"] = "supervisor"
    loop.pending[:] = [f"tranche_L_{n}_a1" for n in range(8)]
    try:
        loop._iteration()
        assert harness.calls["dispatched"][0] == loop.pending
        assert loop.runner.busy and loop.round_id == 1
        loop._iteration()
        assert loop.round_id == 1
    finally:
        harness.release.set()
        _finish(loop)
    assert harness.calls["slots"] == [1]

def test_finished_peer_gets_newly_published_af2_between_native_parses(harness, monkeypatch):
    loop = harness.make("async")
    loop.tranches.config["evaluation_tail_policy"] = "supervisor"
    first, peer = loop.pool
    _occupy(first, "gen:A")
    _occupy(peer, "gen:B")
    parsed = []

    def supervise(slots, **kwargs):
        parsed.extend(slot.cand.candidate_id for slot in slots)
        peer.proc = _Finished()
        loop.tranches.admitted = [{"obligation_ids": ["x"]}]

    monkeypatch.setattr(controller, "supervise_worker_slots", supervise)
    loop._supervise_running(list(loop.pool))
    assert parsed == ["gen:A"]
    assert harness.calls["dispatched"][0] == ["tranche_L_x_a1"]
    assert [slot.cand.candidate_id for slot in loop.unsettled] == ["gen:B"]
