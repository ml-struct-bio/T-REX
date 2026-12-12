"""A new result must reach fresh planning instead of an old decision's hold.

Real archive and planning signatures; the provider and worker adapters are fakes.
No native execution, model behavior or scientific performance is qualified here.
"""
import threading
from types import SimpleNamespace

import pytest

from trex import controller
from trex.controller import _tranche_planning_signature as real_signature
from trex.schemas import ResultRecord
from trex.tests.fixtures.tranche_loop_async import VALID, _finish, harness


def result(rid="new-result", *, target="T", outcome="failure"):
    return ResultRecord(
        rid, [], target, "proteinmpnn_redesign",  {},   .001,
        "nonzero_exit" if outcome == "failure" else "ok",
        {"failure_category": "oom"} if outcome == "failure" else
        ({"accounting_only": "1"} if outcome == "accounting" else {}), {})


@pytest.fixture
def fresh(harness, monkeypatch, request):
    loop = harness.make(getattr(request, "param", "async"))
    state = {**loop.tranches.ledger.read(), "evaluator_health": "healthy",
             "scientific_decisions": {}}
    monkeypatch.setattr(loop.tranches.ledger, "read", lambda: state)
    monkeypatch.setattr(loop.tranches.ledger, "_read_view", lambda: state)
    monkeypatch.setattr(loop.tranches.ledger, "_barrier",
                        lambda state: loop.tranches.ledger.barrier(), raising=False)
    monkeypatch.setattr(controller, "_tranche_planning_signature", real_signature)
    # All assertions occur before the existing hold can expire.
    now = controller.time.time()
    monkeypatch.setattr(controller.time, "time", lambda: now)
    view = SimpleNamespace(loop=loop, state=state, snapshots=[], entered=threading.Event(),
                           before_return=None, harness=harness)

    def decision(archive, target, **kwargs):
        view.snapshots.append([r.result_id for r in archive.iter_records(ResultRecord)
                               if r.target_id == target.target_id])
        view.entered.set()
        assert harness.release.wait(10), "test did not release the fake provider"
        callback, view.before_return = view.before_return, None
        if callback is not None:
            callback()
        return VALID

    monkeypatch.setattr(controller, "run_live_tick", decision)
    try:
        yield view
    finally:
        harness.release.set()
        _finish(loop)


@pytest.mark.parametrize("arrival,outcome", [
    ("running", "failure"), ("finished", "failure"), ("collecting", "failure"),
    ("running", "success"), ("running", "accounting"),
])
def test_new_target_result_reopens_planning(fresh, monkeypatch, arrival, outcome):
    loop, harness = fresh.loop, fresh.harness
    assert loop._iteration() is None
    assert fresh.entered.wait(5)
    assert fresh.snapshots == [[]]
    if arrival == "running":
        harness.archive.append(result(outcome=outcome))
    harness.release.set()
    _finish(loop)
    if arrival == "finished":
        harness.archive.append(result(outcome=outcome))
    if arrival == "collecting":
        queue = loop._queue_launches

        def queue_and_observe(tick_id):
            selected = queue(tick_id)
            harness.archive.append(result(outcome=outcome))
            return selected

        monkeypatch.setattr(loop, "_queue_launches", queue_and_observe)

    loop._collect_decision()
    assert loop.planning_hold is None
    assert loop._start_planning(0., {})
    _finish(loop)
    assert loop.round_id == 2
    assert fresh.snapshots == [[], ["new-result"]]


@pytest.mark.parametrize("fresh", ["sync"], indirect=True)
def test_synchronous_new_result_also_reopens_planning(fresh):
    loop, harness = fresh.loop, fresh.harness
    fresh.before_return = lambda: harness.archive.append(result())
    harness.release.set()
    loop._iteration()
    assert fresh.snapshots == [[]] and loop.planning_hold is None
    loop._iteration()
    assert loop.round_id == 2 and fresh.snapshots == [[], ["new-result"]]
    assert loop.planning_hold is not None  # Second decision saw the result.


@pytest.mark.parametrize("change", ["none", "other_target", "own_decisions"])
def test_unchanged_target_evidence_keeps_existing_hold(fresh, change):
    loop, harness = fresh.loop, fresh.harness
    harness.archive.append(result("already-seen"))
    loop._iteration()
    assert fresh.entered.wait(5)
    if change == "other_target":
        harness.archive.append(result(target="another-target"))
    elif change == "own_decisions":
        fresh.state["scientific_decisions"].update(
            {"tick:tick001": {}, "tick:tick001:r1": {}})
    harness.release.set()
    _finish(loop)
    loop._collect_decision()
    hold = dict(loop.planning_hold)
    assert hold["until"] > controller.time.time()
    loop._iteration()
    assert loop.round_id == 1 and fresh.snapshots == [["already-seen"]]
    assert loop.planning_hold == hold
    if change == "own_decisions":
        # Later scientific decisions still wake planning through the existing signature.
        fresh.state["scientific_decisions"]["control:external-review"] = {}
        loop._iteration()
        _finish(loop)
        assert loop.round_id == 2


def test_result_after_collection_snapshot_is_not_absorbed_into_hold(fresh, monkeypatch):
    loop, harness = fresh.loop, fresh.harness
    loop._iteration()
    assert fresh.entered.wait(5)
    harness.release.set()
    _finish(loop)
    reads = []

    def snapshot_then_result(*args):
        snapshot = real_signature(*args)
        reads.append(snapshot)
        if len(reads) == 1:
            harness.archive.append(result())
        return snapshot

    monkeypatch.setattr(controller, "_tranche_planning_signature", snapshot_then_result)
    loop._collect_decision()
    assert len(reads) == 1, "Collection must not refresh the hold after checking its result count"
    assert loop.planning_hold["signature"] == reads[0]
    monkeypatch.setattr(controller, "_tranche_planning_signature", real_signature)
    loop._iteration()
    _finish(loop)
    assert loop.round_id == 2 and fresh.snapshots == [[], ["new-result"]]
