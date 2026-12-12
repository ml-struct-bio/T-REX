"""Controller runtime on CPU: unsettled finished workers, the lease on the decision snapshot
clock, an abandoned decision recorded, and one backfill round for several idle workers."""
from trex.decision_rule_profiles import a5x_decision_rules
import json
import time
from types import SimpleNamespace

import pytest

from trex import controller
from trex.archive import Archive
from trex.execution.control_actions import apply_actions
from trex.execution.tranche_controller import TrancheController
from trex.tests.fixtures.decision_rule_profiles_shared_rules import structural_rules  # noqa: F401
from trex.tests.fixtures.campaign_control import action, built, campaign, launch  # noqa: F401
from trex.tests.fixtures.tranche_controller import bridge  # noqa: F401
from trex.tests.fixtures.idle_backfill import finished_batch, ledger_with
from trex.tests.fixtures.tranche_loop_async import _Finished, _occupy, harness  # noqa: F401


# ------------------------------------------------------------------ finished workers

def test_finished_output_survives_a_failed_dispatch(harness, monkeypatch):
    """A raise between freeing the slot and parsing (here the dispatch pass's archive read
    of the candidates) keeps the finished worker for the next iteration; each output is
    parsed once."""
    from trex.execution import worker_supervision
    from trex.schemas import ActionCandidate
    parsed, failed = [], []

    def parse(slot, **kwargs):
        parsed.append(slot.cand.candidate_id)
        return 1

    def dispatch(pool, queue, *args, **kwargs):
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
    loop.pending[:] = ["tranche_L_x_a1"]
    records = loop.archive._snapshot  # every archive read (scans and id lookups)

    def flaky(kind, *args, **kwargs):
        if kind is ActionCandidate and not failed:
            failed.append(kind)
            raise OSError("fixture: transient archive read")
        return records(kind, *args, **kwargs)

    monkeypatch.setattr(loop.archive, "_snapshot", flaky)
    with pytest.raises(OSError, match="transient"):
        loop._iteration()
    assert parsed == [] and [s.cand.candidate_id for s in loop.unsettled] == ["worker:done0", "worker:done1"]
    loop._iteration()
    assert parsed == ["worker:done0", "worker:done1"] and loop.unsettled == []
    loop._iteration()
    assert parsed == ["worker:done0", "worker:done1"], "each finished output parsed once"


# ------------------------------------------------------------------ lease clock

def test_decision_time_does_not_use_the_new_lease(campaign, structural_rules):
    """The model adds 300 s to the snapshot clock; a 360 s decision neither expires the lease
    nor shortens it: dispatch leaves the full 300 s."""
    adapter, evidence = campaign
    _, candidate = built(evidence)
    snapshot = time.time() - 360
    context = {**evidence.task_context, "current_time_unix": snapshot}
    proposal = action(evidence, candidate)
    proposal["resource_increment"]["lease_expires_at"] = snapshot + 300
    apply_actions(adapter, context, [proposal], [candidate], decision_id="late", selected_launches=[launch(candidate)])
    batch = adapter.ledger.read()["batches"][candidate.candidate_id]
    assert batch["lease_set_at"] == pytest.approx(snapshot)
    adapter.ledger.dispatch_generation(candidate.candidate_id, token="t1")
    dispatched = adapter.ledger.read()["batches"][candidate.candidate_id]
    assert dispatched["lease_remaining_at_dispatch_s"] == pytest.approx(300, abs=1)


def test_without_a_snapshot_clock_the_lease_is_set_at_approval(campaign, structural_rules):
    adapter, evidence = campaign
    _, candidate = built(evidence)
    context = {k: v for k, v in evidence.task_context.items() if k != "current_time_unix"}
    before = time.time()
    apply_actions(adapter, context, [action(evidence, candidate)], [candidate], decision_id="plain",
                  selected_launches=[launch(candidate)])
    assert adapter.ledger.read()["batches"][candidate.candidate_id]["lease_set_at"] >= before


# ------------------------------------------------------------------ decision at loop exit

def test_decision_running_at_loop_exit_is_recorded(harness):
    loop = harness.make("async", iterations=1)
    loop.run()  # the decision is still blocked when the bounded loop ends
    try:
        rows = [json.loads(line) for line in (harness.root / "controller_errors.jsonl").read_text().splitlines()]
        assert [r["phase"] for r in rows] == ["decision_abandoned_at_exit"]
        assert rows[0]["tick_id"] == loop.runner.job["tick_id"]
    finally:
        harness.release.set()


# ------------------------------------------------------------------ idle backfill

def test_one_round_fills_several_idle_workers(tmp_path):
    ledger = ledger_with(tmp_path)
    finished_batch(ledger, "g", 0, finals=12)  # 2 evaluated, 10 unevaluated finals
    admitted = TrancheController.idle_backfill(SimpleNamespace(ledger=ledger, archive=Archive(tmp_path)), 4)
    assert [x["batch_id"] for x in admitted] == ["g"]
    assert len(admitted[0]["obligation_ids"]) == 4


@pytest.mark.parametrize("total,offered,slots,admitted_obligations", [
    # Ceiling .17: after the launch settles (.105 spent) three more L (.02 each) fit, four do not.
    (.17, 6, 4, 3),
    # Ceiling .135: after the launch settles (.105 spent) one more L (.02) fits, two do not.
    (.135, 3, 3, 1),
], ids=["d_b63_budget_edge_takes_the_largest_admissible_round", "d_b60_budget_refusal_of_several_retries_one"])
def test_budget_edge_admits_the_largest_round_that_fits(tmp_path, total, offered, slots, admitted_obligations):
    ledger = ledger_with(tmp_path, total=total)
    ledger.reserve_wave(request_id="wave:g", launches=[{
        "candidate_id": "g", "native_cap_gpu_h": .1, "lease_expires_at": 9e9, "native_max_outputs": 1}])
    from trex.tests.fixtures.sequence_tranches import complete, row
    ledger.offer("g", rows=[row(ledger, n) for n in range(offered)])
    ledger.charge_generation("g", cumulative_gpu_h=.1, final=True, full_launch_evaluation=a5x_decision_rules())
    complete(ledger, next(iter(ledger.read()["obligations"])))
    admitted = TrancheController.idle_backfill(SimpleNamespace(ledger=ledger, archive=Archive(tmp_path)), slots)
    assert len(admitted) == 1 and len(admitted[0]["obligation_ids"]) == admitted_obligations


def test_unsettled_workers_are_settled_when_the_loop_raises(harness, monkeypatch):
    """The consecutive-error stop raises out of the loop; finished workers detached before
    the failing dispatch reads are still parsed once on the way out."""
    from trex.execution import worker_supervision
    from trex.schemas import ActionCandidate
    parsed = []

    def parse(slot, **kwargs):
        parsed.append(slot.cand.candidate_id)
        return 1

    monkeypatch.setattr(controller, "supervise_worker_slots", worker_supervision.supervise_worker_slots)
    monkeypatch.setattr(controller, "MAX_CONSECUTIVE_LOOP_ERRORS", 2)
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
    loop.pending[:] = ["tranche_L_x_a1"]
    records = loop.archive._snapshot  # every archive read (scans and id lookups)

    def failing(kind, *args, **kwargs):
        if kind is ActionCandidate:
            raise OSError("fixture: archive unavailable")
        return records(kind, *args, **kwargs)

    monkeypatch.setattr(loop.archive, "_snapshot", failing)
    with pytest.raises(OSError, match="unavailable"):
        loop.run()
    assert parsed == ["worker:done0", "worker:done1"] and loop.unsettled == []
    assert not any(slot.busy for slot in loop.pool)


def test_gpu_h_added_to_a_long_waiting_launch_keeps_its_lease(campaign, structural_rules):
    """A launch waits longer than its lease duration; an extension with the unchanged expiry
    adds GPU-h instead of being refused as expired, and dispatch keeps the lease."""
    from dataclasses import replace
    from trex.execution import campaign_runtime as runtime
    from trex.tests.fixtures.decision_rule_profiles_shared_rules import _extend
    adapter, evidence = campaign
    _, candidate = built(evidence)
    bid = candidate.candidate_id
    snapshot = time.time() - 1000  # the launch was approved, then waited ~1000 s for a worker
    context = {**evidence.task_context, "current_time_unix": snapshot}
    proposal = action(evidence, candidate)
    proposal["resource_increment"]["lease_expires_at"] = snapshot + 300
    apply_actions(adapter, context, [proposal], [candidate], decision_id="start", selected_launches=[launch(candidate)])
    lease = adapter.ledger.read()["batches"][bid]
    current = replace(evidence, task_context=runtime.project(adapter, replace(evidence, task_context={})))
    apply_actions(adapter, current.task_context, [_extend(current, candidate, lease["lease_expires_at"], "more")],
                  [], decision_id="more")
    after = adapter.ledger.read()["batches"][bid]
    assert after["cap_gpu_h"] == pytest.approx(lease["cap_gpu_h"] + .05)
    assert (after["lease_expires_at"], after["lease_set_at"]) == (lease["lease_expires_at"], lease["lease_set_at"])
    adapter.ledger.dispatch_generation(bid, token="t1")
    assert adapter.ledger.read()["batches"][bid]["lease_remaining_at_dispatch_s"] == pytest.approx(300, abs=1)
