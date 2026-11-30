"""``barrier_scope=launch_evaluation_obligation``: the evaluation obligation is per launch.

The evaluation obligation is *per launch*, not a campaign-wide planning stop.
When a generation launch finishes on one worker, its finals are admitted and
``min(16, that launch's finals)`` canonical L observations are completed; its
rows count as evidence once its round is sealed and that obligation is met. A
worker becoming free is a planning trigger: launches still running on other
workers, and their open rounds or active L, never hold it.

These tests pin three things:

1. an idle shape of one 3.6 h launch, three short ones and 4 workers does not park the
   free workers, and ``scheduler_accounting`` does not attribute that idle time to
   ``committed_tranche_barrier``;
2. every safety term still blocks new generation;
3. the per-launch evidence gate, and the L-starvation guard.
"""
from trex.decision_rule_profiles import a5x_decision_rules
import re
import time
from pathlib import Path

import pytest

from trex.execution.scheduler_accounting import SchedulerMeter, idle_cause, read_observations
from trex.execution.tranches import TrancheLedger, drain_complete
from trex.identity import RecordRef, archive_uuid, digest, molecule_key

from trex.tests.fixtures.sequence_tranches import complete, make_ledger, reserve, row

from trex.tests.fixtures.tranches_launch_evaluation_obligation import (  # noqa: F401
    HOUR,
    _finish_launch,
    _wave,
)


class _Slot:
    """Enough of a worker slot for ``scheduler_accounting.slot_free``."""

    def __init__(self, busy=True):
        self.busy = busy


def _legacy_barrier(barrier):
    """A campaign-wide union of the barrier terms, for the control arm of the idle test."""
    return {**barrier, "blocks_planning": bool(barrier["blocks_planning"] or barrier["outstanding_L"])}


# ---------------------------------------------------------------------------
# 1. The measured idle shape
# ---------------------------------------------------------------------------

def test_one_long_launch_does_not_park_the_other_three_workers(tmp_path):
    """The live shape: 4 workers, one 3.6 h PXDesign launch, three launches that
    finish in 8-30 min. After the short launches finish and meet their own
    obligation, planning runs and the free workers can be given work."""
    ledger = make_ledger(tmp_path, total=400.)
    _wave(ledger, ["px_long", "s1", "s2", "s3"])
    for bid in ("px_long", "s1", "s2", "s3"):
        ledger.dispatch_generation(bid, token=f"tok:{bid}")

    offset = 0
    for bid in ("s1", "s2", "s3"):
        _finish_launch(ledger, bid, finals=range(offset, offset + 16))
        offset += 16
    # px_long is still running: its round is open and it owes no L yet.
    barrier = ledger.barrier()
    assert barrier["open_round_ids"], "the long launch's round is still open"
    assert barrier["outstanding_L"], "the earlier union rule would block on exactly this"
    assert not barrier["blocks_planning"], "that is scheduling state, not a barrier"
    assert barrier["launches_awaiting_evidence"] == ["px_long"]
    assert not drain_complete(barrier), "nothing is drained; the campaign is simply not blocked"

    # Each finished launch's own obligation is met, so its rows are evidence now.
    for bid in ("s1", "s2", "s3"):
        evidence = ledger._launch_evidence(ledger.read(), bid)
        assert evidence["evidence_ready"]
        assert evidence["required_canonical_evaluations"] == 16 == evidence["complete_canonical_L"]
    assert not ledger._launch_evidence(ledger.read(), "px_long")["evidence_ready"]

    # Planning proceeds on that evidence and its wave is accepted for the free workers.
    assert _wave(ledger, ["next1", "next2", "next3"], request_id="wave_after") == ["next1", "next2", "next3"]


def test_scheduler_accounting_no_longer_charges_that_idle_to_the_barrier(tmp_path):
    """2.4 h of the same shape, metered. Under a campaign-wide union every idle GPU-hour
    would be ``committed_tranche_barrier``; under the per-launch obligation none of it is."""
    ledger = make_ledger(tmp_path, total=400.)
    _wave(ledger, ["px_long", "s1", "s2", "s3"])
    for bid in ("px_long", "s1", "s2", "s3"):
        ledger.dispatch_generation(bid, token=f"tok:{bid}")
    slots = [_Slot() for _ in range(4)]
    # s1 at 8 min, s2 at 20 min, s3 at 30 min; px_long still running at 2.4 h.
    timeline = [(0.0, None), (8 / 60, "s1"), (20 / 60, "s2"), (30 / 60, "s3"), (2.4, None)]

    measured = {}
    for arm in ("d54", "legacy"):
        root = tmp_path / arm
        root.mkdir()
        meter = SchedulerMeter(root)
        for slot in slots:
            slot.busy = True
        base = 1_000_000.0
        for index, (hours, finished) in enumerate(timeline):
            if finished is not None and arm == "d54":
                # Only the first arm mutates the ledger; the second replays the
                # same wall-clock shape against the campaign-wide union predicate.
                _finish_launch(ledger, finished, finals=range(16 * (index - 1), 16 * index))
            if finished is not None:
                slots[index - 1].busy = False
            barrier = ledger.barrier()
            meter.observe(slots, barrier=barrier if arm == "d54" else _legacy_barrier(barrier),
                          ready_L=0, pending_generation=0, now=base + hours * HOUR,
                          queue=ledger.queue_state(base + hours * HOUR))
        measured[arm] = read_observations(root)

    allocated = measured["d54"]["allocated_observed_gpu_h"]
    assert allocated == pytest.approx(4 * 2.4)
    legacy = measured["legacy"]["idle_by_cause_gpu_h"]
    # Three workers idle for the last 1.9 h plus the staggered earlier gaps.
    assert legacy["committed_tranche_barrier"] == pytest.approx(0.2 + 2 * (10 / 60) + 3 * 1.9)
    assert legacy["committed_tranche_barrier"] > 5.0
    assert sum(legacy.values()) / allocated > 0.6, "the old rule wastes most of the allocation"

    d54 = measured["d54"]["idle_by_cause_gpu_h"]
    assert "committed_tranche_barrier" not in d54, d54
    assert set(d54) <= {"no_eligible_work"}
    # Same wall-clock idle, attributed to having no queued work at the
    # sampling instant rather than to a campaign-wide barrier.
    assert sum(d54.values()) == pytest.approx(sum(legacy.values()))


# ---------------------------------------------------------------------------
# 2. Safety terms that must still block new generation
# ---------------------------------------------------------------------------

def test_evaluator_outage_still_blocks_new_generation(tmp_path):
    ledger = make_ledger(tmp_path)
    ledger.qualify_evaluator(receipt_sha256=digest("outage"), healthy=False)
    assert ledger.barrier()["blocks_planning"]
    with pytest.raises(ValueError, match="healthy evaluator"):
        reserve(ledger, "g")


def test_unquarantined_incomplete_observation_still_blocks_new_generation(tmp_path):
    ledger = make_ledger(tmp_path)
    reserve(ledger, "g")
    ledger.offer("g", rows=[row(ledger, 0)])
    ledger.charge_generation("g", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    oid = next(iter(ledger.read()["obligations"]))
    ledger.claim_evaluation(oid, token="t0")
    # A terminal failure class is incomplete after one attempt, never a blind retry.
    ledger.finish_evaluation(oid, token="t0", cumulative_gpu_h=.004,
                             failure_reason="bad input", failure_class="input_invalid")
    assert ledger.read()["obligations"][oid]["status"] == "incomplete"
    barrier = ledger.barrier()
    assert barrier["blocks_planning"] and barrier["unquarantined_incomplete_ids"] == [oid]
    with pytest.raises(ValueError, match="safety condition"):
        reserve(ledger, "g2")
    ledger.quarantine_and_continue(request_id="q", obligation_ids=[oid], evidence_sha256=digest("q"))
    assert not ledger.barrier()["blocks_planning"]
    assert reserve(ledger, "g2") == ["g2"]


def test_explicit_blocking_observation_contract_still_blocks_new_generation(tmp_path):
    from trex.observations import ledger as observation_ledger

    ledger = make_ledger(tmp_path)
    reserve(ledger, "g")
    key = digest("blocking observation")

    def add(state):
        return observation_ledger.add(
            state, request_key=key, kind='mouse_refold', protocol_id="p", protocol_spec_sha256=digest("spec"),
            molecule_key=molecule_key("AAAWY"), batch_id="g",
            input_ref=RecordRef(archive_uuid(ledger.root), "result", "r0", digest("row")).to_dict(),
            frozen={}, request_identity={"seeds": [0]}, execution_family="observation_af2",
            attempt_cap_gpu_h=.01, max_attempts=2, barrier_contract="explicit_blocking",
            alias=digest("alias"), request={"request_id": "o1"})[0]

    oid = ledger._mutate("observation_add", {"request_key": key}, add)
    barrier = ledger.barrier()
    assert barrier["blocks_planning"] and barrier["blocking_observation_ids"] == [oid]
    with pytest.raises(ValueError, match="safety condition"):
        reserve(ledger, "g2")


def test_explicit_legacy_unacknowledged_lease_overrun_blocks_new_generation(tmp_path):
    ledger = make_ledger(tmp_path, lease_overrun_policy="operator_acknowledgement")
    reserve(ledger, "g")
    ledger.charge_generation("g", cumulative_gpu_h=.15, final=True, full_launch_evaluation=a5x_decision_rules())  # cap is .1
    barrier = ledger.barrier()
    assert barrier["blocks_planning"] and barrier["unacknowledged_overruns"] == ["native:g"]
    with pytest.raises(ValueError, match="New generation blocked"):
        reserve(ledger, "g2")
    ledger.acknowledge_overrun(keys=["native:g"], evidence_sha256=digest("ack"), request_id="ack1")
    assert not ledger.barrier()["blocks_planning"]
    assert reserve(ledger, "g2") == ["g2"]


def test_budget_exhaustion_still_refuses_a_new_wave(tmp_path):
    ledger = make_ledger(tmp_path, total=.4)
    before = ledger.read()
    with pytest.raises(ValueError, match="ceiling"):
        reserve(ledger, "g")  # .1 native + .32 mandatory L including retry
    assert ledger.read() == before
    assert not ledger.barrier()["blocks_planning"], "budget is enforced at commitment, not as a standing flag"


# ---------------------------------------------------------------------------
# 3. The per-launch evidence gate
# ---------------------------------------------------------------------------

def test_an_unsealed_round_is_not_evidence_even_with_every_admitted_L_complete(tmp_path):
    ledger = make_ledger(tmp_path, total=400.)
    reserve(ledger, "g")
    ledger.offer("g", rows=[row(ledger, n) for n in range(4)])
    for oid, obs in ledger.read()["obligations"].items():
        if obs["status"] == "queued":
            complete(ledger, oid)
    evidence = ledger._launch_evidence(ledger.read(), "g")
    assert evidence["complete_canonical_L"] == 4 and not evidence["outstanding_canonical_L"]
    assert not evidence["rounds_sealed"] and not evidence["evidence_ready"]
    assert ledger.barrier()["launches_awaiting_evidence"] == ["g"]
    assert not ledger.summary()["batches"]["g"]["evidence_ready"]
    # The launch is still streaming finals, so more rows can still join the obligation.
    ledger.offer("g", rows=[row(ledger, 4)])
    assert ledger._launch_evidence(ledger.read(), "g")["required_canonical_evaluations"] == 5
    ledger.charge_generation("g", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    assert not ledger._launch_evidence(ledger.read(), "g")["evidence_ready"], "the fifth row's L is still queued"
    for oid, obs in ledger.read()["obligations"].items():
        if obs["status"] == "queued":
            complete(ledger, oid)
    assert ledger._launch_evidence(ledger.read(), "g")["evidence_ready"]


def test_a_sealed_round_with_an_incomplete_obligation_is_not_evidence(tmp_path):
    ledger = make_ledger(tmp_path, total=400.)
    reserve(ledger, "g")
    ledger.offer("g", rows=[row(ledger, n) for n in range(20)])
    ledger.charge_generation("g", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    evidence = ledger._launch_evidence(ledger.read(), "g")
    assert evidence["rounds_sealed"] and evidence["required_canonical_evaluations"] == 16
    assert evidence["admitted_canonical_evaluations"] == 16, "min(16, 20 finals); the tail is not in the obligation"
    queued = [oid for oid, o in ledger.read()["obligations"].items() if o["status"] == "queued"]
    for oid in queued[:-1]:
        complete(ledger, oid)
    evidence = ledger._launch_evidence(ledger.read(), "g")
    assert evidence["complete_canonical_L"] == 15 and evidence["outstanding_canonical_L"] == 1
    assert not evidence["evidence_ready"]
    assert ledger.barrier()["launches_awaiting_evidence"] == ["g"]
    complete(ledger, queued[-1])
    assert ledger._launch_evidence(ledger.read(), "g")["evidence_ready"]
    assert ledger.barrier()["launches_awaiting_evidence"] == []


def test_one_launch_evidence_does_not_depend_on_another_launch(tmp_path):
    ledger = make_ledger(tmp_path, total=400.)
    _wave(ledger, ["a", "b"], request_id="pair")
    _finish_launch(ledger, "a", finals=range(3))
    ledger.offer("b", rows=[row(ledger, n) for n in range(100, 104)])
    assert ledger._launch_evidence(ledger.read(), "a")["evidence_ready"]
    assert not ledger._launch_evidence(ledger.read(), "b")["evidence_ready"]
    assert ledger.barrier()["launches_awaiting_evidence"] == ["b"]
    assert not ledger.barrier()["blocks_planning"]


def test_a_molecule_claimed_by_another_launch_never_gates_this_one(tmp_path):
    """Duplicate binder sequences across launches of one family are routine. ``_admit``
    attaches A's obligation to B's row so B's row has an L result, but that obligation is
    A's: it must not hold B's evidence, and it must not refuse B's tail with a reason that
    names B."""
    ledger = make_ledger(tmp_path, total=400.)
    _wave(ledger, ["a", "b"], request_id="pair")
    # a emits molecules 0..3 and keeps running (its L stays queued).
    ledger.offer("a", rows=[row(ledger, n) for n in range(4)])
    # b emits the same four sequences (different result ids) plus one of its own, then ends.
    ledger.offer("b", rows=[row(ledger, n, local_id=f"B{n}") for n in range(4)]
                 + [row(ledger, 50, local_id="B50")])
    ledger.charge_generation("b", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    for oid, obs in ledger.read()["obligations"].items():
        if obs["batch_id"] == "b" and obs["status"] == "queued":
            complete(ledger, oid)

    evidence = ledger._launch_evidence(ledger.read(), "b")
    # a's four molecules are reported as shared only; b owes and counts its own one.
    assert evidence["rounds_sealed"] and evidence["required_canonical_evaluations"] == 1
    assert evidence["admitted_canonical_evaluations"] == 1 and evidence["shared_canonical_L"] == 4
    assert evidence["complete_canonical_L"] == 1
    # The four outstanding obligations are a's, so they are reported as shared and named
    # by their owner -- b owes nothing and is evidence.
    assert evidence["outstanding_canonical_L"] == 0
    assert evidence["shared_outstanding_canonical_L"] == 4
    assert evidence["shared_outstanding_owner_batch_ids"] == ["a"]
    assert evidence["evidence_ready"]
    assert ledger.barrier()["launches_awaiting_evidence"] == ["a"]
    # ... and b's tail is admitted rather than refused for work it does not own.
    rid = ledger.evaluate_more("b", request_id="tail_b")
    assert ledger.read()["rounds"][rid]["batch_id"] == "b"
    assert not ledger._launch_evidence(ledger.read(), "a")["evidence_ready"]


def test_another_launchs_completed_L_never_counts_as_this_launchs_evidence(tmp_path):
    """A molecule first claimed by another launch is reported as shared_* only.
    Its completed L must not fill this launch's admitted/complete counts, and this
    launch's own unfinished L still holds its evidence."""
    ledger = make_ledger(tmp_path, total=400.)
    _wave(ledger, ["a", "b"], request_id="pair")
    _finish_launch(ledger, "a", finals=range(3))          # a's three L complete
    assert ledger._launch_evidence(ledger.read(), "a")["evidence_ready"]
    ledger.offer("b", rows=[row(ledger, n, local_id=f"B{n}") for n in range(3)]
                 + [row(ledger, 60, local_id="B60")])
    ledger.charge_generation("b", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    evidence = ledger._launch_evidence(ledger.read(), "b")
    assert evidence["shared_canonical_L"] == 3 and evidence["shared_outstanding_canonical_L"] == 0
    assert (evidence["required_canonical_evaluations"], evidence["admitted_canonical_evaluations"],
            evidence["complete_canonical_L"], evidence["outstanding_canonical_L"]) == (1, 1, 0, 1)
    assert not evidence["evidence_ready"], "a's completed L is not b's evidence"
    summary = ledger.summary()["batches"]["b"]
    assert summary["valid_canonical_evaluation_complete"] == 0 and summary["admitted_canonical_evaluations"] == 1
    own = next(oid for oid, o in ledger.read()["obligations"].items() if o["batch_id"] == "b")
    complete(ledger, own)
    evidence = ledger._launch_evidence(ledger.read(), "b")
    assert evidence["complete_canonical_L"] == 1 and evidence["evidence_ready"]
    assert ledger.summary()["batches"]["b"]["valid_canonical_evaluation_complete"] == 1


# ---------------------------------------------------------------------------
# 4. The L-starvation guard
# ---------------------------------------------------------------------------

def test_ready_L_outranks_generation_on_a_free_worker(tmp_path):
    barrier = {"blocks_planning": False, "outstanding_L": True, "evaluator_health": "healthy",
               "resource_violation": None}
    assert idle_cause(free=1, barrier=barrier, ready_L=1, pending_generation=3,
                      activity=None) == "ready_L_dispatch_delay"
    assert idle_cause(free=1, barrier=barrier, ready_L=0, pending_generation=3,
                      activity=None) == "reserved_wave_capacity"
    assert idle_cause(free=0, barrier=barrier, ready_L=1, pending_generation=0, activity=None) is None


def test_controller_dispatches_ready_L_before_the_planning_gate():
    """The L-starvation guard is a source-order guarantee: the free-worker L dispatch runs
    above the barrier gate, so making planning asynchronous cannot starve L."""
    import inspect
    from trex import controller
    iteration = inspect.getsource(controller._TrancheLoop._iteration)
    l_dispatch = iteration.index("self._dispatch_ready_L()")
    assert l_dispatch < iteration.index("self._decide("), "ready-L dispatch must precede the planning gate"
    assert iteration.index("tranches.queue_evaluations(self.pending)") < l_dispatch
    assert 'barrier["blocks_planning"]' in inspect.getsource(controller._TrancheLoop._decide)


def test_dispatch_order_puts_admitted_L_first(tmp_path):
    from types import SimpleNamespace

    from trex.execution.tranche_controller import TrancheController

    class _Ordering:  # the real methods, without a full controller/archive fixture
        dispatch_order = TrancheController.dispatch_order
        canonical_priority_ids = TrancheController.canonical_priority_ids

        def __init__(self, ledger):
            self.ledger = ledger

    ledger = make_ledger(tmp_path, total=400.)
    reserve(ledger, "gen_1")
    controller = _Ordering(ledger)
    by_id = {"tranche_L_1": SimpleNamespace(config_delta={"tranche_obligation_id": "o1"}),
             "gen_1": SimpleNamespace(config_delta={})}
    key = controller.dispatch_order(by_id)
    assert key("tranche_L_1") == 0 < key("gen_1")
    assert controller.canonical_priority_ids(["gen_1", "tranche_L_1"], by_id) == ["tranche_L_1"]


# ---------------------------------------------------------------------------
# 5. Contract wiring
# ---------------------------------------------------------------------------

def test_barrier_scope_is_the_launch_evaluation_obligation(tmp_path):
    import json

    root = Path(__file__).resolve().parents[2]
    packaged = json.loads((root / "trex/data/config/trex/target_frame_campaign.json").read_text())
    assert packaged["controller"]["barrier_scope"] == "launch_evaluation_obligation"
    ledger = make_ledger(tmp_path)
    assert ledger.barrier()["barrier_scope"] == "launch_evaluation_obligation"


def test_drain_complete_means_outstanding_L_not_planning(tmp_path):
    ledger = make_ledger(tmp_path, total=400.)
    assert drain_complete(ledger.barrier())
    reserve(ledger, "g")
    ledger.offer("g", rows=[row(ledger, 0)])
    barrier = ledger.barrier()
    assert not drain_complete(barrier) and not barrier["blocks_planning"]
    ledger.charge_generation("g", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    assert not drain_complete(ledger.barrier()), "the admitted L is still queued"
    complete(ledger, next(iter(ledger.read()["obligations"])))
    assert drain_complete(ledger.barrier())
