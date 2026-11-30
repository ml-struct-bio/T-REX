"""Settlement of administrative interrupts at the budget ceiling.

CPU-only ledger fixtures. An administrative interrupt is charged and does not consume an
attempt. Its retry reservation is a new commitment priced on the settled
state; when it does not fit, the record closes as ``administrative_no_budget`` instead of
rolling back the measured charge or re-queuing past the ceiling.
"""
from trex.decision_rule_profiles import a5x_decision_rules
import pytest

from trex.execution.tranches import (ADMINISTRATIVE_NO_BUDGET, TrancheLedger, _budget_view, _check_budget,
                                     _readmit_administrative_retry, consumed_attempts, drain_complete)
from trex.observations import ledger as observation_ledger
from trex.tests.fixtures.tranches_ledger_liveness import add_observation
from trex.tests.fixtures.sequence_tranches import make_ledger, reserve, row
from trex.tests.fixtures.tranche_controller import bridge  # noqa: F401 - pytest fixture


from trex.tests.fixtures.tranches_administrative_interrupt_ceiling import (  # noqa: F401
    _ledger_with_obligation,
    _tighten_ceiling,
    _interrupt,
)


def test_interrupt_at_exact_ceiling_is_charged_and_closed_not_rolled_back(tmp_path):
    ledger, oid = _ledger_with_obligation(tmp_path)
    _tighten_ceiling(ledger)
    spent = ledger.read()["spent_gpu_h"]
    _interrupt(ledger, oid)  # no ReservationRejected; the settlement is not rolled back
    state = ledger.read()
    obs = state["obligations"][oid]
    assert state["spent_gpu_h"] == pytest.approx(spent + .005)  # the measured cost is recorded
    assert obs["status"] == "incomplete" and obs["terminal_basis"] == ADMINISTRATIVE_NO_BUDGET
    assert obs["reserved_gpu_h"] == 0. and consumed_attempts(obs) == 0
    assert obs["attempts"][-1]["consumes_attempt"] is False and obs["attempts"][-1]["finish_sha256"]
    assert state["evaluator_health"] == "healthy"
    _check_budget(state)


def test_interrupt_after_recorded_overrun_does_not_requeue_past_the_ceiling(tmp_path):
    """Total .46, native overrun .05. Restoring the reservation adds no commitment relative
    to the pre-settlement state, yet re-queuing would put spent + reserved (.475) above the
    ceiling."""
    ledger, oid = _ledger_with_obligation(tmp_path, total=.46, native_charge=.15)
    _interrupt(ledger, oid)
    state = ledger.read()
    obs = state["obligations"][oid]
    assert obs["status"] == "incomplete" and obs["terminal_basis"] == ADMINISTRATIVE_NO_BUDGET
    assert obs["reserved_gpu_h"] == 0.


def test_interrupt_with_headroom_still_requeues_with_its_reservation(tmp_path):
    ledger, oid = _ledger_with_obligation(tmp_path)
    reserved = ledger.read()["obligations"][oid]["reserved_gpu_h"]
    _interrupt(ledger, oid)
    obs = ledger.read()["obligations"][oid]
    assert obs["status"] == "queued" and obs["reserved_gpu_h"] == pytest.approx(reserved)
    assert consumed_attempts(obs) == 0


def test_no_budget_closure_is_quarantined_and_does_not_hold_the_drain(tmp_path):
    ledger, oid = _ledger_with_obligation(tmp_path, rows=1)
    _tighten_ceiling(ledger)
    _interrupt(ledger, oid)
    assert ledger.read()["obligations"][oid]["terminal_basis"] == ADMINISTRATIVE_NO_BUDGET
    assert not drain_complete(ledger.barrier())  # an unquarantined incomplete is a safety term
    assert ledger.auto_quarantine() == [oid]
    assert drain_complete(ledger.barrier())


def test_readmission_applies_the_ph_yield_with_the_restored_reservation(tmp_path, monkeypatch):
    """The retry uses the same admission rule as new work, including the pH yield."""
    ledger, oid = _ledger_with_obligation(tmp_path)
    state = ledger.read()
    calls = []

    def refuse(*_args, **_kwargs):
        raise ValueError("ceiling")

    def yield_ph(trial, settled, *, transaction, refusal):
        calls.append((transaction, refusal))
        trial["ph_reservation_release"] = {"reason": "yield_to_core"}
        return trial["ph_reservation_release"]

    monkeypatch.setattr("trex.execution.tranches._check_budget", refuse)
    monkeypatch.setattr(TrancheLedger, "_yield_ph_to_core", staticmethod(yield_ph))
    before = state["obligations"][oid]["reserved_gpu_h"]
    assert _readmit_administrative_retry(state, lambda s: s["obligations"][oid], retry_gpu_h=.01,
                                         transaction="finish_evaluation")
    assert calls == [("finish_evaluation", "ceiling")]
    assert state["ph_reservation_release"] == {"reason": "yield_to_core"}
    assert state["obligations"][oid]["reserved_gpu_h"] == pytest.approx(before + .01)


def test_observation_interrupt_at_the_ceiling_closes_without_rollback(tmp_path):
    ledger, _ = _ledger_with_obligation(tmp_path, rows=1)
    add_observation(ledger, "g", ledger.read()["batches"]["g"]["final_rows"][0])
    oid = next(iter(observation_ledger.records(ledger.read())))
    _tighten_ceiling(ledger)
    observation_ledger.claim(ledger, oid, token="o1")
    spent = ledger.read()["spent_gpu_h"]
    observation_ledger.finish(ledger, oid, token="o1", cumulative_gpu_h=.004, failure_reason="allocation ended",
                              failure_class="administrative_interrupt")
    state = ledger.read()
    obs = observation_ledger.records(state)[oid]
    assert state["spent_gpu_h"] == pytest.approx(spent + .004)
    assert obs["status"] == "incomplete" and obs["terminal_basis"] == ADMINISTRATIVE_NO_BUDGET
    assert obs["reserved_gpu_h"] == 0. and obs["attempts"][-1]["consumes_attempt"] is False


def test_controller_quarantine_helper_composes_ledger_and_observation_quarantine(bridge):
    adapter, _generation, _ = bridge
    assert adapter.quarantine_settled_incompletes() == []
