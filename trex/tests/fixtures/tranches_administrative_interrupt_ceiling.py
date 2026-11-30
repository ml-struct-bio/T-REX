"""Fixtures and helpers that ``test_tranches_administrative_interrupt_ceiling.py`` shares with other test modules."""

from trex.decision_rule_profiles import a5x_decision_rules
from trex.execution.tranches import _budget_view
from trex.tests.fixtures.sequence_tranches import make_ledger, reserve, row


def _ledger_with_obligation(tmp_path, *, total=10., native_charge=.1, rows=16):
    ledger = make_ledger(tmp_path, total=total)
    reserve(ledger)
    ledger.offer("g", rows=[row(ledger, n) for n in range(rows)])
    ledger.charge_generation("g", cumulative_gpu_h=native_charge, final=True, full_launch_evaluation=a5x_decision_rules())
    return ledger, sorted(ledger.read()["obligations"])[0]


def _tighten_ceiling(ledger):
    """Set the ceiling to exactly the current real commitment (net of recorded overruns)."""
    def apply(state):
        view = _budget_view(state)
        state["total_gpu_h"] = view["real"] - view["excess"]["gpu_h"]
    ledger._mutate("test_tighten_ceiling", {}, apply)


def _interrupt(ledger, oid, token="admin", cost=.005):
    ledger.claim_evaluation(oid, token=token)
    ledger.finish_evaluation(oid, token=token, cumulative_gpu_h=cost, failure_class="administrative_interrupt",
                             failure_reason="allocation ended")
