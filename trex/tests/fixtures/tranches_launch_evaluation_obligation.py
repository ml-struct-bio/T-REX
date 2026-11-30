"""Fixtures and helpers that ``test_tranches_launch_evaluation_obligation.py`` shares with other test modules."""

from trex.decision_rule_profiles import a5x_decision_rules
import time
from trex.tests.fixtures.sequence_tranches import complete, row


HOUR = 3600.0


def _finish_launch(ledger, bid, *, finals, gpu_h=0.05, evaluate=True):
    """One launch ends on its worker: finals admitted, round sealed, L completed."""
    ledger.offer(bid, rows=[row(ledger, n) for n in finals])
    ledger.charge_generation(bid, cumulative_gpu_h=gpu_h, final=True, full_launch_evaluation=a5x_decision_rules())
    if evaluate:
        for oid, obs in ledger.read()["obligations"].items():
            if obs["batch_id"] == bid and obs["status"] == "queued":
                complete(ledger, oid)


def _wave(ledger, ids, *, request_id="wave4"):
    return ledger.reserve_wave(request_id=request_id, launches=[
        {"candidate_id": bid, "native_cap_gpu_h": 1.0, "lease_expires_at": time.time() + 8 * HOUR}
        for bid in ids])
