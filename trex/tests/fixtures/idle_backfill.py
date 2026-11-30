"""Fixtures and helpers that ``test_idle_backfill.py`` shares with other test modules."""

from trex.decision_rule_profiles import a5x_decision_rules
from trex.execution.tranches import TrancheLedger
from trex.identity import digest
from trex.tests.fixtures.sequence_tranches import complete, row


def ledger_with(tmp_path, *, total=40., size=2):
    ledger = TrancheLedger(tmp_path)
    ledger.initialize(total_gpu_h=total, L_cap_gpu_h=.01, evaluation_tranche_size=size,
                      target_profile_sha256=digest("target"), evaluator_profile_sha256=digest("L"))
    ledger.qualify_evaluator(receipt_sha256=digest("qualification"), healthy=True)
    return ledger


def finished_batch(ledger, bid, first, *, finals=4, strict=0, outputs=None):
    """A closed launch whose initial L completed; the first ``strict`` of them are strict."""
    ledger.reserve_wave(request_id=f"wave:{bid}", launches=[{
        "candidate_id": bid, "native_cap_gpu_h": .1, "lease_expires_at": 9e9,
        **({"native_max_outputs": outputs} if outputs else {})}])
    ledger.offer(bid, rows=[row(ledger, n) for n in range(first, first + finals)])
    ledger.charge_generation(bid, cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    oids = sorted((o for o in ledger.read()["obligations"].values() if o["batch_id"] == bid),
                  key=lambda o: o["source_ref"]["local_id"])
    for obligation in oids:
        complete(ledger, obligation["obligation_id"])
    return {o["obligation_id"] for o in oids[:strict]}  # complete() uses the obligation id as receipt id
