"""Fixtures and helpers that ``test_tranche_controller_action_failures.py`` shares with other test modules."""

from trex.decision_rule_profiles import a5x_decision_rules
from trex.tests.fixtures.sequence_tranches import make_ledger, reserve, row


def fail(ledger, oid, token, failure_class, reason='fixture failure'):
    ledger.claim_evaluation(oid, token=token)
    ledger.finish_evaluation(oid, token=token, cumulative_gpu_h=0.001, failure_reason=reason, failure_class=failure_class)


def one_obligation(tmp_path, **kwargs):
    ledger = make_ledger(tmp_path)
    ledger.configure_evaluator_outage(consecutive_failures=kwargs.pop('threshold', 1), source='config')
    reserve(ledger)
    ledger.offer('g', rows=[row(ledger, n) for n in range(kwargs.pop('n', 1))])
    ledger.charge_generation('g', cumulative_gpu_h=0.01, final=True, full_launch_evaluation=a5x_decision_rules())
    return (ledger, sorted(ledger.read()['obligations']))
