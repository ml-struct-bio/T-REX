"""Fixtures and helpers that ``test_simple_controller_goal_budget.py`` shares with other test modules."""

from trex.tests.fixtures.sequence_tranches import make_ledger


def shared_ledger(tmp_path):
    ledger = make_ledger(tmp_path, total=10.)
    ledger.configure_ph({'scope': 'campaign', 'gpu_h': 10., 'max_gpu_fraction': 1.,
                         'cpu_core_h': 100., 'total_cpu_core_h': 100.}, L_cpu_threads=4)
    return ledger
