"""Fixtures and helpers that ``test_simple_controller_cutoff.py`` shares with other test modules."""

from dataclasses import replace
from trex.tests.fixtures.campaign_control import bridge


def queued_evaluation(bridge):
    from trex.tests.fixtures.tranche_controller import add_final
    adapter, original, pdb = bridge
    candidate = replace(original, candidate_id="pending-native")
    adapter.archive.append(candidate)
    adapter.reserve_candidates([candidate], request_id="pending-wave")
    add_final((adapter, candidate, pdb), rid="pending-final")
    adapter.observe_generation(candidate, cumulative_gpu_h=.001, final=True)
