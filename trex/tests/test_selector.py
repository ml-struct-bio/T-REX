"""Selector configuration, plus the evidence and decision stubs other test modules import.

The retired cost-penalty, high-cost-cap and mode-quota heuristics were removed with their
tests; launches follow ``campaign_contract.select_launches`` (tested with the campaign contract).
"""
from __future__ import annotations
import dataclasses
from trex.schemas import CandidateDecision
from trex.selector import SelectorConfig


def test_selector_config_holds_only_the_slot_count_and_the_recent_started_window():
    assert [f.name for f in dataclasses.fields(SelectorConfig)] == ['available_slots', 'mode_window_k']
    assert (SelectorConfig().available_slots, SelectorConfig().mode_window_k) == (3, 10)


from trex.tests.fixtures.selector import _sup_decision, _evidence  # noqa: F401


