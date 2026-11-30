"""Standby cards are asked for the GPU workers expected to free while a decision is made."""
import pytest

from trex.controller import _median, _standby_requested
from trex.execution.campaign_runtime import PLANNER_STANDBY_INSTRUCTION, decision_instruction

NOW = 10_000.0
# Complexa runs about 280 s in this run; a decision takes about 250 s.
RUNTIMES = {"complexa_beam": 280.0, "bindcraft": 3600.0}


def requested(running, *, decision_s=250.0, free_slots=1, pending_count=0, refill_n=1, standby_slots=2):
    return _standby_requested(running=running, decision_s=decision_s, family_runtime_s=RUNTIMES,
                              free_slots=free_slots, pending_count=pending_count, refill_n=refill_n,
                              standby_slots=standby_slots, now=NOW)


def test_running_launches_that_finish_within_the_decision_are_requested():
    # 3 workers: one free (refill 1); two Complexa launches started 200 s and 60 s ago
    # finish in 80 s and 220 s, both before the 250 s decision ends.
    assert requested([("complexa_beam", NOW - 200), ("complexa_beam", NOW - 60)]) == 2


def test_a_launch_that_outlasts_the_decision_is_not_requested():
    # Started 10 s ago: 270 s left > 250 s.
    assert requested([("complexa_beam", NOW - 200), ("complexa_beam", NOW - 10)]) == 1
    # A long family never frees within the decision.
    assert requested([("bindcraft", NOW - 600)]) == 0


def test_unknown_runtime_or_decision_time_requests_nothing():
    assert requested([("proteinmpnn_redesign", NOW - 200)]) == 0  # no finished launch of that family yet
    assert requested([("complexa_beam", NOW - 200)], decision_s=None) == 0  # no decision finished yet


def test_queued_and_lookahead_launches_take_freeing_workers_first():
    # No free worker: the one lookahead launch takes the first worker that frees.
    running = [("complexa_beam", NOW - 200)] * 3
    assert requested(running, free_slots=0, refill_n=1) == 2
    # One free worker but one launch already queued: refill would be 0, nothing left over.
    assert requested(running[:2], free_slots=1, pending_count=1, refill_n=0) == 2
    assert requested(running[:2], free_slots=1, pending_count=3, refill_n=0) == 0


def test_bounded_by_the_standby_slots():
    running = [("complexa_beam", NOW - 200)] * 3
    assert requested(running, free_slots=0, refill_n=1, standby_slots=1) == 1
    assert requested(running, standby_slots=0) == 0


def test_median():
    assert _median([]) is None
    assert _median([3.0, 1.0, 2.0]) == 2.0
    assert _median([4.0, 1.0, 2.0, 3.0]) == 2.5


@pytest.mark.parametrize("n", [1, 3])
def test_both_instructions_cite_the_per_tick_count(n):
    supervisor = decision_instruction(n)
    planner = PLANNER_STANDBY_INSTRUCTION.format(n=n)
    for text in (supervisor, planner):
        assert "task_context.standby_requested" in text
        assert str(n) in text  # the run constant; the per-tick count is not in the static text


from trex import decision_rule_profiles  # noqa: E402
from trex.tests.fixtures.campaign_control import action, campaign  # noqa: E402,F401
from trex.tests.fixtures.tranche_controller import bridge  # noqa: E402,F401


@pytest.fixture
def a5x(monkeypatch):
    monkeypatch.setattr(decision_rule_profiles, 'a5x_decision_rules', lambda: True)


@pytest.mark.parametrize('standby_slots,asked,shown', [(2, 2, 2), (2, 5, 2), (0, 2, None)])
def test_both_roles_see_the_per_tick_count_only_when_standby_is_offered(campaign, monkeypatch, a5x,
                                                                        standby_slots, asked, shown):
    from trex import live_tick
    from trex.planner import _materialize_cards
    from trex.schemas import PlannerOutput, SupervisorOutput
    from trex.tests.fixtures.campaign_control import card
    (adapter, _) = campaign
    seen = {}

    def planner(evidence, **kwargs):
        seen['planner'] = evidence.task_context.get('standby_requested')
        cards = _materialize_cards({'abstain': False, 'confidence': 0.4, 'cards': [card(evidence)],
                                    'rationale': 'fixture'}, target_id=evidence.target_id, tick_id=1)
        return PlannerOutput(True, False, None, cards, 'fixture', '{}', {'resolved_model_status': 'verified'})

    def supervisor(evidence, hypotheses, candidates, **kwargs):
        seen['supervisor'] = evidence.task_context.get('standby_requested')
        return SupervisorOutput(True, True, 'fixture abstain', {'explore': 1.0, 'exploit': 0.0, 'rescue': 0.0},
                                [], 'fixture', '{}', {'resolved_model_status': 'verified'}, [])
    monkeypatch.setattr(live_tick, 'call_planner', planner)
    monkeypatch.setattr(live_tick, 'call_supervisor', supervisor)
    live_tick.run_live_tick(adapter.archive, adapter.target, tick_id='tick001', tick_id_int=1, elapsed_wall_h=0.01,
                            remaining_wall_h=1, available_slots_override=1, standby_slots=standby_slots,
                            standby_requested=asked)
    assert seen == {'planner': shown, 'supervisor': shown}
