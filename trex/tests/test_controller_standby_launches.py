"""Admission and dispatch of ranked standby candidates when a GPU worker becomes free.

They are enabled only under the campaign decision rules (``a5x_decision_rules``).
"""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from trex import decision_rule_profiles
from trex.execution import control_actions as ca
from trex.execution.campaign_runtime import (BUDGET_BACKUP_INSTRUCTION, DECISION_INSTRUCTION, RANKED_DECISION_INSTRUCTION, decision_instruction,
                                             planner_decision_instruction, standby_slots_offered)
from trex.schemas import CandidateDecision, LaunchDecision, SupervisorOutput, to_jsonable
from trex.tests.fixtures.tranche_controller import bridge  # noqa: F401 - fixture used by obs
from trex.tests.fixtures.campaign_control import action, built, campaign, launch  # noqa: F401
from trex.tests.fixtures.observations_request_lifecycle import obs  # noqa: F401
from trex.tests.fixtures.tranche_loop_async import harness  # noqa: F401


@pytest.fixture
def a5x(monkeypatch):
    monkeypatch.setattr(decision_rule_profiles, 'a5x_decision_rules', lambda: True)


def test_instruction_without_standby_and_standby_text_is_constant_per_count(a5x):
    assert decision_instruction() == decision_instruction(0) == RANKED_DECISION_INSTRUCTION + BUDGET_BACKUP_INSTRUCTION
    text = decision_instruction(3)
    assert text.startswith(RANKED_DECISION_INSTRUCTION) and 'up to 3 additional GPU workers' in text
    assert "Deferred continues precede independently funded rankings" in text
    assert decision_instruction(3) == text


def test_budget_backups_are_offered_without_standby_under_the_shared_rules_only(monkeypatch):
    """Without standby (one GPU worker) the a5x rules admit a lower-ranked continue after a budget
    refusal, so the instruction says so; target_frame rejects any continue beyond dispatch_slots."""
    monkeypatch.setattr(decision_rule_profiles, 'a5x_decision_rules', lambda: True)
    text = decision_instruction(0)
    assert text.endswith('you may continue lower-ranked candidates beyond dispatch_slots as budget backups.')
    assert standby_slots_offered(text) == 0 and planner_decision_instruction(text) is None
    assert BUDGET_BACKUP_INSTRUCTION not in decision_instruction(1)
    monkeypatch.setattr(decision_rule_profiles, 'a5x_decision_rules', lambda: False)
    assert decision_instruction(0) == DECISION_INSTRUCTION


def test_standby_slots_are_gpu_workers_minus_one_under_the_shared_rules_only(monkeypatch):
    from trex.controller import _standby_slots
    pool = [SimpleNamespace(gpu_id=g) for g in (0, 1, 2, 3)] + [SimpleNamespace(gpu_id='cpu')]
    monkeypatch.setattr(decision_rule_profiles, 'a5x_decision_rules', lambda: True)
    assert _standby_slots(pool) == 3 and _standby_slots(pool[:1]) == 0
    assert _standby_slots(pool, asynchronous=False) == 0  # sync planning never has one in flight
    monkeypatch.setattr(decision_rule_profiles, 'a5x_decision_rules', lambda: False)
    assert _standby_slots(pool) == 0


from trex.tests.fixtures.controller_standby_launches import _supervisor, _two_ranked  # noqa: F401


def test_standby_keeps_ranked_not_dispatched_continues_in_rank_order(obs, a5x):
    adapter, evidence, first, extra, proposals, decisions, result = _two_ranked(obs)
    sup = _supervisor(proposals, decisions)
    kept = ca.standby_launches(result, sup, [first, extra], context=evidence.task_context, tick_id='t',
                               decision_id='tick:t', limit=3)
    assert [item.candidate.candidate_id for item in kept] == [extra.candidate_id]
    assert kept[0].action is proposals[1] and kept[0].decision.global_rank == 2
    assert ca.standby_launches(result, sup, [first, extra], context=evidence.task_context, tick_id='t',
                               decision_id='tick:t', limit=0) == ()
    # A ranked candidate without a continue is never standby.
    no_continue = _supervisor(proposals[:1], decisions)
    assert ca.standby_launches(result, no_continue, [first, extra], context=evidence.task_context, tick_id='t',
                               decision_id='tick:t', limit=3) == ()
    assert extra.candidate_id not in adapter.ledger.read()['batches']


def test_apply_standby_commits_its_own_decision_and_matching_launch(obs, a5x):
    from trex.identity import digest
    adapter, evidence, first, extra, proposals, decisions, result = _two_ranked(obs)
    (item,) = ca.standby_launches(result, _supervisor(proposals, decisions), [first, extra],
                                  context=evidence.task_context, tick_id='t', decision_id='tick:t', limit=3)
    launch_row = ca.apply_standby(adapter, item)
    assert launch_row == LaunchDecision(f'dispatch:t:{extra.candidate_id}', 't', extra.candidate_id, 'selected',
                                        'explore', None)
    state = adapter.ledger.read()
    batch = state['batches'][extra.candidate_id]
    decision_id = f'tick:t:standby:{extra.candidate_id}'
    assert batch['wave_request_id'] == decision_id and batch['dispatch_state'] == 'reserved'
    assert digest(batch['approved_launch']) == digest(to_jsonable(launch_row))
    record = state['scientific_decisions'][decision_id]
    assert record['approved_candidate_ids'] == [extra.candidate_id]
    assert record['launch_expectations'][extra.candidate_id]['reasoning_trace'] == 'next free worker'
    # The original decision still records it as ranked-not-dispatched. Committing the same continue
    # again is an idempotent replay of its request id: nothing is reserved twice.
    assert state['scientific_decisions']['tick:t']['approved_candidate_ids'] == [first.candidate_id]
    assert ca.apply_standby(adapter, replace(item, decision_id='tick:t:again')) == launch_row
    after = adapter.ledger.read()
    assert after['batches'] == state['batches'] and after['rounds'] == state['rounds']


def test_apply_standby_runs_the_current_checks(obs, a5x):
    adapter, evidence, first, extra, proposals, decisions, result = _two_ranked(obs)
    (item,) = ca.standby_launches(result, _supervisor(proposals, decisions), [first, extra],
                                  context=evidence.task_context, tick_id='t', decision_id='tick:t', limit=3)
    adapter.ledger._mutate('fixture_stop', {}, lambda state: state.update(scientific_stop_requested=True))
    with pytest.raises(ca.ActionRejected) as error:
        ca.apply_standby(adapter, item)
    assert error.value.code == 'campaign_stopped'
    assert extra.candidate_id not in adapter.ledger.read()['batches']
    # The refusal reaches the next decision like any transaction rejection.
    (row,) = ca.load_rejections(adapter)
    assert (row['code'], row['stage'], row['decision_id']) == (
        'campaign_stopped', 'transaction', f'tick:t:standby:{extra.candidate_id}')
    assert row['source_snapshot_id'] == evidence.task_context['snapshot_id']


@pytest.mark.parametrize('slots,first_over_budget,approve_second', [
    (1, False, True), (1, True, True), (2, False, True), (2, False, False),
])
def test_live_tick_commits_only_affordable_continues_in_rank_order(campaign, monkeypatch, a5x, slots, first_over_budget, approve_second):
    from trex import live_tick
    from trex.planner import _materialize_cards
    from trex.schemas import PlannerOutput, SupervisorDecision
    from trex.tests.fixtures.campaign_control import card
    (adapter, _) = campaign
    seen = {}

    def planner(evidence, **kwargs):
        assert evidence.task_context['idle_worker_gpus'] == slots
        obj = card(evidence)
        obj['proposals'] = [{**obj['proposals'][0], 'config_delta': {'num_sequences': n}} for n in (2, 3)]
        cards = _materialize_cards({'abstain': False, 'confidence': 0.4, 'cards': [obj], 'rationale': 'fixture'},
                                   target_id=evidence.target_id, tick_id=1)
        return PlannerOutput(True, False, None, cards, 'fixture', '{}', {'resolved_model_status': 'verified'})

    def supervisor(evidence, hypotheses, candidates, **kwargs):
        seen['supervisor_calls'] = seen.get('supervisor_calls', 0) + 1
        assert evidence.task_context['idle_worker_gpus'] == slots
        seen['instruction'] = evidence.task_context['decision_instruction']
        seen['ids'] = [c.candidate_id for c in candidates]
        decisions = [CandidateDecision(c.candidate_id, 'explore', ['evidence'], i + 1, f'rank {i + 1}')
                     for i, c in enumerate(candidates)]
        return SupervisorOutput(True, False, None, {'explore': 1.0, 'exploit': 0.0, 'rescue': 0.0}, decisions,
                                'fixture', '{}', {'resolved_model_status': 'verified'},
                                [action(evidence, c, budget=100 if first_over_budget and i == 0 else 0.1)
                                 for i, c in reversed(list(enumerate(candidates))) if i == 0 or approve_second])
    monkeypatch.setattr(live_tick, 'call_planner', planner)
    monkeypatch.setattr(live_tick, 'call_supervisor', supervisor)
    summary = live_tick.run_live_tick(adapter.archive, adapter.target, tick_id='tick001', tick_id_int=1,
                                      elapsed_wall_h=0.01, remaining_wall_h=1, available_slots_override=slots,
                                      current_work={'observed_at': 100., 'items': {}, 'idle_worker_gpus': slots},
                                      standby_slots=3)
    assert 'up to 3 additional GPU workers' in seen['instruction'] and len(seen['ids']) == 2
    assert seen['supervisor_calls'] == 1
    selected = seen['ids'][int(first_over_budget)]
    state = adapter.ledger.read()
    if slots == 2:
        expected = seen['ids'] if approve_second else seen['ids'][:1]
        assert state['scientific_decisions']['tick:tick001']['approved_candidate_ids'] == expected
        assert set(state['batches']) & set(seen['ids']) == set(expected)
        assert [row.candidate_id for row in adapter.archive.iter_records(LaunchDecision)] == expected
        assert not summary.get('standby_launches')
        return
    assert state['scientific_decisions']['tick:tick001']['approved_candidate_ids'] == [selected]
    assert set(state['batches']) & set(seen['ids']) == {selected}
    assert [row.candidate_id for row in adapter.archive.iter_records(LaunchDecision)] == [selected]
    if first_over_budget:
        assert not summary.get('standby_launches')
        [receipt] = ca.load_rejections(adapter)
        assert (receipt['code'], receipt['subject_ref']['local_id']) == ('resource_ceiling', seen['ids'][0])
        return
    (item,) = summary['standby_launches']
    assert item.candidate.candidate_id == seen['ids'][1] and item.decision_id == 'tick:tick001'
    (record,) = list(adapter.archive.iter_records(SupervisorDecision))
    assert record.selector_debug['standby_candidate_ids'] == [seen['ids'][1]]
    ca.apply_standby(adapter, item)
    assert seen['ids'][1] in adapter.ledger.read()['batches']


def test_without_standby_a_budget_refusal_launches_the_next_continued_candidate(campaign, monkeypatch, a5x):
    """One GPU worker: the instruction offers budget backups, and the rank-2 continue beyond
    dispatch_slots launches when the rank-1 continue is refused for budget."""
    from trex import live_tick
    from trex.planner import _materialize_cards
    from trex.schemas import PlannerOutput
    from trex.tests.fixtures.campaign_control import card
    (adapter, _) = campaign
    seen = {}

    def planner(evidence, **kwargs):
        obj = card(evidence)
        obj['proposals'] = [{**obj['proposals'][0], 'config_delta': {'num_sequences': n}} for n in (2, 3)]
        cards = _materialize_cards({'abstain': False, 'confidence': 0.4, 'cards': [obj], 'rationale': 'fixture'},
                                   target_id=evidence.target_id, tick_id=1)
        return PlannerOutput(True, False, None, cards, 'fixture', '{}', {'resolved_model_status': 'verified'})

    def supervisor(evidence, hypotheses, candidates, **kwargs):
        seen['instruction'] = evidence.task_context['decision_instruction']
        seen['ids'] = [c.candidate_id for c in candidates]
        decisions = [CandidateDecision(c.candidate_id, 'explore', ['evidence'], i + 1, f'rank {i + 1}')
                     for i, c in enumerate(candidates)]
        return SupervisorOutput(True, False, None, {'explore': 1.0, 'exploit': 0.0, 'rescue': 0.0}, decisions,
                                'fixture', '{}', {'resolved_model_status': 'verified'},
                                [action(evidence, c, budget=100 if i == 0 else 0.1) for i, c in enumerate(candidates)])
    monkeypatch.setattr(live_tick, 'call_planner', planner)
    monkeypatch.setattr(live_tick, 'call_supervisor', supervisor)
    live_tick.run_live_tick(adapter.archive, adapter.target, tick_id='tick002', tick_id_int=1, elapsed_wall_h=0.01,
                            remaining_wall_h=1, available_slots_override=1, standby_slots=0)
    assert seen['instruction'] == RANKED_DECISION_INSTRUCTION + BUDGET_BACKUP_INSTRUCTION and len(seen['ids']) == 2
    state = adapter.ledger.read()
    assert state['scientific_decisions']['tick:tick002']['approved_candidate_ids'] == [seen['ids'][1]]
    [receipt] = ca.load_rejections(adapter)
    assert (receipt['code'], receipt['subject_ref']['local_id']) == ('resource_ceiling', seen['ids'][0])


def test_loop_passes_standby_slots_only_under_the_shared_rules(harness, monkeypatch):
    from trex import controller
    from trex.tests.fixtures.tranche_loop_async import _finish, _occupy
    seen = []
    inner = controller.run_live_tick
    monkeypatch.setattr(controller, 'run_live_tick',
                        lambda *a, **kw: seen.append((kw.get('available_slots_override'), kw.get('standby_slots')))
                        or inner(*a, **kw))
    monkeypatch.setattr(controller, '_should_pause_initial_no_evidence_prefetch', lambda **kw: False)
    harness.calls['outcome'] = 'nothing'
    harness.release.set()
    for rules in (False, True):
        monkeypatch.setattr(decision_rule_profiles, 'a5x_decision_rules', lambda rules=rules: rules)
        loop = harness.make()
        for index, slot in enumerate(loop.pool):
            _occupy(slot, f'running:{index}')
        assert loop._start_planning(0.1, {})
        _finish(loop)
    # The allowance is unchanged (one lookahead); only the standby count is added.
    assert seen == [(1, None), (1, 1)]


def test_backfill_can_trigger_planning_without_inflating_standby(harness, monkeypatch, a5x):
    from trex import controller
    from trex.tests.fixtures.tranche_loop_async import _finish, _occupy

    loop = harness.make()
    _occupy(loop.pool[0], 'backfill', tranche_obligation_id='backfill')
    loop.tranches.backfill_running = {'backfill'}
    _occupy(loop.pool[1], 'short')
    loop.pool[1].cand.method_family = 'short_family'
    loop.family_runtime_s['short_family'] = [5.]
    loop.decision_seconds.append(30.)
    seen = []
    monkeypatch.setattr(controller, '_should_pause_initial_no_evidence_prefetch', lambda **kw: False)
    monkeypatch.setattr(controller, 'run_live_tick',
                        lambda *a, **kw: seen.append((kw['available_slots_override'], kw['standby_requested'])) or {})
    assert loop._start_planning(0.1, {})
    _finish(loop)
    assert seen == [(1, 0)]  # Only the short job is expected to free a physical worker.


class _Loop(SimpleNamespace):
    def _gpu_pending(self):
        return list(self.pending)

    def _dispatch_pending(self):
        self.dispatched.extend(self.pending)


class _TestPool(list):
    def first(self):
        return self[0]

    def discard(self, item):
        self.remove(item)

    def prune(self, state):
        pass


def _loop(tmp_path, *, free, busy_runner=True, pending=(), standby=('a', 'b', 'c')):
    items = [SimpleNamespace(candidate=SimpleNamespace(candidate_id=c), tick_id='tick001', tier='continued',
                             decision=SimpleNamespace(global_rank=i + 2)) for i, c in enumerate(standby)]
    pool = [SimpleNamespace(gpu_id=g, busy=g >= free) for g in range(4)]
    appended = []
    return _Loop(ready_pool=_TestPool(items), repeat_evidence=None, last_repeat_anchor=None, runner=SimpleNamespace(busy=busy_runner, job={'tick_id': 'tick002'}, _outcome=None), llm_stop=None,
                 tranches=SimpleNamespace(adaptive=True, ledger=SimpleNamespace(_read_view=lambda: {'evaluator_health': 'healthy'})), pool=pool, pending=list(pending), dispatched=[],
                 archive=SimpleNamespace(root=tmp_path, append=appended.append), appended=appended)


@pytest.fixture
def commits(monkeypatch):
    from trex.execution import provider_budget
    monkeypatch.setattr(provider_budget.ProviderBudget, '__init__', lambda self, root: None)
    monkeypatch.setattr(provider_budget.ProviderBudget, 'exhausted', lambda self: False)
    from trex.execution import campaign_runtime
    def project(adapter, pending, *, candidate_ids):
        fake.projections.append(tuple(candidate_ids))
        pending.extend(candidate_ids)
    monkeypatch.setattr(campaign_runtime, 'queue_approved_generation', project)
    calls = []

    def fake(adapter, item):
        calls.append(item.candidate.candidate_id)
        if item.candidate.candidate_id == 'a' and getattr(fake, 'refuse_a', False):
            raise ca.ActionRejected('resource_ceiling', 'fixture')
        return SimpleNamespace(candidate_id=item.candidate.candidate_id)
    fake.projections = []
    monkeypatch.setattr(ca, 'apply_standby', fake)
    return fake, calls


def test_free_workers_take_standby_during_and_between_decisions(tmp_path, commits):
    from trex.controller import _TrancheLoop
    fake, calls = commits
    loop = _loop(tmp_path, free=2)
    _TrancheLoop._dispatch_standby(loop)
    assert calls == ['a', 'b'] and loop.pending == ['a', 'b'] and loop.dispatched == ['a', 'b']
    assert fake.projections == [('a', 'b')]
    assert [item.candidate.candidate_id for item in loop.ready_pool] == ['c']
    idle = _loop(tmp_path, free=2, busy_runner=False)
    _TrancheLoop._dispatch_standby(idle)
    assert idle.pending == ['a', 'b'] and len(idle.ready_pool) == 1


def test_queued_work_goes_first_and_a_refusal_drops_only_that_standby(tmp_path, commits):
    from trex.controller import _TrancheLoop
    fake, calls = commits
    queued = _loop(tmp_path, free=1, pending=('approved',))
    _TrancheLoop._dispatch_standby(queued)
    assert calls == [] and queued.pending == ['approved']
    fake.refuse_a = True
    loop = _loop(tmp_path, free=1)
    _TrancheLoop._dispatch_standby(loop)
    assert calls == ['a', 'b'] and loop.pending == ['b']
    assert [item.candidate.candidate_id for item in loop.ready_pool] == ['c']


def test_standby_survives_evaluator_outage_and_restart(obs, a5x):
    from trex.controller import _TrancheLoop
    from trex.execution.provider_budget import ProviderBudget
    from trex.execution.ready_pool import ReadyPool
    from trex.identity import digest

    adapter, evidence, first, waiting, proposals, decisions, result = _two_ranked(obs)
    (item,) = ca.standby_launches(result, _supervisor(proposals, decisions), [first, waiting],
                                  context=evidence.task_context, tick_id="t", decision_id="tick:t", limit=3)
    root = adapter.archive.root
    ProviderBudget(root).initialize(dict(max_attempts=10, max_output_tokens_per_call=200, max_prompt_bytes=10000))
    loop = _loop(root, free=1)
    loop.tranches = adapter
    loop.ready_pool = ReadyPool(root)
    signature = loop.ready_pool.stage([item])
    loop.ready_pool.recover({"scientific_decisions": {item.decision_id: {"ready_pool_sha256": signature}}})

    adapter.ledger.qualify_evaluator(receipt_sha256=digest("outage"), healthy=False)
    _TrancheLoop._dispatch_standby(loop)
    assert loop.ready_pool.first() == item and not loop.pending
    # Also exercise the barrier appearing inside the ledger transaction.
    assert ca.apply_standby(adapter, item) is None
    assert not ca.load_rejections(adapter)
    assert waiting.candidate_id not in adapter.ledger.read()["batches"]

    loop.ready_pool = ReadyPool(root)
    loop.ready_pool.recover(adapter.ledger.read())
    adapter.ledger.qualify_evaluator(receipt_sha256=digest("restored"), healthy=True)
    _TrancheLoop._dispatch_standby(loop)
    assert loop.dispatched == [waiting.candidate_id]
    assert adapter.ledger.read()["batches"][waiting.candidate_id]["dispatch_state"] == "reserved"
    loop.pending.clear()
    loop.ready_pool = ReadyPool(root)
    _TrancheLoop._dispatch_standby(loop)
    assert not loop.ready_pool and loop.dispatched == [waiting.candidate_id]


def test_planning_completion_refreshes_persisted_offers_even_after_an_error(monkeypatch):
    from trex import controller
    from trex.execution import campaign_runtime

    refreshed = []
    queue = SimpleNamespace(path=SimpleNamespace(exists=lambda: True), recover=lambda state: refreshed.append(True))
    loop = SimpleNamespace(ready_pool=queue, tranches=SimpleNamespace(ledger=SimpleNamespace(_read_view=dict)), llm_stop='stopped', pending=[],
                           archive=None, guards=None)
    monkeypatch.setattr(campaign_runtime, 'mark_review_attempt', lambda *a, **k: None)
    review = {'kind': 'review', 'tick_id': 'tick003_control', 'batch_ids': [], 'signatures': {}}
    loop.runner = SimpleNamespace(collect=lambda: (review, {'valid': True}, None))
    controller._TrancheLoop._collect_decision(loop)
    assert not refreshed
    planning = {'kind': 'planning', 'tick_id': 'tick004', 'folded_review': [], 'signatures': {}}
    loop.runner = SimpleNamespace(collect=lambda: (planning, {}, None))
    controller._TrancheLoop._collect_decision(loop)
    assert refreshed == [True]
    loop.runner = SimpleNamespace(collect=lambda: (planning, None, RuntimeError('tick failed')))
    monkeypatch.setattr(controller, '_record_controller_error', lambda *a, **k: None)
    monkeypatch.setattr(controller, '_context_integrity_stop', lambda *a, **k: 'stop')
    loop.consecutive_tick_errors = 0
    controller._TrancheLoop._collect_decision(loop)
    assert refreshed == [True, True]


def test_one_repeat_fills_only_a_remaining_slot_and_is_visible_in_pending(tmp_path, commits, monkeypatch):
    from trex.controller import _TrancheLoop
    from trex.execution import idle_fill, su_repeat

    loop = _loop(tmp_path, free=2, busy_runner=False, standby=('granted',))
    loop.repeat_evidence = (SimpleNamespace(tick_id='tick005', su_anchor_result_id='SU-founder'), 'SU-founder')
    seen = []
    def repeat(adapter, evidence, *, tick_id):
        seen.append((evidence.su_anchor_result_id, tick_id))
        return SimpleNamespace(candidate_id='new-draw')
    monkeypatch.setattr(su_repeat, 'try_su_repeat', repeat)
    monkeypatch.setattr(idle_fill, 'try_idle_fill', lambda adapter, evidence, *, tick_id: None)
    _TrancheLoop._dispatch_standby(loop)
    assert loop.dispatched == ['granted', 'new-draw']
    loop.pending.clear()
    _TrancheLoop._dispatch_standby(loop)
    assert seen == [('SU-founder', 'tick005')]


# --------------------------------------------------------------- standby edge cases

def test_a_returned_decision_is_collected_before_selecting_standby(tmp_path, commits):
    from trex.controller import _TrancheLoop
    _, calls = commits
    loop = _loop(tmp_path, free=2)
    loop.runner._outcome = ({}, None)  # the next decision returned; collection is pending
    _TrancheLoop._dispatch_standby(loop)
    assert calls == [] and loop.pending == [] and len(loop.ready_pool) == 3


def test_cpu_native_candidates_never_become_standby(obs, a5x):
    adapter, evidence, first, extra, proposals, decisions, result = _two_ranked(obs)
    context = {**evidence.task_context, 'capabilities': {**evidence.task_context['capabilities'],
               extra.method_family: {**evidence.task_context['capabilities'][extra.method_family],
                                     'native_setup': {'native_resource': 'cpu'}}}}
    assert ca.standby_launches(result, _supervisor(proposals, decisions), [first, extra], context=context,
                               tick_id='t', decision_id='tick:t', limit=3) == ()


def test_reporting_resolves_a_committed_standby_to_its_own_decision(obs, a5x):
    from trex.reporting.control import application
    adapter, evidence, first, extra, proposals, decisions, result = _two_ranked(obs)
    (item,) = ca.standby_launches(result, _supervisor(proposals, decisions), [first, extra],
                                  context=evidence.task_context, tick_id='t', decision_id='tick:t', limit=3)
    call = {'role': 'supervisor', 'tick_id': 't'}
    before = application(call, proposals[1], adapter.ledger.read()['scientific_decisions'], adapter.origin)
    assert before['response']['status'] == 'ranked_not_dispatched'
    ca.apply_standby(adapter, item)
    after = application(call, proposals[1], adapter.ledger.read()['scientific_decisions'], adapter.origin)
    assert after['decision_id'] == f'tick:t:standby:{extra.candidate_id}' and after['response']['approved'] is True


def test_recent_episodes_count_planning_decisions_not_standby_commits():
    from trex.decision_memory import working_episodes
    capsules = []
    for n in range(20):
        capsules.append({'decision_id': f'tick:tick{n:03d}', 'status': 'resolved',
                         'has_execution_or_measurement_failure': False, 'families': []})
        capsules += [{'decision_id': f'tick:tick{n:03d}:standby:c{n}{k}', 'status': 'resolved',
                      'has_execution_or_measurement_failure': False, 'families': []} for k in range(3)]
    shown = {item['decision_id'].split(':standby:')[0] for item in working_episodes(capsules, limit=16)['items']}
    assert shown == {f'tick:tick{n:03d}' for n in range(4, 20)}
