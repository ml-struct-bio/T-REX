"""Tranche action failure boundaries: typed rejections, barrier liveness, retry/quarantine, stale subjects.

Fixtures are CPU-only ledgers/controllers; no predictor, provider or GPU is involved.
"""
from trex.decision_rule_profiles import a5x_decision_rules
import json
import time
import types
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import pytest
from trex import campaign_contract
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import ActionRejected, apply_actions, load_rejections
from trex.execution.tranches import ReservationRejected, TrancheLedger
from trex.identity import RecordRef, archive_uuid, digest
from trex.schemas import CandidateDecision, LaunchDecision, PlannerOutput, ResultRecord, SupervisorOutput
from trex.tests.fixtures.campaign_control import action, built, campaign, card, launch
from trex.tests.fixtures.sequence_tranches import complete, drain, make_ledger, reserve, row
from trex.tests.fixtures.tranche_controller import add_final, bridge

from trex.tests.fixtures.tranche_controller_action_failures import fail, one_obligation  # noqa: F401


@pytest.mark.parametrize('failure_class', ['identity', 'receipt', 'mapping', 'input_invalid', 'evaluator_identity', None])
def test_nontransient_failure_is_terminal_without_retry(tmp_path, failure_class):
    (ledger, (oid,)) = one_obligation(tmp_path, threshold=5)
    ledger.claim_evaluation(oid, token='t0')
    ledger.finish_evaluation(oid, token='t0', cumulative_gpu_h=0.001, failure_reason='ValueError: AF2 identity mismatch', **{'failure_class': failure_class} if failure_class else {})
    obs = ledger.read()['obligations'][oid]
    assert obs['status'] == 'incomplete' and len(obs['attempts']) == 1
    assert obs['terminal_basis'] == 'nontransient_no_retry' and obs['reserved_gpu_h'] == 0
    assert obs['failure_class'] == (failure_class or 'unclassified')
    with pytest.raises(ValueError, match='not claimable'):
        ledger.claim_evaluation(oid, token='t1')

@pytest.mark.parametrize('failure_class', ['oom', 'timeout', 'process_exit', 'io', 'evaluator_infrastructure'])
def test_transient_failure_retries_exactly_once(tmp_path, failure_class):
    (ledger, (oid,)) = one_obligation(tmp_path, threshold=5)
    fail(ledger, oid, 't0', failure_class)
    assert ledger.read()['obligations'][oid]['status'] == 'queued'
    fail(ledger, oid, 't1', failure_class)
    obs = ledger.read()['obligations'][oid]
    assert obs['status'] == 'incomplete' and obs['terminal_basis'] == 'transient_retry_exhausted'
    with pytest.raises(ValueError, match='Unknown evaluation failure class'):
        ledger.finish_evaluation(oid, token='t1', cumulative_gpu_h=0.001, failure_reason='x', failure_class='bogus')

def test_auto_quarantine_requires_health_and_settled_reservation(tmp_path):
    (ledger, oids) = one_obligation(tmp_path, n=2, threshold=5)
    fail(ledger, oids[0], 'a', 'identity')
    complete(ledger, oids[1])
    assert ledger.barrier()['unquarantined_incomplete_ids'] == [oids[0]]
    ledger.qualify_evaluator(receipt_sha256=digest('outage'), healthy=False)
    assert ledger.auto_quarantine() == []
    ledger.qualify_evaluator(receipt_sha256=digest('fixed'), healthy=True)
    assert ledger.auto_quarantine() == [oids[0]]
    state = ledger.read()
    assert state['obligations'][oids[0]]['status'] == 'incomplete'
    assert state['obligations'][oids[0]]['quarantine']['mode'] == 'automatic'
    assert not ledger.barrier()['blocks_planning']
    assert ledger.auto_quarantine() == []
    summary = ledger.summary()['batches']['g']
    assert summary['incomplete'] == 1 and (not summary['tranche_evaluation_complete'])

def test_operator_quarantine_and_held_resolution_script(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location('tranche_operator', Path(__file__).resolve().parents[2] / 'scripts' / 'tranche_operator.py')
    operator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(operator)
    (ledger, oids) = one_obligation(tmp_path, n=2, threshold=5)
    fail(ledger, oids[0], 'a', 'receipt')
    ledger.claim_evaluation(oids[1], token='held')
    ledger.hold_uncertain_attempt(oids[1], reason='controller died before ack')
    assert operator.main(['--archive-root', str(tmp_path), 'quarantine', '--all-incomplete', '--reason', 'reviewed']) == 0
    assert ledger.read()['obligations'][oids[0]]['quarantine']['mode'] == 'operator'
    operator.main(['--archive-root', str(tmp_path), 'resolve-held', '--obligation-id', oids[1], '--charged-gpu-h', '.01', '--failure-class', 'process_exit', '--process-absence', 'node rebooted; no pid'])
    obs = ledger.read()['obligations'][oids[1]]
    assert obs['status'] == 'queued' and obs['attempts'][0]['failure_class'] == 'process_exit'
    assert len(list((tmp_path / 'operator_receipts').glob('*.json'))) == 2

def test_quarantine_is_not_a_supervisor_action():
    from trex.execution.control_actions import ACTIONS
    assert 'quarantine_and_continue' not in ACTIONS and len(ACTIONS) == 4

def test_consecutive_infrastructure_failures_degrade_and_success_recovers(tmp_path):
    (ledger, oids) = one_obligation(tmp_path, n=3, threshold=2)
    fail(ledger, oids[0], 'a', 'evaluator_infrastructure')
    assert ledger.read()['evaluator_health'] == 'healthy'
    fail(ledger, oids[1], 'b', 'oom')
    fail(ledger, oids[0], 'c', 'io')
    assert ledger.read()['evaluator_health'] == 'healthy'
    fail(ledger, oids[2], 'd', 'evaluator_infrastructure')
    state = ledger.read()
    assert state['evaluator_health'] == 'degraded' and state['evaluator_degraded']['streak'] == 2
    bar = ledger.barrier()
    assert bar['blocks_planning'] and bar['evaluator_health'] == 'degraded'
    with pytest.raises(ValueError, match='healthy evaluator'):
        reserve(ledger, 'g2')
    assert ledger.auto_quarantine() == []
    complete(ledger, oids[2])
    assert ledger.read()['evaluator_health'] == 'healthy'
    assert ledger.read()['evaluator_degraded']['recovered_at'] >= state['evaluator_degraded']['since']

def test_unconfigured_outage_threshold_fails_closed(bridge):
    (controller, _, _) = bridge
    policy = controller.ledger.read()['evaluator_outage_policy']
    assert policy == {'consecutive_infrastructure_failures': 1, 'source': 'default_fail_closed'}

def test_expired_reserved_wave_member_is_released_and_barrier_clears(tmp_path):
    """W=2, b waits, its lease expires before dispatch: b is released and the barrier clears."""
    from trex.execution.tranche_controller import TrancheController
    ledger = make_ledger(tmp_path)
    now = time.time()
    ledger.reserve_wave(request_id='wave1', launches=[{'candidate_id': 'a', 'native_cap_gpu_h': 0.1, 'lease_expires_at': now + 600}, {'candidate_id': 'b', 'native_cap_gpu_h': 0.1, 'lease_expires_at': now + 600}])
    ledger._mutate('pre_d_r2_lease', {}, lambda state: state['batches']['b'].pop('lease_set_at'))
    tc = object.__new__(TrancheController)
    tc.ledger = ledger
    cand = lambda cid: SimpleNamespace(candidate_id=cid, config_delta={})
    ledger.dispatch_generation('a', token='tok-a')
    pool = [SimpleNamespace(busy=True, cand=cand('a')), SimpleNamespace(busy=False, cand=None)]
    assert tc.defer_reason(pool, cand('b')) is None
    reserved_before = ledger.summary()['reserved_gpu_h']
    assert ledger.release_undispatchable(now=now + 10) == {}
    assert ledger.release_undispatchable(now=now + 601) == {'b': 'lease_expired_before_dispatch'}
    with pytest.raises(ValueError, match='already claimed or closed'):
        ledger.dispatch_generation('b', token='tok-b')
    ledger.charge_generation('a', cumulative_gpu_h=0.001, final=True, full_launch_evaluation=a5x_decision_rules())
    bar = ledger.barrier()
    assert not bar['blocks_planning'], bar
    summary = ledger.summary()
    assert summary['reserved_gpu_h'] < reserved_before and summary['reserved_gpu_h'] == 0
    b = summary['batches']['b']
    assert b['dispatch_state'] == 'released_unstarted' and b['release']['process_absence'] == 'never_dispatched'
    assert b['rounds'][0]['seal_reason'] == 'released_unstarted:lease_expired_before_dispatch'
    assert summary['spent_gpu_h'] == pytest.approx(0.001)
    reopened = TrancheLedger(tmp_path)
    assert reopened.release_undispatchable(now=now + 700) == {}

def test_queued_lease_starts_at_dispatch(tmp_path, monkeypatch):
    """Queue wait does not consume a lease; dispatch moves the expiry by the wait."""
    from trex.execution import tranches as ledger_module
    ledger = make_ledger(tmp_path)
    now = time.time()
    ledger.reserve_wave(request_id='wave1', launches=[{'candidate_id': 'q', 'native_cap_gpu_h': 0.1, 'lease_expires_at': now + 600}])
    approved = ledger.read()['batches']['q']
    assert approved['lease_set_at'] == pytest.approx(now, abs=5)
    assert ledger.release_undispatchable(now=now + 5000) == {}
    monkeypatch.setattr(ledger_module.time, 'time', lambda : approved['lease_set_at'] + 5000)
    ledger.dispatch_generation('q', token='tok-q')
    dispatched = ledger.read()['batches']['q']
    assert dispatched['lease_queue_shift_s'] == pytest.approx(5000)
    assert dispatched['lease_expires_at'] == pytest.approx(approved['lease_expires_at'] + 5000)
    assert ledger.lease('q')['lease_expires_at'] == dispatched['lease_expires_at']

@pytest.mark.parametrize('mode', ['raised', 'none', 'permanent'])
def test_generation_launch_failure_releases_claim(bridge, mode):
    from trex.execution.dispatch import PermanentDispatchSkip
    (controller, candidate, _) = bridge

    def launch_fn():
        if mode == 'raised':
            raise OSError('Popen failed: missing executable')
        if mode == 'permanent':
            raise PermanentDispatchSkip('deterministic precondition')
        return None
    if mode == 'none':
        assert controller.guarded_dispatch(candidate, launch_fn) is None
    else:
        with pytest.raises((OSError, PermanentDispatchSkip)):
            controller.guarded_dispatch(candidate, launch_fn)
    batch = controller.ledger.summary()['batches']['g']
    assert batch['dispatch_state'] == 'released_unstarted'
    assert controller.ledger.summary()['reserved_gpu_h'] == 0
    assert not controller.ledger.barrier()['blocks_planning']
    controller.assert_recovery_settled()

def test_permanent_skip_is_terminal_and_no_process_is_infrastructure(bridge):
    from trex.execution.dispatch import PermanentDispatchSkip
    (controller, candidate, _) = bridge
    add_final(bridge)
    add_final(bridge, 'r2', path=None, ordinal=1)
    controller.observe_generation(candidate, cumulative_gpu_h=0.001, final=True)
    first = controller.evaluation_candidates()[0]

    def skip():
        raise PermanentDispatchSkip('noncanonical binder residues')
    with pytest.raises(PermanentDispatchSkip):
        controller.guarded_dispatch(first, skip)
    obs = controller.ledger.read()['obligations'][first.config_delta['tranche_obligation_id']]
    assert obs['status'] == 'incomplete' and obs['failure_class'] == 'input_invalid'

def test_control_review_calls_only_on_change_or_ending_lease(tmp_path):
    """A due review reaches the LLM only when the running launch changed or its
    lease ends before the next review; a queued launch is not reviewed."""
    ledger = make_ledger(tmp_path)
    reserve(ledger, 'g')

    def schedule(state):
        state['batches']['g'].update(last_review_at=time.time() - 120, next_review_after_s=60)
    ledger._mutate('fixture_review', {}, schedule)
    adapter = SimpleNamespace(ledger=ledger)
    assert runtime.review_schedule(adapter, [SimpleNamespace(busy=False, cand=None)])["due"] == []
    ledger.dispatch_generation('g', token='tok')
    running = [SimpleNamespace(busy=True, cand=SimpleNamespace(candidate_id='g'), launched_at=time.time())]
    schedule_now = runtime.review_schedule(adapter, running)
    assert schedule_now['due'] == [] and schedule_now['unchanged'] == ['g']
    runtime.mark_review_attempt(adapter, ['g'], outcome='skipped_unchanged')
    assert runtime.review_schedule(adapter, running)["due"] == []
    ledger._mutate('fixture_review2', {}, schedule)
    ledger.offer('g', rows=[row(ledger, 1)])
    changed = runtime.review_schedule(adapter, running)
    assert changed['due'] == ['g'] and changed['signatures']['g'][0] == 1
    runtime.mark_review_attempt(adapter, ['g'], outcome='valid', signatures=changed['signatures'])
    ledger._mutate('fixture_review3', {}, schedule)
    assert runtime.review_schedule(adapter, running)['unchanged'] == ['g']
    ledger._mutate('fixture_ending', {}, lambda s: s['batches']['g'].update(lease_expires_at=time.time() + 30))
    assert runtime.review_schedule(adapter, running)["due"] == ['g']

def test_dispatch_order_L_then_paired_pilot_then_other(bridge):
    (controller, candidate, _) = bridge
    add_final(bridge)
    controller.observe_generation(candidate, cumulative_gpu_h=0.001, final=False)
    evaluation = controller.evaluation_candidates()[0]

    def mark_paired(state):
        state['batches']['pilot'] = {**state['batches']['g'], 'candidate_id': 'pilot', 'admission_mode': 'paired_block', 'round_ids': [], 'final_rows': [], 'observation_ids': [], 'batch_sealed': True}
    controller.ledger._mutate('fixture_pilot', {}, mark_paired)
    pilot = replace(candidate, candidate_id='pilot', method_family='proton_pottsmpnn_redesign')
    other = replace(candidate, candidate_id='other')
    by_id = {c.candidate_id: c for c in [candidate, evaluation, pilot, other]}
    pending = ['other', candidate.candidate_id, 'pilot', evaluation.candidate_id]
    pending.sort(key=controller.dispatch_order(by_id))
    assert pending[:2] == [evaluation.candidate_id, 'pilot']

def test_ph_reservation_fraction_cap_and_release(tmp_path):
    ledger = make_ledger(tmp_path)
    with pytest.raises(ValueError, match='0.1 worker GPU contract'):
        ledger.configure_ph({'gpu_h': 1.0, 'cpu_core_h': 8.0, 'total_cpu_core_h': 16.0, 'max_gpu_fraction': 0.11}, L_cpu_threads=4)
    ledger.configure_ph({'gpu_h': 1.0, 'cpu_core_h': 8.0, 'total_cpu_core_h': 16.0, 'max_gpu_fraction': 0.1}, L_cpu_threads=4)
    with pytest.raises(ReservationRejected, match='ceiling'):
        reserve(ledger, 'core', native_cap_gpu_h=9.9)
    assert ledger.read().get('ph_reservation_release') is None
    with pytest.raises(ValueError, match='Unknown pH reservation release reason'):
        ledger.release_ph_reservation(request_id='bad', reason='convenience', evidence_sha256=digest('x'))
    release = ledger.release_ph_reservation(request_id='r', reason='no_eligible_parent', evidence_sha256=digest('x'))
    assert release['released_unused_gpu_h'] == pytest.approx(1.0)
    reserve(ledger, 'core', native_cap_gpu_h=9.5)
    assert ledger.summary()['ph_reservation_release']['reason'] == 'no_eligible_parent'

def test_campaign_stop_returns_unused_ph_reservation(campaign):
    (adapter, evidence) = campaign
    adapter.ledger.configure_ph({'gpu_h': 0.5, 'cpu_core_h': 8.0, 'total_cpu_core_h': 16.0, 'max_gpu_fraction': 0.1}, L_cpu_threads=4)
    context = runtime.project(adapter, replace(evidence, task_context={}))
    current = replace(evidence, task_context=context)
    stop = action(current, None, verb='stop', kind='campaign', local=adapter.target.target_id)
    result = apply_actions(adapter, context, [stop], [], decision_id='stop')
    assert result.responses[stop['request_id']]['ph_reservation_release']['reason'] == 'generation_stopped'

def test_ph_lane_review_releases_only_with_explicit_basis(campaign):
    (adapter, evidence) = campaign
    adapter.ledger.configure_ph({'gpu_h': 0.5, 'cpu_core_h': 8.0, 'total_cpu_core_h': 16.0, 'max_gpu_fraction': 0.1}, L_cpu_threads=4)
    adapter.config = {**adapter.config, 'proton': {'limits': {}, 'L_cpu_threads': 4}}
    supply = {'lane_status': 'available', 'lane_reasons': [], 'admissions': [], 'supply_summary': {'PH_admissible_parents': {'value': 0, 'status': 'measured', 'by_admission_status': {'review_required': 0}}}}
    context = {**evidence.task_context, 'capabilities': {'proton_pottsmpnn_redesign': {'qualification_status': 'qualified'}}, 'proton_plans': [], 'parent_supply': supply}
    assert adapter.review_ph_reservation(context) is None
    adapter.config['proton']['release_unused_if_no_eligible_parent_after_gpu_h'] = 0.0
    assert adapter.review_ph_reservation(context)['reason'] == 'no_eligible_parent'
    assert adapter.review_ph_reservation({**context, 'capabilities': {}}) is None

def test_ph_lane_unavailable_releases(campaign):
    (adapter, evidence) = campaign
    adapter.ledger.configure_ph({'gpu_h': 0.5, 'cpu_core_h': 8.0, 'total_cpu_core_h': 16.0, 'max_gpu_fraction': 0.1}, L_cpu_threads=4)
    adapter.config = {**adapter.config, 'proton': {'limits': {}, 'L_cpu_threads': 4}}
    assert adapter.review_ph_reservation(evidence.task_context)['reason'] == 'lane_unavailable'

def two_running(campaign):
    (adapter, evidence) = campaign
    (_, first) = built(evidence)
    second = replace(first, candidate_id=first.candidate_id + 'b')
    apply_actions(adapter, evidence.task_context, [action(evidence, c) for c in (first, second)], [first, second], decision_id='wave', selected_launches=[launch(first), launch(second)])
    adapter.ledger.dispatch_generation(first.candidate_id, token='ta')
    adapter.ledger.dispatch_generation(second.candidate_id, token='tb')
    context = runtime.project(adapter, replace(evidence, task_context={}), control_only=True)
    return (adapter, replace(evidence, task_context=context), first, second)

def extend(evidence, candidate, request='x'):
    proposal = action(evidence, None, verb='extend', kind='batch', local=candidate.candidate_id)
    proposal['request_id'] = f'extend:{request}'
    proposal['resource_increment']['lease_expires_at'] = time.time() + 7200
    return proposal

def test_unrelated_charge_does_not_stale_extend_or_stop(campaign):
    """An unrelated charge does not stale the whole-ledger hash of an extend or stop."""
    (adapter, current, first, second) = two_running(campaign)
    adapter.ledger.charge_generation(second.candidate_id, cumulative_gpu_h=0.01)
    result = apply_actions(adapter, current.task_context, [extend(current, first)], [], decision_id='extend')
    assert result.responses['extend:x']['lease_revision'] == 2
    stop = action(current, None, verb='stop', kind='batch', local=second.candidate_id)
    apply_actions(adapter, current.task_context, [stop], [], decision_id='stop-other')
    assert adapter.ledger.read()['batches'][second.candidate_id]['stop_requested']

def test_changed_subject_lease_revision_is_typed_stale_rejection(campaign):
    (adapter, current, first, _) = two_running(campaign)
    apply_actions(adapter, current.task_context, [extend(current, first, 'one')], [], decision_id='e1')
    before = adapter.ledger.read()
    with pytest.raises(ActionRejected) as error:
        apply_actions(adapter, current.task_context, [extend(current, first, 'two')], [], decision_id='e2')
    assert error.value.code == 'stale_subject' and error.value.details['current_lease_revision'] == 2
    assert adapter.ledger.read() == before

def test_restart_replay_of_committed_request_is_idempotent(campaign):
    (adapter, current, first, _) = two_running(campaign)
    proposal = extend(current, first, 'same')
    apply_actions(adapter, current.task_context, [proposal], [], decision_id='e1')
    revision = adapter.ledger.read()['batches'][first.candidate_id]['lease_revision']
    fresh = replace(current, task_context=runtime.project(adapter, replace(current, task_context={}), control_only=True))
    again = {**proposal, 'snapshot_id': fresh.task_context['snapshot_id'], 'reason_refs': [fresh.task_context['summary_ref']]}
    result = apply_actions(adapter, fresh.task_context, [again], [], decision_id='e1-retry')
    assert result.responses['extend:same']['idempotent_replay_of_decision'] == 'e1'
    assert adapter.ledger.read()['batches'][first.candidate_id]['lease_revision'] == revision
    changed = {**again, 'resource_increment': {**again['resource_increment'], 'gpu_h': 0.2}}
    with pytest.raises(ActionRejected) as error:
        apply_actions(adapter, fresh.task_context, [changed], [], decision_id='e1-changed')
    assert error.value.code == 'request_id_reused'

@pytest.mark.parametrize('finals,requested,admitted', [(17, None, 1), (51, None, 16), (51, 8, 8), (20, 40, 4)])
def test_evaluate_more_default_and_admitted_count(campaign, finals, requested, admitted):
    (adapter, evidence) = campaign
    (_, candidate) = built(evidence)
    candidate = replace(candidate, config_delta={'num_sequences': 100})
    apply_actions(adapter, evidence.task_context, [action(evidence, candidate, budget=0.01)], [candidate], decision_id='g', selected_launches=[launch(candidate)])
    (ledger, cid) = (adapter.ledger, candidate.candidate_id)
    ledger.offer(cid, rows=[row(ledger, n) for n in range(finals)])
    ledger.charge_generation(cid, cumulative_gpu_h=0.001, final=True, full_launch_evaluation=a5x_decision_rules())
    drain(ledger)
    current = replace(evidence, task_context=runtime.project(adapter, replace(evidence, task_context={})))
    proposal = action(current, None, verb='evaluate_more', kind='batch', local=cid)
    if requested is not None:
        proposal['additional_unique_sequences'] = requested
    result = apply_actions(adapter, current.task_context, [proposal], [], decision_id='more')
    response = result.responses[proposal['request_id']]
    assert response['admitted'] == admitted and response['requested'] == (requested or 16)
    assert response['round_sealed'] and response['remaining_tail'] == max(0, finals - 16 - admitted)
    assert len(ledger.read()['obligations']) == 16 + admitted

def test_backfill_round_during_the_decision_does_not_make_evaluate_more_stale(campaign):
    """Controller backfill and the Supervisor both extend one tail through the single
    tail rule. A backfill round admitted while the Supervisor decides is evaluation
    progress, not batch control: the pending evaluate_more waits for that L and is then
    admitted from the remaining tail, instead of a stale_subject rejection and a rewrite."""
    (adapter, evidence) = campaign
    (_, candidate) = built(evidence)
    candidate = replace(candidate, config_delta={'num_sequences': 100})
    apply_actions(adapter, evidence.task_context, [action(evidence, candidate, budget=0.01)], [candidate], decision_id='g', selected_launches=[launch(candidate)])
    (ledger, cid) = (adapter.ledger, candidate.candidate_id)
    ledger.offer(cid, rows=[row(ledger, n) for n in range(51)])
    ledger.charge_generation(cid, cumulative_gpu_h=0.001, final=True, full_launch_evaluation=a5x_decision_rules())
    drain(ledger)
    decided_on = replace(evidence, task_context=runtime.project(adapter, replace(evidence, task_context={})))
    backfill = ledger.idle_backfill(strict_receipts=frozenset(), quota=4)
    assert backfill is not None and backfill['batch_id'] == cid
    proposal = action(decided_on, None, verb='evaluate_more', kind='batch', local=cid)
    proposal['additional_unique_sequences'] = 8
    response = apply_actions(adapter, decided_on.task_context, [proposal], [], decision_id='more').responses[proposal['request_id']]
    assert response['deferred'], "the backfill round's L is running, so the request waits"
    drain(ledger)
    outcome = ledger.admit_deferred_tails()[proposal['request_id']]
    assert outcome['status'] == 'admitted' and outcome['admitted'] == 8
    assert len(ledger.read()['obligations']) == 16 + 4 + 8

def test_evaluate_more_on_a_still_streaming_launch_waits_until_it_ends(campaign):
    """Never a tail round that re-points the launch's remaining finals onto a
    quota-1 tranche: the request waits instead of
    being rejected and is admitted once the launch has ended and its L drained."""
    (adapter, evidence) = campaign
    (_, candidate) = built(evidence)
    candidate = replace(candidate, config_delta={'num_sequences': 100})
    apply_actions(adapter, evidence.task_context, [action(evidence, candidate, budget=0.01)], [candidate], decision_id='g', selected_launches=[launch(candidate)])
    (ledger, cid) = (adapter.ledger, candidate.candidate_id)
    ledger.offer(cid, rows=[row(ledger, n) for n in range(3)])
    drain(ledger)
    current = replace(evidence, task_context=runtime.project(adapter, replace(evidence, task_context={})))
    proposal = action(current, None, verb='evaluate_more', kind='batch', local=cid)
    response = apply_actions(adapter, current.task_context, [proposal], [], decision_id='mid').responses[proposal['request_id']]
    assert response['deferred'] and response['admitted'] == 0 and (response['reserved_L_gpu_h'] == 0.0)
    assert len(ledger.read()['batches'][cid]['round_ids']) == 1, 'no tail round while the launch streams'
    assert ledger.admit_deferred_tails() == {}
    ledger.offer(cid, rows=[row(ledger, n) for n in range(3, 20)])
    ledger.charge_generation(cid, cumulative_gpu_h=0.001, final=True, full_launch_evaluation=a5x_decision_rules())
    assert ledger.admit_deferred_tails() == {}
    drain(ledger)
    outcome = ledger.admit_deferred_tails()[proposal['request_id']]
    assert outcome['status'] == 'admitted' and outcome['admitted'] == 4
    batch = ledger.read()['batches'][cid]
    assert batch['deferred_tail_requests'] == [] and batch['deferred_tail_outcomes'][0]['status'] == 'admitted'
    evidence_after = ledger._launch_evidence(ledger.read(), cid)
    assert evidence_after['required_canonical_evaluations'] == 16, 'the launch kept its whole initial quota'
    assert evidence_after['admitted_canonical_evaluations'] == 16 + 4

def test_evaluate_more_rejects_both_forms_with_typed_reason(campaign):
    (adapter, evidence) = campaign
    proposal = action(evidence, None, verb='evaluate_more', kind='batch', local='g')
    proposal.update(additional_unique_sequences=4, observation_requests=[])
    with pytest.raises(ActionRejected) as error:
        apply_actions(adapter, evidence.task_context, [proposal], [], decision_id='both')
    assert error.value.code == 'schema_invalid' and 'mutually exclusive' in error.value.reason

def test_ranked_candidate_without_continue_is_typed_rejection(campaign):
    """A ranked candidate without a continue is a typed non-budget rejection; every reason is reported."""
    (adapter, evidence) = campaign
    (_, candidate) = built(evidence)
    # A non-launch action with a forged citation.
    bogus = action(evidence, candidate, verb='stop', kind='batch', local='g')
    bogus['reason_refs'] = [{**evidence.task_context['summary_ref'], 'row_sha256': digest('forged')}]
    with pytest.raises(ActionRejected) as error:
        apply_actions(adapter, evidence.task_context, [bogus], [candidate], decision_id='t1', selected_launches=[launch(candidate)])
    assert {e.code for e in error.value.all()} == {'evidence_ref_invalid', 'missing_resource_lease'}

def test_one_invalid_card_does_not_discard_valid_card(campaign):
    from trex.planner import _materialize_cards, _validate_schema
    (_, evidence) = campaign
    (good, bad) = (card(evidence), card(evidence))
    bad['requested_observations'] = [{'request_id': 'q2', 'kind': 'af2_refold', 'protocol_id': 'unregistered', 'input_role': 'generated_descendants'}]
    broken = {**card(evidence), 'rationale': ''}
    obj = {'abstain': False, 'confidence': 0.5, 'cards': [broken, good, bad], 'rationale': 'fixture'}
    validate = lambda value: _validate_schema(value, allowed_evidence_refs={'evidence'})
    (kept, rejected) = campaign_contract.isolate_cards(obj, validate)
    assert [r['index'] for r in rejected] == [0] and 'card[0]' in rejected[0]['reason']
    hypotheses = _materialize_cards(kept, target_id=evidence.target_id, tick_id=1)
    (candidates, build) = campaign_contract.build_with_rejections(hypotheses, evidence)
    assert [[source.local_id for source in c.hypothesis_refs] for c in candidates] == [[hypotheses[0].hypothesis_id]]
    assert [(e.code, e.subject_ref['local_id']) for e in build] == [('observation_unavailable', hypotheses[1].hypothesis_id)]
    assert campaign_contract.isolate_cards({**obj, 'abstain': 7}, validate) is None

def test_full_tick_planner_reinvoked_once_after_all_cards_rejected(campaign, monkeypatch):
    from trex import live_tick
    from trex.planner import _materialize_cards
    from trex.schemas import HypothesisCard
    (adapter, _) = campaign
    seen = []

    def planner(evidence, **kwargs):
        seen.append(evidence.task_context)
        value = card(evidence)
        if len(seen) == 1:
            value['requested_observations'][0]['protocol_id'] = 'unregistered'
        hypothesis = _materialize_cards({'cards': [value]}, target_id=evidence.target_id, tick_id=1, attempt=kwargs.get('attempt', 0))[0]
        return PlannerOutput(True, False,  None, [hypothesis], 'fixture', '{}', {'resolved_model_status': 'verified'})

    def supervisor(evidence, hypotheses, candidates, **kwargs):
        assert candidates
        return SupervisorOutput(True, True,  None, {'explore': 1.0, 'exploit': 0.0, 'rescue': 0.0}, [], 'abstain', '{}', {'resolved_model_status': 'verified'}, [])
    monkeypatch.setattr(live_tick, 'call_planner', planner)
    monkeypatch.setattr(live_tick, 'call_supervisor', supervisor)
    live_tick.run_live_tick(adapter.archive, adapter.target, tick_id='p1', tick_id_int=1, elapsed_wall_h=0.01, remaining_wall_h=1, available_slots_override=1)
    assert len(seen) == 2
    assert seen[0]['previous_rejections'] == [] and seen[1]['previous_rejections'][0]['code'] == 'observation_unavailable'
    rows = load_rejections(adapter)
    assert [(r['role'], r['stage'], r['code']) for r in rows] == [('planner', 'build', 'observation_unavailable')]
    cards = list(adapter.archive.iter_records(HypothesisCard))
    assert len(cards) == 2 and len({h.hypothesis_id for h in cards}) == 2
    assert not any((hasattr(h, 'status') for h in cards))
    rejected_id = rows[0]['subject_ref']['local_id']
    assert next((h for h in cards if h.hypothesis_id == rejected_id)).requested_observations[0]['protocol_id'] == 'unregistered'

def test_no_reinvocation_when_provider_authority_exhausted(campaign, monkeypatch):
    from trex import live_tick
    from trex.execution.provider_budget import ProviderBudget
    (adapter, _) = campaign
    budget = ProviderBudget(adapter.archive.root)
    budget.initialize({'max_attempts': 1, 'max_output_tokens_per_call': 100, 'max_prompt_bytes': 10})
    budget.reserve(prompt='x', max_output_tokens=1)
    calls = []

    def supervisor(evidence, hypotheses, candidates, **kwargs):
        calls.append(evidence)
        # An unknown subject.
        bad = action(evidence, None, verb='stop', kind='batch', local='no-such-batch')
        return SupervisorOutput(True, False,  None, {}, [], 'control', '{}', {'resolved_model_status': 'verified'}, [bad])
    monkeypatch.setattr(live_tick, 'call_supervisor', supervisor)
    result = live_tick.run_live_tick(adapter.archive, adapter.target, tick_id='c1', tick_id_int=2, elapsed_wall_h=0.01, remaining_wall_h=1, available_slots_override=0, control_review_only=True)
    assert len(calls) == 1 and result['rejection_reinvocations'] == 0
    assert result['transaction_rejection']['codes'] == ['unknown_subject']

def test_control_review_reinvoked_with_stale_reason_then_applies(campaign, monkeypatch):
    from trex import live_tick
    (adapter, evidence) = campaign
    (_, candidate) = built(evidence)
    apply_actions(adapter, evidence.task_context, [action(evidence, candidate)], [candidate], decision_id='start', selected_launches=[launch(candidate)])
    first_context = runtime.project(adapter, replace(evidence, task_context={}), control_only=True)
    adapter.ledger.dispatch_generation(candidate.candidate_id, token='t')
    calls = []

    def supervisor(current, hypotheses, candidates, **kwargs):
        calls.append(current)
        source = replace(current, task_context=first_context) if len(calls) == 1 else current
        return SupervisorOutput(True, False,  None, {}, [], 'control', '{}', {'resolved_model_status': 'verified'}, [extend(source, candidate, str(len(calls)))])
    monkeypatch.setattr(live_tick, 'call_supervisor', supervisor)
    result = live_tick.run_live_tick(adapter.archive, adapter.target, tick_id='c1', tick_id_int=2, elapsed_wall_h=0.01, remaining_wall_h=1, available_slots_override=0, control_review_only=True)
    assert len(calls) == 2 and result['applied_action_count'] == 1 and (result['rejection_reinvocations'] == 1)
    shown = calls[1].task_context['previous_rejections']
    assert [r['code'] for r in shown] == ['stale_snapshot', 'evidence_ref_invalid']
    assert adapter.ledger.read()['batches'][candidate.candidate_id]['lease_revision'] == 2

def test_adaptive_qualification_requires_explicit_flag(bridge):
    from trex.execution.tranche_controller import TrancheController
    (controller, _, _) = bridge
    with pytest.raises(ValueError, match='explicit qualification flag'):
        TrancheController(controller.archive, target=controller.target, target_pdb=controller.target_pdb, config={**controller.config, 'mode': 'adaptive_qualification'})


@pytest.mark.parametrize('change,label', [('truncate', 'target_scope_mismatch'), ('mutate', 'target_sequence_mismatch'), ('binder', 'binder_sequence_mismatch')])
def test_mismatched_finals_have_specific_labels(bridge, tmp_path, change, label):
    (controller, candidate, pdb) = bridge
    bad = tmp_path / 'bad.pdb'
    lines = [line for line in pdb.read_text().splitlines(True) if line.startswith('ATOM')]
    if change == 'truncate':
        lines = [line for line in lines if not (line[21] == 'A' and line[22:26].strip() == '3')]
    elif change == 'mutate':
        lines = [line.replace('GLY A', 'ALA A') for line in lines]
    bad.write_text(''.join(lines) + 'END\n')
    record = add_final(bridge, 'bad', path=bad)
    if change == 'binder':
        record = replace(record, result_id='bad2', bins={**record.bins, 'binder_sequence': 'AAAA'})
        controller.archive.append(record)
    controller.observe_generation(candidate, cumulative_gpu_h=0.001, final=True)
    invalid = controller.ledger.read()['batches']['g']['invalid_finals']
    assert any((v['reason'].startswith(label) for v in invalid.values())), invalid
    stored = [json.loads(p.read_text()) for p in (controller.archive.root / 'tranche_invalid_finals').glob('*.json')]
    assert label in {row['status'] for row in stored}

def test_idle_causes_are_single_per_interval_and_queue_ages_recorded(tmp_path):
    from trex.execution.scheduler_accounting import SchedulerMeter
    meter = SchedulerMeter(tmp_path, started_at=0)
    slots = [SimpleNamespace(busy=False), SimpleNamespace(busy=True)]
    healthy = {'blocks_planning': False, 'evaluator_health': 'healthy'}
    queue = {'ready': 2, 'running': 1, 'held': 0, 'oldest_ready_age_s': 30.0}
    meter.observe(slots, barrier=healthy, ready_L=0, pending_generation=0, now=36, queue=queue, activity='io')
    meter.observe(slots, barrier=healthy, ready_L=0, pending_generation=0, now=72, activity='awaiting_llm')
    meter.observe(slots, barrier={**healthy, 'evaluator_health': 'degraded'}, ready_L=2, pending_generation=0, now=108)
    meter.observe(slots, barrier=healthy, ready_L=0, pending_generation=0, now=144)
    meter.observe(slots, barrier=healthy, ready_L=0, pending_generation=0, now=180)
    state = json.loads(meter.path.read_text())
    assert [i['idle_cause'] for i in state['intervals']] == ['startup', 'io', 'awaiting_llm', 'evaluator_outage', 'no_eligible_work']
    assert state['idle_by_cause_gpu_h']['startup'] == pytest.approx(36 / 3600 * 2)
    assert sum(state['idle_by_cause_gpu_h'].values()) == pytest.approx(36 / 3600 * (2 + 1 + 1 + 1 + 1))
    assert state['intervals'][1]['L_ready'] == 2 and state['max_oldest_L_ready_age_s'] == 30.0
    with pytest.raises(ValueError, match='Unknown scheduler activity'):
        meter.observe(slots, barrier=healthy, ready_L=0, pending_generation=0, now=200, activity='sleeping')

def test_evaluation_failure_classification_from_process_outcome(tmp_path):
    from trex.execution.tranche_controller import EvaluationFailure, classify_evaluation_failure
    log = tmp_path / 'worker.log'
    proc = SimpleNamespace(returncode=1, _trex_worker_log_path=log)
    slot = SimpleNamespace(proc=proc, out_dir=tmp_path, interruption_reason='')
    missing = EvaluationFailure('missing_receipt', 'no receipt')
    log.write_text('jax.errors: RESOURCE_EXHAUSTED: Out of memory while trying to allocate\n')
    assert classify_evaluation_failure(slot, missing) == 'oom'
    log.write_text('Traceback (most recent call last):\nValueError: L requires trimer target\n')
    assert classify_evaluation_failure(slot, missing) == 'input_invalid'
    log.write_text('Segmentation fault\n')
    assert classify_evaluation_failure(slot, missing) == 'process_exit'
    slot.interruption_reason = 'resource_lease_expired:watch'
    assert classify_evaluation_failure(slot, missing) == 'timeout'
    assert classify_evaluation_failure(slot, EvaluationFailure('evaluator_identity', 'x')) == 'evaluator_identity'
    assert classify_evaluation_failure(slot, ValueError('AF2 receipt belongs to a different input')) == 'identity'
    assert classify_evaluation_failure(slot, OSError('stale NFS handle')) == 'io'

def test_main_loop_two_workers_release_failed_launch_and_drain(bridge, tmp_path, monkeypatch):
    """Real controller loop, W=2: one wave member's launch raises; the barrier still drains."""
    import subprocess
    import sys
    from trex import controller
    from trex.campaign.runtime import ControllerLoopConfig, RuntimePaths
    from trex.execution.progress_checkpoint import ProgressCheckpointResult
    from trex.execution.tranche_controller import TrancheController
    from trex.schemas import to_jsonable
    (original, generation, pdb) = bridge
    broken = replace(generation, candidate_id='g2')
    config = {**original.config, 'fixed_wave': [to_jsonable(generation), to_jsonable(broken)], 'evaluator_qualification_report': 'fixture-only'}
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(config))
    target_path = tmp_path / 'target.json'
    target_path.write_text(json.dumps(to_jsonable(original.target)))
    root = tmp_path / 'main_archive'
    monkeypatch.setenv('TREX_EVALUATION_POLICY', 'sequence_evaluation_batches')
    monkeypatch.setenv('TREX_TRANCHE_CONFIG', str(config_path))
    monkeypatch.setattr(TrancheController, 'qualify_evaluator', lambda self, path: self.ledger.qualify_evaluator(receipt_sha256=digest('fixture'), healthy=True))
    monkeypatch.setattr(TrancheController, '_verified_evaluation', lambda self, candidate, output: (digest(candidate.candidate_id), {'plddt': 0.95, 'i_pae': 0.1, 'binder_scrmsd_ca': 0.5}))
    monkeypatch.setattr(controller, '_require_foldseek_available', lambda *a, **kw: '/fixture/foldseek')
    monkeypatch.setattr(controller, '_require_p2_runtime_available', lambda **kw: 'fixture')
    monkeypatch.setattr(controller, 'refresh_progress_checkpoint', lambda *a, **kw: ProgressCheckpointResult(last_checkpoint_at=0.0, latest_state=None, wrote_checkpoint=False))
    monkeypatch.setattr(controller, 'run_live_tick', lambda *a, **kw: {'evidence': {'state_label': 'low_evidence', 'n_all_results': 0, 'run_su_count': 0}})
    started = []

    def launch_fn(candidate, **kwargs):
        if candidate.candidate_id == 'g2':
            raise OSError('fixture: executable missing')
        output = root / candidate.candidate_id
        output.mkdir(exist_ok=True)
        started.append((candidate.candidate_id, kwargs['gpu_id']))
        proc = subprocess.Popen([sys.executable, '-c', 'pass'], start_new_session=True)
        return (proc, output, str(pdb), candidate.parent_result_id or '', 'A', 'B')
    monkeypatch.setattr(controller, '_dispatch_candidate_unchecked', launch_fn)
    from trex.tests.fixtures import fake_generator_plugin
    monkeypatch.setattr(fake_generator_plugin, 'parse_records', lambda output, ctx: [ResultRecord('native1', list(ctx.parent_ids), ctx.target_id, 'fake_generator',  {},   0.0, 'ok', {'final_emission_ordinal': '0'}, {'pdb_path': str(pdb)})])
    monkeypatch.setattr(controller, 'parse_af2_refilter_output', lambda output, ctx: [ResultRecord('L1', list(ctx.parent_ids), ctx.target_id, 'structure_refilter',  {'pLDDT': 95.0, 'iPAE': 0.1, 'binder_scRMSD': 0.5},   0.0, 'ok', {'evaluation_status': 'complete', 'canonical_evaluation_class': 'strict'}, {'pdb_path': str(pdb)})])
    monkeypatch.setenv('TREX_LLM_MODEL', 'claude-cli/claude-opus-5')
    argv = ['--archive-root', str(root), '--target-constraint', str(target_path), '--target-pdb', str(original.target_pdb), '--enabled-families', 'fake_generator,structure_refilter', '--worker-gpus', '0,1', '--max-wall-h', '1']
    loop = ControllerLoopConfig(maximum_iterations=60, poll_interval_seconds=0.01, state_probe_cache_seconds=0.0)
    controller.main(argv, runtime_paths=RuntimePaths.from_environment({}, default_repo_root=tmp_path), loop_config=loop)
    summary = TrancheLedger(root).summary()
    assert summary['batches']['g']['pool_evaluation_complete']
    assert summary['batches']['g2']['dispatch_state'] == 'released_unstarted'
    assert summary['batches']['g2']['release']['process_absence'] == 'unverified_launch_raised_without_handle'
    assert not summary['barrier']['blocks_planning'] and summary['reserved_gpu_h'] == 0
    assert [cid for (cid, _) in started].count('g') == 1
    assert all(cid != 'g2' for cid, _ in started)
    observed = json.loads((root / 'scheduler_observations.json').read_text())
    assert observed['intervals'][0]['idle_cause'] == 'startup'
    assert set(observed['idle_by_cause_gpu_h']) <= set(__import__('trex.execution.scheduler_accounting', fromlist=['IDLE_CAUSES']).IDLE_CAUSES)

def test_malformed_model_subject_still_yields_a_receipt(campaign):
    from trex.execution.control_actions import record_rejections, rejection_rows
    (adapter, evidence) = campaign
    bogus = {'request_id': 'r', 'action': 'stop', 'snapshot_id': evidence.task_context['snapshot_id'], 'subject_ref': {'archive_id': adapter.origin, 'kind': 'batch', 'local_id': float('nan')}, 'reason_refs': [evidence.task_context['summary_ref']], 'reason': 'x', 'expected_information': 'y'}
    with pytest.raises(ActionRejected) as error:
        apply_actions(adapter, evidence.task_context, [bogus], [], decision_id='nan')
    rows = record_rejections(adapter, rejection_rows(adapter, evidence.task_context, error.value, role='supervisor', stage='transaction', decision_id='nan', attempt=0))
    assert rows[0]['code'] == 'schema_invalid' and 'unserializable' in rows[0]['subject_ref']
    assert load_rejections(adapter)[0]['rejection_id'] == rows[0]['rejection_id']

def test_rejections_are_grouped_by_code_and_subject_newest_first():
    """In the E block, repeated rejections read as one item with a count, not eight copies."""
    from trex.execution.control_actions import group_rejections
    subject = {'kind': 'batch', 'local_id': 'b1'}
    views = [{'detail_ref': {'local_id': f'r{i}'}, 'code': 'batch_L_outstanding', 'subject_ref': subject, 'recorded_at': 100 - i, 'next_step': 'wait for batch L'} for i in range(5)]
    views.insert(2, {'detail_ref': {'local_id': 'x'}, 'code': 'lease_invalid', 'subject_ref': subject, 'recorded_at': 98.5, 'next_step': 'use a future expiry'})
    groups = group_rejections(views)
    assert [g['code'] for g in groups] == ['batch_L_outstanding', 'lease_invalid']
    first = groups[0]
    assert first['count'] == 5 and first['detail_ref'] == {'local_id': 'r0'}
    assert (first['last_recorded_at'], first['first_recorded_at']) == (100, 96)
    assert groups[1]['count'] == 1 and groups[1]['next_step'] == 'use a future expiry'


def test_repeat_rejection_keeps_identity_and_distinguishes_new_corrections():
    from trex.execution.control_actions import group_rejections, focus_repeated_rejections
    row = dict(code="card_schema_invalid", subject_ref={"local_id": "p"}, role="planner", stage="schema",
               reason="missing row_sha256", next_step="Copy the exact result ref.", detail_ref={"local_id": "a"})
    changed = {**row, "reason": "missing archive_id", "detail_ref": {"local_id": "b"}}
    previous = group_rejections([row])
    current = group_rejections([changed, row])
    focused = focus_repeated_rejections(current, previous)
    assert focused[0] == current[0]
    assert focused[1]["detail_ref"] == row["detail_ref"] and focused[1]["reason"] == row["reason"]
    assert focused[1]["next_step"] == row["next_step"] and "first_recorded_at" not in focused[1]
    recurring = group_rejections([{**row, "detail_ref": {"local_id": "c"}}, row])
    assert focus_repeated_rejections(recurring, previous) == recurring
