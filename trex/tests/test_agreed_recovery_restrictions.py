"""No manual overrun hold or canary retry cap; measured costs, authority and resource bounds remain."""
from trex.decision_rule_profiles import a5x_decision_rules
import time

import pytest

from trex.execution.tranches import TrancheLedger, ReservationRejected, generation_block_reason
from trex.execution.tranche_controller import canary_policy
from trex.identity import digest, ResumeConfigurationChanged
from trex.tests.fixtures.sequence_tranches import reserve, row
from trex.tests.fixtures.tranche_controller import bridge
from trex.tests.fixtures.tranches_ledger_liveness import degraded_without_L, canary_input


def fresh(tmp_path, **policy):
    ledger = TrancheLedger(tmp_path)
    ledger.initialize(total_gpu_h=10., L_cap_gpu_h=.01,
        target_profile_sha256=digest('target'), evaluator_profile_sha256=digest('evaluator'), **policy)
    ledger.qualify_evaluator(receipt_sha256=digest('verified'), healthy=True)
    return ledger


def test_small_overrun_is_recorded_without_manual_hold(tmp_path):
    ledger = fresh(tmp_path)
    reserve(ledger, 'a')
    ledger.charge_generation('a', cumulative_gpu_h=.11, final=True, full_launch_evaluation=a5x_decision_rules())
    state = ledger.read()
    assert state['lease_overruns']['native:a']['acknowledged'] is None
    assert state['spent_gpu_h'] == pytest.approx(.11)
    assert generation_block_reason(state) is None
    assert not ledger.barrier()['blocks_planning']
    assert ledger.barrier()['unacknowledged_overruns'] == ['native:a']
    reserve(ledger, 'b')
    ledger.dispatch_generation('b', token='b')


def test_actual_budget_excess_still_stops_reserved_dispatch(tmp_path):
    ledger = fresh(tmp_path)
    reserve(ledger, 'a')
    reserve(ledger, 'b')
    ledger.charge_generation('a', cumulative_gpu_h=9.99, final=True, full_launch_evaluation=a5x_decision_rules())
    assert generation_block_reason(ledger.read()) == 'campaign_gpu_budget_exceeded'
    with pytest.raises(ValueError, match='budget_exceeded'):
        ledger.dispatch_generation('b', token='b')
    assert ledger.read()['batches']['b']['dispatch_state'] == 'reserved'


def test_explicit_historical_acknowledgement_and_resume_remain_frozen(tmp_path):
    ledger = fresh(tmp_path, lease_overrun_policy='operator_acknowledgement')
    reserve(ledger, 'a')
    ledger.charge_generation('a', cumulative_gpu_h=.11, final=True, full_launch_evaluation=a5x_decision_rules())
    assert generation_block_reason(ledger.read()).startswith('lease_overrun_unacknowledged')
    assert ledger.barrier()['blocking_overruns'] == ['native:a']
    with pytest.raises(ResumeConfigurationChanged):
        fresh(tmp_path, lease_overrun_policy='budget_only')




def test_default_canary_retries_beyond_three_with_health_unverified(bridge):
    controller, _, pdb = bridge
    degraded_without_L(bridge)
    controller.qualification_canary_input = canary_input(controller, pdb)
    assert canary_policy(controller.config)['max_per_outage'] is None
    for n in range(4):
        result = controller.service_evaluator_canary(now=time.time() + 3600 * (n + 1))
        assert result['status'] == 'queued'
        cid = result['canary_id']
        controller.ledger.claim_canary(cid, token=str(n))
        controller.ledger.finish_canary(cid, token=str(n), cumulative_gpu_h=.001,
                                       verified=False, reason='temporary I/O')
    assert controller.ledger.read()['evaluator_health'] == 'degraded'


def test_canary_refused_by_budget_is_a_wait_and_deadline_still_applies(bridge, monkeypatch):
    controller, _, pdb = bridge
    degraded_without_L(bridge)
    controller.qualification_canary_input = canary_input(controller, pdb)
    def refused(**kwargs):
        raise ReservationRejected('budget unavailable')
    monkeypatch.setattr(controller.ledger, 'request_evaluator_canary', refused)
    assert controller.service_evaluator_canary()['reason'] == 'canary_budget_unavailable'
    controller.ledger._mutate('fixture_deadline', {}, lambda state:state.update(allocation_deadline_epoch=1.))
    assert controller.service_evaluator_canary()['reason'] == 'allocation_deadline_reached'


def test_explicit_canary_count_remains_an_operator_choice(bridge):
    controller, _, pdb = bridge
    degraded_without_L(bridge)
    controller.qualification_canary_input = canary_input(controller, pdb)
    controller.config['evaluator_canary'] = {'max_per_outage': 1}
    result = controller.service_evaluator_canary(now=time.time()+3600)
    cid = result['canary_id']
    controller.ledger.claim_canary(cid, token='one')
    controller.ledger.finish_canary(cid, token='one', cumulative_gpu_h=.001,
                                   verified=False, reason='temporary I/O')
    assert controller.service_evaluator_canary(now=time.time()+7200)['status'] == 'exhausted'


def independent(ledger, *, cid='proton', count=1):
    ledger.configure_ph({'scope':'campaign', 'gpu_h':10., 'cpu_core_h':40.,
                         'total_cpu_core_h':40., 'max_gpu_fraction':1.}, L_cpu_threads=4)
    ledger.reserve_wave(request_id=cid, launches=[{'candidate_id':cid, 'native_cap_gpu_h':.1,
        'lease_expires_at':time.time()+3600, 'native_max_outputs':count, 'native_cpu_threads':4}],
        families={cid:'proton_pottsmpnn_redesign'})


@pytest.mark.parametrize('count,quota', [(1,1), (19,16), (1025,16), (2**31-1,16)])
def test_independent_outputs_use_cpu_lease_without_native_gpu_cost(tmp_path, count, quota):
    ledger = fresh(tmp_path)
    independent(ledger, count=count)
    before = ledger.read()
    batch = before['batches']['proton']
    assert 'admission_mode' not in batch and batch['native_resource'] == 'cpu'
    assert batch['cap_gpu_h'] == 0. and batch['cap_wall_h'] == .1 and batch['cpu_cap_core_h'] == .4
    assert before['rounds'][batch['round_ids'][0]]['quota'] == quota
    ledger.charge_generation('proton', cumulative_gpu_h=0., cumulative_cpu_core_h=.12, final=True, full_launch_evaluation=a5x_decision_rules())
    after = ledger.read()
    assert after['spent_gpu_h'] == 0.
    assert after['batches']['proton']['charged_cpu_core_h'] == pytest.approx(.12)
    summary = ledger.summary()['ph_spent_plus_committed']
    assert summary['gpu_h'] == 0.
    assert summary['cpu_core_h'] == pytest.approx(.12)


def test_independent_af2_obligation_keeps_ph_cost_lane(tmp_path):
    ledger = fresh(tmp_path)
    independent(ledger)
    ledger.offer('proton', rows=[row(ledger, 0)])
    obligation, = ledger.read()['obligations'].values()
    assert obligation['cost_lane'] == 'ph'
    assert obligation['reserved_gpu_h'] == pytest.approx(.02)


def test_released_independent_launch_settles_both_allocated_costs(tmp_path):
    ledger = fresh(tmp_path)
    independent(ledger)
    ledger.dispatch_generation('proton', token='run')
    ledger.release_unstarted('proton', token='run', reason='operator confirmed exit',
                            process_absence='confirmed_absent', cumulative_gpu_h=0., cumulative_cpu_core_h=.08)
    state = ledger.read()
    assert state['spent_gpu_h'] == 0.
    assert state['batches']['proton']['charged_cpu_core_h'] == pytest.approx(.08)
