"""CPU redesign must leave GPU capacity and GPU accounting available to AF2/design."""
from dataclasses import replace
from types import SimpleNamespace
import time

import pytest

from trex.campaign.runtime import WorkerSlot
from trex.tests.fixtures.execution_dispatch import _candidate, _dependencies


def test_cpu_reservation_leaves_only_af2_gpu_commitment(tmp_path):
    from trex.tests.fixtures.proton_admission import ph_ledger
    ledger = ph_ledger(tmp_path)
    ledger.reserve_wave(request_id='cpu', launches=[dict(candidate_id='cpu', native_cap_gpu_h=.1,
        native_max_outputs=1, native_cpu_threads=4, lease_expires_at=time.time()+600)])
    batch = ledger.read()['batches']['cpu']
    assert batch['cap_gpu_h'] == 0
    assert batch['cap_wall_h'] == .1
    assert batch['cpu_cap_core_h'] == .4
    assert ledger.lease('cpu')['cap_wall_h'] == .1


def test_cpu_launch_does_not_take_gpu_slot(tmp_path, monkeypatch):
    from trex.execution.dispatch import dispatch_pending_to_free_slots
    from trex.execution import tranche_controller
    cpu = replace(_candidate('cpu'), method_family='proton_pottsmpnn_redesign')
    gpu = _candidate('gpu')
    monkeypatch.setattr(tranche_controller, 'active', lambda archive: SimpleNamespace(adaptive=False,
        ledger=SimpleNamespace(native_cpu_resources=lambda: {'cpu':{'native_resource':'cpu','native_cpu_threads':4}})))
    monkeypatch.setenv('TREX_NATIVE_CPU_THREADS', '4')
    monkeypatch.setenv('SLURM_CPUS_PER_TASK', '4')
    pool = [WorkerSlot(0,'0'), WorkerSlot(1,'cpu')]
    queued = ['cpu','gpu']
    started = []
    def dispatch(candidate, **kw):
        started.append((candidate.candidate_id, kw['gpu_id']))
        return SimpleNamespace(pid=None,poll=lambda:None), tmp_path/candidate.candidate_id, '', ''
    n = dispatch_pending_to_free_slots(pool,queued,{'cpu':cpu,'gpu':gpu}, archive=None,
        target=None,target_pdb=None,archive_root=tmp_path,round_id=0,
        dispatch_candidate=dispatch,dependencies=_dependencies())
    assert n == 2
    assert started == [('gpu','0'),('cpu','cpu')]
    assert not queued


def test_cpu_work_is_not_inflight_gpu_cost_or_allocated_gpu(tmp_path):
    from trex.execution.worker_accounting import inflight_gpu_h
    from trex.execution.scheduler_accounting import SchedulerMeter
    now = time.time()
    cpu = WorkerSlot(1,'cpu',proc=SimpleNamespace(poll=lambda:None),launched_at=now-3600)
    gpu = WorkerSlot(0,'0')
    assert inflight_gpu_h([gpu,cpu],now) == 0
    meter = SchedulerMeter(tmp_path,started_at=now-3600)
    meter.observe([gpu,cpu],barrier={'evaluator_health':'healthy'},ready_L=0,pending_generation=0,now=now)
    assert meter._load()['allocated_observed_gpu_h'] == pytest.approx(1.)


def test_cpu_archive_recovery_charges_cpu_once(tmp_path):
    from trex.archive import Archive
    from trex.schemas import ResultRecord
    from trex.execution.worker_accounting import append_charged_result, recover_cost
    archive = Archive(tmp_path)
    candidate = replace(_candidate('cpu'), method_family='proton_pottsmpnn_redesign',
        intent_contract={'proton_execution':{'request':{'cpu_threads':4}}})
    slot = WorkerSlot(1,'cpu',cand=candidate,launched_at=time.time()-36, tick_id='cpu',out_dir=tmp_path/'out')
    row = ResultRecord('result',['cpu'],'target','proton_pottsmpnn_redesign',{},  .01,'ok',{}, {})
    assert append_charged_result(archive,slot,row, observed_at=time.time())
    assert not append_charged_result(archive,slot,row, observed_at=time.time())
    result, = archive.iter_records(ResultRecord)
    assert result.gpu_h == 0.
    assert float(result.bins['cpu_core_h']) == pytest.approx(.04)
    restored = replace(slot,archived_elapsed_gpu_h=0.,archived_result_ids=set())
    assert recover_cost(archive,restored) == pytest.approx(.01)
    assert not append_charged_result(archive,restored,row, observed_at=time.time())


def test_cpu_lease_has_wall_deadline_and_stop(tmp_path):
    from trex.tests.fixtures.proton_admission import ph_ledger
    from trex.execution.resource_watch import lease_bounds
    ledger = ph_ledger(tmp_path)
    started = time.time()
    ledger.reserve_wave(request_id='cpu',launches=[dict(candidate_id='cpu',native_cap_gpu_h=.1,
        native_cpu_threads=4,native_max_outputs=1,lease_expires_at=started+600)])
    slot = WorkerSlot(0,'cpu',cand=_candidate('cpu'),launched_at=started)
    assert lease_bounds(SimpleNamespace(ledger=ledger),slot) == (360.,started+360.,False)


def test_native_output_total_is_not_limited_by_evaluation_batch_domain():
    from trex.methods.resolve import initial_l_quota
    assert initial_l_quota({'kind':'qualified_exact_parameter_bound', 'parameter':'max_outputs','default':1},
                           {'max_outputs':1025},tranche_size=8) == 8


def test_common_extension_launcher_preserves_cpu_gpu_isolation(tmp_path,monkeypatch):
    import sys
    from trex.native.launch import _exec_extension_async
    from trex.backend_extensions import BackendCommand
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','GPU-allocated')
    candidate = replace(_candidate('cpu'),method_family='proton_pottsmpnn_redesign')
    output = tmp_path/'native'
    backend = SimpleNamespace(build_command=lambda ctx:BackendCommand(
        argv=(sys.executable,'-c','import os; print(repr(os.environ["CUDA_VISIBLE_DEVICES"]))'),
        output_dir=output,env={'CUDA_VISIBLE_DEVICES':''}))
    process,_ = _exec_extension_async(backend,SimpleNamespace(candidate=candidate),tmp_path,gpu_id='cpu')
    assert process.wait(timeout=10)==0
    assert (tmp_path/'worker.log').read_text().strip() == "''"


def test_default_cpu_capacity_uses_allocated_cores(monkeypatch):
    from trex.execution.cpu_workers import native_cpu_threads
    monkeypatch.setenv('SLURM_CPUS_PER_TASK','4')
    monkeypatch.delenv('TREX_NATIVE_CPU_THREADS',raising=False)
    assert native_cpu_threads()==4


def test_cpu_pool_reports_unschedulable_thread_configuration(monkeypatch):
    from trex.execution.cpu_workers import make_slots
    monkeypatch.setenv('SLURM_CPUS_PER_TASK','4')
    monkeypatch.setenv('TREX_NATIVE_CPU_THREADS','2')
    with pytest.raises(ValueError,match='CPU capacity'):
        make_slots(4,enabled=True,required_threads=4)


@pytest.mark.parametrize('blocked', ['evaluator_health', 'lease_overrun'])
def test_cpu_temporary_campaign_hold_preserves_queue_and_retry_allowance(tmp_path, monkeypatch, blocked):
    from trex.execution.dispatch import dispatch_pending_to_free_slots
    from trex.execution import tranche_controller
    from trex.tests.fixtures.proton_admission import ph_ledger
    ledger = ph_ledger(tmp_path)
    ledger.reserve_wave(request_id='cpu', launches=[dict(candidate_id='cpu',native_cap_gpu_h=.1,
        native_max_outputs=1,native_cpu_threads=4,lease_expires_at=time.time()+600)])
    adapter = SimpleNamespace(adaptive=False, ledger=ledger)
    monkeypatch.setattr(tranche_controller,'active',lambda archive:adapter)
    monkeypatch.setenv('SLURM_CPUS_PER_TASK','4')
    monkeypatch.setenv('TREX_NATIVE_CPU_THREADS','4')
    candidate = replace(_candidate('cpu'),method_family='proton_pottsmpnn_redesign')
    pool, pending, retries = [WorkerSlot(0,'cpu')], ['cpu'], {}
    hold = [blocked]
    calls=[]
    dependencies = replace(_dependencies(),high_cost_defer_reason=lambda *args:hold[0])
    def dispatch(candidate, **kwargs):
        calls.append(candidate.candidate_id)
        if hold[0]:
            raise ValueError('temporary common campaign hold: '+hold[0])
        ledger.dispatch_generation(candidate.candidate_id,token='started')
        return SimpleNamespace(pid=None,poll=lambda:None),tmp_path/'out','',''
    def poll():
        return dispatch_pending_to_free_slots(pool,pending,{'cpu':candidate},archive=None,
            target=None,target_pdb=None,archive_root=tmp_path,round_id=0,
            dispatch_candidate=dispatch,dependencies=dependencies,retry_counts=retries)
    for _ in range(5):
        assert poll()==0
    assert pending==['cpu']
    assert retries=={}
    assert calls==[]
    assert ledger.read()['batches']['cpu']['dispatch_state']=='reserved'
    hold[0]=None
    assert poll()==1
    assert calls==['cpu']
    assert not pending


def test_cpu_resource_projection_is_owned_and_reuses_committed_cache(tmp_path, monkeypatch):
    from trex.tests.fixtures.proton_admission import ph_ledger
    ledger = ph_ledger(tmp_path)
    ledger.reserve_wave(request_id='cpu', launches=[dict(candidate_id='cpu', native_cap_gpu_h=.1,
        native_max_outputs=1, native_cpu_threads=4, lease_expires_at=time.time()+600)])
    ledger.scheduler_state()
    monkeypatch.setattr(ledger, '_read', lambda: pytest.fail('unchanged resource view reparsed ledger'))
    projected = ledger.native_cpu_resources()
    projected['cpu']['native_cpu_threads'] = 99
    assert ledger.native_cpu_resources()['cpu']['native_cpu_threads'] == 4


def test_idle_cpu_slots_do_not_change_simple_gpu_settlement_margin():
    from trex.controller import _worker_settlement_reserve
    pool = [WorkerSlot(0,'0'), WorkerSlot(1,'1')]
    assert _worker_settlement_reserve(pool) == 40.
    pool.extend(WorkerSlot(2+i,'cpu') for i in range(32))
    assert _worker_settlement_reserve(pool) == 40.
    pool[-1].proc = SimpleNamespace(poll=lambda:None)
    assert _worker_settlement_reserve(pool) == 60.


from trex.tests.fixtures.tranche_loop_async import harness, _occupy, _finish


def test_cpu_activity_does_not_fill_gpu_prefetch_or_backfill_capacity(harness):
    loop = harness.make()
    cpu_slots = [WorkerSlot(2+i, 'cpu') for i in range(2)]
    for i, slot in enumerate(cpu_slots):
        _occupy(slot, f'cpu:{i}')
    loop.pool.extend(cpu_slots)
    loop.pending[:] = ['cpu:queued']
    loop.tranches.ledger.native_cpu_resources = lambda: {
        'cpu:queued': {'native_resource':'cpu', 'native_cpu_threads':1}}
    harness.release.set()
    assert loop._start_planning(.1, {})
    _finish(loop)
    assert harness.calls['slots'] == [2]
    assert len(loop._planning_pool()) == 2
    loop._idle_backfill()
    assert loop.tranches.backfills == [2]
    assert loop.pending == ['cpu:queued']


def test_native_default_output_bound_above_evaluation_quota_is_valid():
    from trex.methods.resolve import _output_bound, initial_l_quota
    bound = {'kind':'qualified_exact_parameter_bound', 'parameter':'max_outputs', 'default':1025}
    assert _output_bound('proton_pottsmpnn_redesign', bound)['semantics'] == bound
    assert initial_l_quota(bound, {}, tranche_size=16) == 16


def test_cpu_claim_operator_uses_explicit_core_hours_and_zero_gpu(tmp_path):
    from trex.tests.fixtures.proton_admission import ph_ledger
    from trex.tests.fixtures.operator_release_claimed import load_operator
    ledger = ph_ledger(tmp_path)
    ledger.reserve_wave(request_id='cpu', launches=[dict(candidate_id='cpu', native_cap_gpu_h=.1,
        native_max_outputs=1, native_cpu_threads=4, lease_expires_at=time.time()+600)])
    ledger.dispatch_generation('cpu', token='run')
    base = ['--archive-root', str(tmp_path), 'release-claimed', '--batch-id', 'cpu',
            '--process-absence', 'no_started_dispatch_record']
    with pytest.raises(SystemExit, match='CPU launches require'):
        load_operator().main([*base, '--charged-gpu-h', '.02'])
    assert ledger.read()['batches']['cpu']['dispatch_state'] == 'claimed'
    assert load_operator().main([*base, '--charged-cpu-core-h', '.08']) == 0
    state = ledger.read()
    assert state['spent_gpu_h'] == 0.
    assert state['batches']['cpu']['release']['charged_cpu_core_h'] == .08
    assert state['batches']['cpu']['release']['refunded_native_cpu_core_h'] == pytest.approx(.32)



def test_historical_native_gpu_charge_is_preserved_on_claimed_release(tmp_path):
    from trex.tests.fixtures.proton_admission import ph_ledger
    ledger = ph_ledger(tmp_path)
    ledger.reserve_wave(request_id='cpu', launches=[dict(candidate_id='cpu', native_cap_gpu_h=.1,
        native_max_outputs=1, native_cpu_threads=4, lease_expires_at=time.time()+600)])
    def historical(state):
        batch = state['batches']['cpu']
        batch['cap_gpu_h'] = batch.pop('cap_wall_h')
        batch.pop('native_resource')
    ledger._mutate('historical_fixture', {}, historical)
    ledger.dispatch_generation('cpu', token='run')
    ledger.release_unstarted('cpu', token='run', reason='confirmed exit',
        process_absence='confirmed_absent', cumulative_gpu_h=.02)
    state = ledger.read()
    assert state['spent_gpu_h'] == .02
    assert state['batches']['cpu']['charged_cpu_core_h'] == .08
