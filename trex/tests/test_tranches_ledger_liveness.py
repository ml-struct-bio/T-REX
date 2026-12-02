"""Failure boundaries of tranche ledger liveness, scale and cost accounting.

No GPU, no LLM.
"""
from trex.decision_rule_profiles import a5x_decision_rules
import hashlib
import importlib.util
import inspect
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch
import pytest
from trex.archive import Archive
from trex.execution import tranches as T
from trex.execution.tranches import ReservationRejected, TrancheLedger
from trex.identity import RecordRef, archive_uuid, atomic_json, digest, molecule_key
from trex.observations import ledger as observation_ledger
from trex.schemas import ActionCandidate
from trex.tests.fixtures.campaign_control import action, built, campaign
from trex.tests.fixtures.sequence_tranches import complete, make_ledger, reserve, row
from trex.tests.fixtures.tranche_controller import add_final, bridge
ROOT = Path(__file__).resolve().parents[2]

def operator(argv):
    spec = importlib.util.spec_from_file_location('tranche_operator', ROOT / 'scripts' / 'tranche_operator.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main(argv)

def big_profile():
    mapping = [{'pdb': [c, n, '', 'VAL'], 'uniprot': n + 76, 'aa': 'V'} for c in 'ABC' for n in range(10, 162)]
    return {'target_id': 'TRIMER', 'target_chains': ['A', 'B', 'C'], 'scope': 'TRIMER_core152x3', 'structure_sha256': digest('s'), 'sequence_sha256': digest('q'), 'residue_mapping': mapping, 'mapping_sha256': digest(mapping)}

def full_row(ledger, n, profile, *, pose=None):
    """A final row shaped like TrancheController._row (request key = digest of the full identity)."""
    seq = 'AC' + 'DEFGHIKLMNPQRSTVWY'[n % 18] + 'DEFGHIKLMNPQRSTVWY'[n // 18]
    ident = {'molecule_key': molecule_key(seq), 'pose_sha256': digest(['pose', n, pose]), 'chain_sequences': {'A': 'V' * 152, 'B': 'V' * 152, 'C': 'V' * 152, 'D': seq}}
    reference = {**ident, 'pose_sha256': digest(['reference', n, pose])}
    identity = {'schema': 'trex.preparation-request.v1', 'molecule': ident['molecule_key'], 'target': profile, 'input_pose': ident, 'metric_reference': reference, 'evaluator': {'revision_sha256': digest('e')}, 'seed': 0, 'preparation': 'af2_refold_input_pdb_wildtype'}
    return {'source_ref': RecordRef(archive_uuid(ledger.root), 'result', f'r{n}', digest(['row', n, pose])).to_dict(), 'molecule_key': ident['molecule_key'], 'request_key': digest(identity), 'ordinal': n, 'frozen_input': {'path': f'/frozen/{n}.pdb', 'file_sha256': digest(['file', n]), 'reference_path': f'/frozen/{n}_ref.pdb', 'reference_sha256': digest(['ref', n]), 'pose_sha256': ident['pose_sha256'], 'identity': ident, 'reference_identity': reference, 'chain_map': {'target_chains': ['A', 'B', 'C'], 'binder_chain': 'D'}, 'request_identity': identity}}

from trex.tests.fixtures.tranches_ledger_liveness import (  # noqa: F401
    add_observation,
    degraded_without_L,
    canary_input,
    dead_process,
    live_process,
)


def ph_ledger(tmp_path, total=10.0, *, lease_overrun_policy=None):
    ledger = make_ledger(tmp_path, total=total, lease_overrun_policy=lease_overrun_policy)
    ledger.configure_ph({'gpu_h': 1.0, 'cpu_core_h': 8.0, 'total_cpu_core_h': 16.0, 'max_gpu_fraction': 0.1}, L_cpu_threads=4)
    return ledger

def test_alias_re_request_keeps_materialized_candidate(bridge):
    (controller, candidate, _) = bridge
    add_final(bridge)
    controller.observe_generation(candidate, cumulative_gpu_h=0.001, final=True)
    row_ = controller.ledger.read()['batches']['g']['final_rows'][0]
    add_observation(controller.ledger, 'g', row_)
    pending = []
    first = controller.queue_evaluations(pending)
    from trex.schemas import HypothesisCard
    from trex.candidate_hypotheses import hypothesis_ref
    card = HypothesisCard(hypothesis_id='card_42', tick_created=0, evidence_refs=[],
                          description='The existing observation is requested by a later alias.', proposals=[])
    controller.archive.append(card)
    add_observation(controller.ledger, 'g', row_, hypothesis_id=card.hypothesis_id,
                    hypothesis_ref=hypothesis_ref(card, archive_id=controller.origin).to_dict())
    assert controller.queue_evaluations(pending) == first
    obs_id = next((c for c in first if c.startswith('tranche_obs_')))
    archived = [c for c in controller.archive.iter_records(ActionCandidate) if c.candidate_id == obs_id]
    assert len(archived) == 1 and [source.local_id for source in archived[0].hypothesis_refs] == []
    changed = replace(archived[0], config_delta={**archived[0].config_delta, 'attempt': 9})
    controller.archive.append(changed)
    with pytest.raises(ValueError, match='Materialized evaluation candidate changed'):
        controller.queue_evaluations(pending)

def test_rows_and_obligations_reference_the_target_profile(tmp_path):
    ledger = make_ledger(tmp_path, total=100.0)
    profile = big_profile()
    reserve(ledger)
    rows = [full_row(ledger, n, profile) for n in range(20)]
    ledger.offer('g', rows=rows)
    state = ledger.read()
    profile_bytes = len(T._encode(profile))
    stored = state['batches']['g']['final_rows']
    assert all((len(T._encode(r)) < profile_bytes / 4 for r in stored))
    assert all((len(T._encode(o)) < 2000 for o in state['obligations'].values()))
    for (offered, kept) in zip(rows, stored):
        identity = kept['frozen_input']['request_identity']
        assert T.is_blob_ref(identity['target']) and identity['input_pose']['schema'] == T.SAME_AS_SCHEMA
        expanded = T.expand_request_identity(ledger.root, identity, kept['frozen_input'])
        assert digest(expanded) == kept['request_key'] == offered['request_key']
        assert T.request_target_sha256(identity) == digest(profile)
    blob = ledger.root / T.BLOB_DIR / f'{digest(profile)}.json'
    assert hashlib.sha256(blob.read_bytes()).hexdigest() == digest(profile)
    ledger.offer('g', rows=rows[:3])
    assert ledger.read()['revision'] == state['revision']
    for (oid, obligation) in state['obligations'].items():
        full = T.obligation_frozen_input(state, obligation)
        assert full['identity']['molecule_key'] == obligation['molecule_key']
        assert obligation['frozen_input']['storage'] == T.FROZEN_ROW_REFERENCE
    broken = {**next(iter(state['obligations'].values()))}
    broken['frozen_input'] = {**broken['frozen_input'], 'file_sha256': digest('other')}
    with pytest.raises(ValueError, match='differ'):
        T.obligation_frozen_input(state, broken)
    blob.write_text('{}')
    T._BLOB_TEXT.clear()
    with pytest.raises(ValueError, match='SHA256'):
        T.load_blob(ledger.root, digest(profile))

def test_events_are_append_only_and_no_change_writes_nothing(tmp_path):
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    ledger.offer('g', rows=[row(ledger, n) for n in range(3)])
    state = ledger.read()
    raw = ledger.path.read_text()
    assert 'events' not in state and '\n' not in raw
    assert hashlib.sha256(raw.encode()).hexdigest() == digest(state)
    events = ledger.events()
    assert [e['revision'] for e in events] == list(range(1, state['revision'] + 1))
    lines = ledger.events_path.read_text().splitlines()
    ledger.qualify_evaluator(receipt_sha256=digest('qualification'), healthy=True)
    assert ledger.read()['revision'] == state['revision']
    assert ledger.events_path.read_text().splitlines() == lines
    oid = next(iter(state['obligations']))
    with patch.object(T, '_encode', wraps=T._encode) as encode:
        assert ledger.claim_evaluation(oid, token='first') == 1
    committed = ledger.read()
    assert committed['revision'] == state['revision'] + 1
    # Each member of the committed state is encoded once; the whole state is not encoded again.
    assert encode.call_args_list.count(call(committed)) == 0
    assert encode.call_args_list.count(call(committed['obligations'])) == 1
    mutate = inspect.getsource(TrancheLedger._mutate)
    assert mutate.count('_encode(state)') <= 3 and 'digest(state)' not in mutate and ('atomic_json' not in mutate)


def test_leases_follow_extend_and_stop_from_the_ledger_itself(tmp_path):
    """One source: the lease view is read from the ledger, with no per-lease copies."""
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    assert ledger.lease('g')['cap_gpu_h'] == 0.1 and (not ledger.lease('g')['stop_requested'])

    def extend(state):
        state['batches']['g'].update(cap_gpu_h=0.2, lease_expires_at=time.time() + 7200, lease_revision=2)
    ledger._mutate('extend', {}, extend)
    assert ledger.lease('g')['cap_gpu_h'] == 0.2 and ledger.lease('g')['lease_revision'] == 2
    ledger._mutate('stop', {}, lambda state: state['batches']['g'].update(stop_requested=True))
    assert ledger.lease('g')['stop_requested']
    assert not (tmp_path / 'tranche_leases').exists()

def test_watcher_reads_only_its_lease_and_kills_inside_the_cap(tmp_path):
    from trex.execution import resource_watch
    ledger = make_ledger(tmp_path)
    reserve(ledger, native_cap_gpu_h=3 / 3600)

    class Watched:

        def __init__(self, inner):
            self.inner = inner

        def read(self):
            raise AssertionError('a lease watcher must not parse the ledger')

        def lease(self, batch_id):
            return self.inner.lease(batch_id)
    import threading
    event = threading.Event()
    adapter = SimpleNamespace(ledger=Watched(ledger), archive=SimpleNamespace(root=tmp_path), config={}, wake_event=event)
    proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True)
    slot = SimpleNamespace(proc=proc, cand=SimpleNamespace(candidate_id='g', config_delta={}), launched_at=time.time(), tick_id='t', out_dir=tmp_path / 'w', slot_id=0)
    resource_watch.start(adapter, slot)
    proc._trex_resource_watch.join(timeout=20)
    marker = resource_watch.completed_observation(adapter, slot)
    assert event.is_set()
    assert marker['termination_reason'] == 'resource_lease_expired' and marker['watcher_failure'] is None
    assert marker['ended_at'] - marker['started_at'] <= 3.0

def test_watcher_failure_with_a_failing_terminate_still_writes_the_measured_end(tmp_path, monkeypatch):
    """The deadline read raises, then terminate_process_group raises: the watcher falls back to
    kill() + wait() and still writes the completion marker, with the process's real end, so the
    worker settles with GPU-h to that end instead of staying settlement-pending."""
    from trex.backends import process_management
    from trex.execution import resource_watch
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    monkeypatch.setenv('TREX_ALLOCATION_DEADLINE_EPOCH', 'not-a-number')

    def terminate(process):
        raise RuntimeError('fixture: terminate failed')
    monkeypatch.setattr(process_management, 'terminate_process_group', terminate)

    class Unkillable:
        """A leader that refuses kill() and exits on its own about 1.5 s after launch."""

        def __init__(self, inner):
            self.inner = inner

        def poll(self):
            return self.inner.poll()

        def wait(self, timeout=None):
            return self.inner.wait(timeout)

        def kill(self):
            raise PermissionError('fixture: kill refused')

        @property
        def returncode(self):
            return self.inner.returncode
    launched_at = time.time()
    proc = Unkillable(subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(1.5)'], start_new_session=True))
    adapter = SimpleNamespace(ledger=ledger, archive=SimpleNamespace(root=tmp_path), config={})
    slot = SimpleNamespace(proc=proc, cand=SimpleNamespace(candidate_id='g', config_delta={}), launched_at=launched_at, tick_id='t', out_dir=tmp_path / 'w', slot_id=0)
    resource_watch.start(adapter, slot)
    proc._trex_resource_watch.join(timeout=20)
    marker = resource_watch.completed_observation(adapter, slot)
    assert marker['termination_reason'] == 'resource_watch_unavailable' and marker['return_code'] == 0
    assert marker['watcher_failure'].startswith('ValueError: could not convert string to float')
    assert 'terminate_process_group: RuntimeError: fixture: terminate failed' in marker['watcher_failure']
    assert 'kill: PermissionError: fixture: kill refused' in marker['watcher_failure']
    # Settlement charges (ended_at - started_at) / 3600 GPU-h per GPU; the end is taken after the
    # process ended, not when the watcher failed.
    assert marker['ended_at'] - marker['started_at'] >= 1.5
    assert resource_watch.watcher_ended_at(slot) == marker['ended_at']

def test_explicit_legacy_overrun_blocks_new_generation_only(tmp_path):
    ledger = make_ledger(tmp_path, lease_overrun_policy='operator_acknowledgement')
    ledger.reserve_wave(request_id='wave', launches=[{'candidate_id': c, 'native_cap_gpu_h': 0.1, 'lease_expires_at': time.time() + 600} for c in ('a', 'b')])
    ledger.dispatch_generation('a', token='ta')
    ledger.offer('a', rows=[row(ledger, 0)])
    ledger.charge_generation('a', cumulative_gpu_h=0.1 + 1e-09, final=True, full_launch_evaluation=a5x_decision_rules())
    state = ledger.read()
    assert state['resource_violation'] is None and state['lease_overruns']['native:a']['acknowledged'] is None
    assert 'Native lease overrun: a' in ledger.barrier()['resource_violation']
    oid = next(iter(state['obligations']))
    ledger.claim_evaluation(oid, token='L1')
    add_observation(ledger, 'a', state['batches']['a']['final_rows'][0])
    obs = next(iter(observation_ledger.records(ledger.read())))
    observation_ledger.claim(ledger, obs, token='O1')
    with pytest.raises(ValueError, match='overrun'):
        ledger.dispatch_generation('b', token='tb')
    ledger.acknowledge_overrun(keys=['native:a'], evidence_sha256=digest('operator'), request_id='ack')
    ledger.dispatch_generation('b', token='tb')
    assert T.generation_block_reason(ledger.read()) is None
    assert ledger.read()['spent_gpu_h'] == pytest.approx(0.1 + 1e-09)

def test_recorded_overrun_is_deducted_from_new_commitments(tmp_path):
    ledger = make_ledger(tmp_path, total=0.5)
    reserve(ledger, 'a', native_max_outputs=1)
    ledger.dispatch_generation('a', token='ta')
    ledger.charge_generation('a', cumulative_gpu_h=0.45, final=True, full_launch_evaluation=a5x_decision_rules())
    ledger.acknowledge_overrun(keys=['native:a'], evidence_sha256=digest('operator'), request_id='ack')
    assert ledger.read()['spent_gpu_h'] == pytest.approx(0.45)
    with pytest.raises(ReservationRejected, match='ceiling'):
        reserve(ledger, 'b', native_max_outputs=1)
    reserve(ledger, 'c', native_cap_gpu_h=0.01, native_max_outputs=1)

def test_kill_slack_covers_worst_case_termination():
    from trex.backends.process_management import TERMINATION_GRACE_S
    from trex.execution.resource_watch import POLL_S, kill_slack_s
    for cap_s in (60.0, 600.0, 3600.0, 86400.0):
        assert kill_slack_s(cap_s) >= TERMINATION_GRACE_S + POLL_S
    assert kill_slack_s(10.0) == 5.0
    source = inspect.getsource(__import__('trex.execution.worker_supervision', fromlist=['x']))
    watcher = inspect.getsource(__import__('trex.execution.resource_watch', fromlist=['x']).lease_bounds)
    assert 'kill_slack_s(cap_s)' in source and 'lease_bounds(tranches, worker_slot)' in source
    assert 'ledger.lease(slot.cand.candidate_id)' in watcher

def test_static_requalification_never_clears_a_runtime_outage(bridge):
    (controller, candidate, _) = bridge
    degraded_without_L(bridge)
    controller.ledger.qualify_evaluator(receipt_sha256=digest('startup'), healthy=True)
    state = controller.ledger.read()
    assert state['evaluator_health'] == 'degraded'
    assert state['evaluator_degraded']['static_requalification_receipt'] == digest('startup')

@pytest.mark.parametrize('certified', [True, False])
def test_canary_restores_health_when_no_L_is_left(bridge, tmp_path, monkeypatch, certified):
    from trex.execution import tranche_controller as tc
    (controller, candidate, pdb) = bridge
    oid = degraded_without_L(bridge)
    assert controller.service_evaluator_canary()['status'] == 'unavailable'
    if certified:
        controller.qualification_canary_input = canary_input(controller, pdb)
    else:
        execution_input = canary_input(controller, pdb)
        execution_input.pop('qualification_receipt_sha256')
        controller.config.update(require_qualification=False, evaluator_canary_input=execution_input)
        controller.qualify_evaluator(None)
        assert controller.ledger.read()['evaluator_health'] == 'degraded'
        assert 'qualification_receipt_sha256' not in controller.qualification_canary_input
    assert controller.service_evaluator_canary()['status'] == 'queued'
    pending = []
    controller.queue_evaluations(pending)
    [canary] = controller.canary_candidates()
    assert pending == [canary.candidate_id] and controller.defer_reason([], canary) is None
    out = tmp_path / 'canary'
    out.mkdir()
    controller.guarded_dispatch(canary, lambda : (SimpleNamespace(pid=os.getpid()), out, '', '', 'A', 'B'))
    frozen = controller.qualification_canary_input
    (out / 'af2_refilter_result.json').write_text(json.dumps({'execution_input': {'input_sha256': frozen['file_sha256'], 'seed': 0}, 'metric_audit': {'metric_reference_sha256': frozen['reference_sha256']}}))
    monkeypatch.setattr(tc, 'verify_observation', lambda report, directory: {})
    monkeypatch.setattr(tc.TrancheController, '_verify_evaluator', lambda self, report: None)
    controller.settle(SimpleNamespace(cand=canary, out_dir=out), cumulative_gpu_h=0.002, final=True)
    state = controller.ledger.read()
    assert state['evaluator_health'] == 'healthy'
    assert state['evaluator_degraded']['recovered_by']['kind'] == 'evaluator_canary'
    assert controller.finalized_worker_cost(canary) == pytest.approx(0.002)
    assert controller.maintain()['auto_quarantined'] == [oid]
    assert not controller.ledger.barrier()['blocks_planning']

def test_failed_canaries_are_bounded_and_the_wait_state_is_typed(bridge):
    (controller, candidate, pdb) = bridge
    controller.config = {**controller.config, 'evaluator_canary': {'min_interval_s': 60, 'max_per_outage': 1}}
    degraded_without_L(bridge)
    controller.qualification_canary_input = canary_input(controller, pdb)
    first = controller.service_evaluator_canary()
    controller.ledger.claim_canary(first['canary_id'], token='c1')
    controller.ledger.finish_canary(first['canary_id'], token='c1', cumulative_gpu_h=0.001, verified=False, reason='no receipt')
    later = time.time() + 3600
    assert controller.service_evaluator_canary(now=later)['status'] == 'exhausted'
    wait = controller.wait_state(busy=False, pending=[])
    kinds = {r['kind'] for r in wait['reasons']}
    assert {'evaluator_outage', 'incomplete_L_awaiting_quarantine'} <= kinds
    assert controller.record_wait_state(wait) and (not controller.record_wait_state(wait))
    assert json.loads((controller.archive.root / 'tranche_wait_state.json').read_text())['wait']['reasons']
    controller.ledger.reset_canary_allowance(evidence_sha256=digest('operator'), request_id='reset')
    assert controller.service_evaluator_canary(now=later)['status'] == 'queued'
    assert controller.wait_state(busy=True, pending=[]) is None

def test_controller_waits_instead_of_raising():
    from trex import controller
    source = inspect.getsource(controller._TrancheLoop)
    assert 'Tranche recovery/review required' not in source
    assert 'Provider authority exhausted with unresolved' not in source
    assert 'record_wait_state' in source

def test_explicit_review_time_has_no_hidden_floor(campaign):
    from trex.execution import campaign_runtime as runtime
    from trex.execution.control_actions import validate_shape
    (adapter, evidence) = campaign
    (_, candidate) = built(evidence)
    proposal = action(evidence, candidate)
    proposal['resource_increment']['next_review_after_s'] = 0
    with pytest.raises(ValueError, match='next_review_after_s'):
        validate_shape(proposal)
    proposal['resource_increment']['next_review_after_s'] = 0.001
    validate_shape(proposal)
    reserve(adapter.ledger, 'legacy')
    adapter.ledger.dispatch_generation('legacy', token='tok')
    running = [SimpleNamespace(busy=True, cand=SimpleNamespace(candidate_id='legacy'), launched_at=time.time())]
    adapter.ledger._mutate('legacy_review', {}, lambda s: s['batches']['legacy'].update(next_review_after_s=5, last_review_at=time.time() - 30, lease_expires_at=time.time() + 3))
    assert runtime.review_schedule(adapter, running)["due"] == ['legacy']
    adapter.ledger._mutate('legacy_review2', {}, lambda s: s['batches']['legacy'].update(last_review_at=time.time() - 61))
    assert runtime.review_schedule(adapter, running)["due"] == ['legacy']

def test_planning_signature_ignores_cost_only_changes(bridge):
    from trex import controller as main
    (controller, candidate, pdb) = bridge
    pool = [SimpleNamespace(busy=False, cand=None), SimpleNamespace(busy=True, cand=candidate)]
    before = main._tranche_planning_signature(controller.archive, controller.target, pool, [], controller)
    assert main._tranche_planning_signature(controller.archive, controller.target, pool[:1], [], controller) != before
    assert main._tranche_planning_signature(controller.archive, controller.target, pool, ["queued"], controller) != before
    controller.ledger.dispatch_generation('g', token='t')
    controller.ledger.charge_generation('g', cumulative_gpu_h=0.01)
    after_charge = main._tranche_planning_signature(controller.archive, controller.target, pool, [], controller)
    assert after_charge[0] == before[0] and after_charge[3:6] == before[3:6]
    add_final(bridge)
    changed = main._tranche_planning_signature(controller.archive, controller.target, pool, [], controller)
    assert changed != after_charge

def test_backoff_option_is_typed():
    from trex.execution.tranche_controller import _config_options, replan_after_s
    with pytest.raises(ValueError, match='zero_approval_replan_after_s'):
        _config_options({'zero_approval_replan_after_s': 0})
    with pytest.raises(ValueError, match='evaluator_canary'):
        _config_options({'evaluator_canary': {'min_interval_s': 1}})
    assert replan_after_s({}) == 600.0 and replan_after_s({'zero_approval_replan_after_s': 120}) == 120.0

def test_evidence_probe_skips_campaign_projection(campaign, monkeypatch):
    from trex import live_tick
    from trex.execution import campaign_runtime as runtime
    (adapter, _) = campaign

    def forbidden(*args, **kwargs):
        raise AssertionError('evidence-only probe must not project the campaign context')
    monkeypatch.setattr(runtime, 'project', forbidden)
    summary = live_tick.run_live_tick(adapter.archive, adapter.target, tick_id='probe', tick_id_int=1, elapsed_wall_h=0.01, remaining_wall_h=1.0, evidence_only=True)
    assert 'evidence' in summary

def test_ready_L_dispatch_precedes_the_probe_and_unreaped_workers_count_idle(tmp_path):
    from trex import controller
    from trex.execution.scheduler_accounting import SchedulerMeter, read_observations
    iteration = inspect.getsource(controller._TrancheLoop._iteration)
    assert iteration.index('self._dispatch_ready_L()') < iteration.index('self._decide(')
    assert 'evidence_only' not in inspect.getsource(controller._TrancheLoop)
    meter = SchedulerMeter(tmp_path)
    finished = SimpleNamespace(busy=True, proc=SimpleNamespace(poll=lambda : 0))
    running = SimpleNamespace(busy=True, proc=SimpleNamespace(poll=lambda : None))
    healthy = {'blocks_planning': False, 'evaluator_health': 'healthy'}
    meter.observe([finished, running], barrier=healthy, ready_L=1, pending_generation=0, now=0, activity='awaiting_llm')
    meter.observe([finished, running], barrier=healthy, ready_L=1, pending_generation=0, now=36)
    interval = read_observations(tmp_path)['all_intervals'][0]
    assert interval['finished_unreaped'] == 1 and interval['idle_gpu_h'] == pytest.approx(0.01)
    assert interval['idle_cause'] == 'awaiting_llm'

def test_running_L_resolved_only_after_fencing(tmp_path):
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    ledger.offer('g', rows=[row(ledger, 0), row(ledger, 1)])
    (alive, dead) = sorted(ledger.read()['obligations'])
    ledger.claim_evaluation(alive, token='t_alive')
    ledger.acknowledge_process(alive, token='t_alive', process=live_process())
    args = ['--archive-root', str(tmp_path), 'resolve-held', '--charged-gpu-h', '.01', '--failure-class', 'process_exit', '--process-absence', 'test']
    with pytest.raises(SystemExit, match='still alive'):
        operator(args[:3] + ['--obligation-id', alive] + args[3:])
    ledger.claim_evaluation(dead, token='t_dead')
    ledger.acknowledge_process(dead, token='t_dead', process=dead_process())
    operator(args[:3] + ['--obligation-id', dead] + args[3:])
    assert ledger.read()['obligations'][dead]['status'] == 'queued'
    remote = {**dead_process(), 'node': 'elsewhere'}
    ledger.hold_uncertain_attempt(alive, reason='test')
    state = ledger.read()
    state_obs = state['obligations'][alive]
    assert state_obs['status'] == 'held'
    ledger._mutate('remote', {}, lambda s: s['obligations'][alive]['attempts'][-1].update(process=remote))
    with pytest.raises(SystemExit, match='remote-fence'):
        operator(args[:3] + ['--obligation-id', alive] + args[3:])
    operator(args[:3] + ['--obligation-id', alive] + args[3:] + ['--remote-fence', 'sacct: job ended'])
    assert ledger.read()['obligations'][alive]['failure_reason'].startswith('operator_resolved_held')

def test_observation_attempts_are_held_at_restart_and_operator_resolvable(bridge):
    (controller, candidate, _) = bridge
    add_final(bridge)
    controller.observe_generation(candidate, cumulative_gpu_h=0.001, final=True)
    row_ = controller.ledger.read()['batches']['g']['final_rows'][0]
    add_observation(controller.ledger, 'g', row_)
    oid = next(iter(observation_ledger.records(controller.ledger.read())))
    observation_ledger.claim(controller.ledger, oid, token='o1')
    controller.assert_recovery_settled()
    assert controller.recover_auxiliary_attempts()['held_observations'] == [oid]
    assert observation_ledger.records(controller.ledger.read())[oid]['status'] == 'held'
    operator(['--archive-root', str(controller.archive.root), 'resolve-observation-held', '--observation-id', oid, '--charged-gpu-h', '.001', '--failure-class', 'input_invalid', '--process-absence', 'restart'])
    assert observation_ledger.records(controller.ledger.read())[oid]['status'] == 'incomplete'

def test_cpu_only_auxiliary_work_is_cpu_core_hours_outside_the_worker_pool(tmp_path):
    ledger = ph_ledger(tmp_path)
    spent = ledger.read()['spent_gpu_h']
    ledger.reserve_ph_auxiliary(charge_id='prep', kind='center_preparation', job_id='j', gpu_h=0.0, cpu_core_h=0.5, receipt_sha256=digest('job'), basis='cpu_core_h_outside_worker_pool')
    assert ledger.summary()['ph_spent_plus_committed']['cpu_core_h'] >= 0.5
    ledger.settle_ph_auxiliary('prep', gpu_h=0.0, cpu_core_h=0.2, receipt_sha256=digest('cost'), basis='measured')
    state = ledger.read()
    assert state['spent_gpu_h'] == spent
    assert state['ph_auxiliary_costs']['prep']['reservation_basis'] == 'cpu_core_h_outside_worker_pool'
    ledger.reserve_ph_auxiliary(charge_id='prep2', kind='center_preparation', job_id='j2', gpu_h=0.0, cpu_core_h=0.1, receipt_sha256=digest('job2'), basis='cpu_core_h_outside_worker_pool')
    ledger.settle_ph_auxiliary('prep2', gpu_h=0.0, cpu_core_h=0.3, receipt_sha256=digest('cost2'), basis='measured')
    assert 'ph_auxiliary:prep2' in ledger.read()['lease_overruns']

def test_pre_claim_failures_are_terminal_and_stale_candidates_only_dropped(bridge):
    from trex.execution.dispatch import PermanentDispatchSkip
    (controller, candidate, _) = bridge
    add_final(bridge)
    controller.observe_generation(candidate, cumulative_gpu_h=0.001, final=True)
    [evaluation] = controller.evaluation_candidates()
    stale = replace(evaluation, config_delta={**evaluation.config_delta, 'attempt': 2})
    with pytest.raises(PermanentDispatchSkip, match='stale'):
        controller.guarded_dispatch(stale, lambda : None)
    oid = evaluation.config_delta['tranche_obligation_id']
    assert controller.ledger.read()['obligations'][oid]['status'] == 'queued'
    frozen = controller.frozen_parent(evaluation)
    Path(frozen['reference_path']).write_text('corrupted')
    with pytest.raises(PermanentDispatchSkip, match='input_invalid'):
        controller.guarded_dispatch(evaluation, lambda : pytest.fail('must not launch'))
    obligation = controller.ledger.read()['obligations'][oid]
    assert obligation['status'] == 'incomplete' and obligation['failure_class'] == 'input_invalid'
    assert obligation['attempts'][-1]['pre_claim'] and obligation['reserved_gpu_h'] == 0
    assert controller.evaluation_candidates() == []

def test_ledger_pre_claim_finish_and_operator_close(tmp_path):
    first = make_ledger(tmp_path / 'a')
    reserve(first)
    first.offer('g', rows=[row(first, 0)])
    oid = next(iter(first.read()['obligations']))
    first.finish_evaluation(oid, token='pre', cumulative_gpu_h=0.0, failure_reason='frozen input changed', failure_class='input_invalid')
    first.finish_evaluation(oid, token='pre', cumulative_gpu_h=0.0, failure_reason='frozen input changed', failure_class='input_invalid')
    assert first.read()['obligations'][oid]['status'] == 'incomplete'
    with pytest.raises(ValueError):
        first.finish_evaluation(oid, token='other', cumulative_gpu_h=0.0, failure_reason='x', failure_class='input_invalid')
    second = make_ledger(tmp_path / 'b')
    reserve(second)
    second.offer('g', rows=[row(second, 0)])
    oid = next(iter(second.read()['obligations']))
    with pytest.raises(ValueError, match='settled terminal'):
        second.quarantine_and_continue(request_id='auto', obligation_ids=[oid], evidence_sha256=digest('x'), mode='automatic')
    second.quarantine_and_continue(request_id='op', obligation_ids=[oid], evidence_sha256=digest('x'))
    obligation = second.read()['obligations'][oid]
    assert obligation['quarantined'] and obligation['terminal_basis'] == 'operator_closed_before_claim'

def test_untyped_transaction_errors_become_typed_receipts(campaign, monkeypatch):
    from trex.execution.control_actions import ActionRejected, apply_actions
    (adapter, evidence) = campaign
    adapter.ledger.configure_ph({'gpu_h': 0.5, 'cpu_core_h': 8.0, 'total_cpu_core_h': 16.0, 'max_gpu_fraction': 0.1}, L_cpu_threads=4)

    def broken(state, **kwargs):
        raise KeyError('ph_limits')
    from trex.execution.tranches import TrancheLedger
    monkeypatch.setattr(TrancheLedger, '_release_ph', staticmethod(broken))
    stop = action(evidence, None, verb='stop', kind='campaign', local=adapter.target.target_id)
    before = adapter.ledger.read()
    with pytest.raises(ActionRejected) as error:
        apply_actions(adapter, evidence.task_context, [stop], [], decision_id='stop')
    assert error.value.code == 'action_state_invalid' and adapter.ledger.read() == before

def test_unreadable_frozen_observation_input_is_a_typed_rejection(tmp_path):
    from trex.observations.requests import ObservationRejected, _verify_frozen
    with pytest.raises(ObservationRejected) as error:
        _verify_frozen({'path': str(tmp_path / 'missing.pdb'), 'file_sha256': digest('x'), 'reference_path': str(tmp_path / 'missing.pdb'), 'reference_sha256': digest('x')})
    assert error.value.code == 'observation_input_invalid'

def test_scheduler_log_is_append_only_and_summary_bounded(tmp_path):
    from trex.execution.scheduler_accounting import RECENT_INTERVALS, SchedulerMeter, read_observations
    slots = [SimpleNamespace(busy=False), SimpleNamespace(busy=True)]
    healthy = {'blocks_planning': False, 'evaluator_health': 'healthy'}
    seed = SchedulerMeter(tmp_path)
    seed.segment = 'old'
    seed.observe(slots, barrier=healthy, ready_L=0, pending_generation=0, now=0,
                 activity='io', queue={'oldest_ready_age_s': 5.0})
    seed.observe(slots, barrier=healthy, ready_L=0, pending_generation=0, now=1)
    original_log = seed.log_path.read_bytes()
    meter = SchedulerMeter(tmp_path)
    for i in range(RECENT_INTERVALS + 10):
        meter.observe(slots, barrier=healthy, ready_L=0, pending_generation=0, now=100 + i)
    meter.observe(slots, barrier=healthy, ready_L=0, pending_generation=0, now=50)
    meter.observe(slots, barrier=healthy, ready_L=0, pending_generation=0, now=51)
    summary = json.loads(meter.path.read_text())
    assert len(summary['intervals']) == RECENT_INTERVALS
    assert summary['segment_breaks'][-1]['reason'] == 'clock_step_back'
    everything = read_observations(tmp_path)['all_intervals']
    assert len(everything) == RECENT_INTERVALS + 10 + 1 and everything[0]['segment'] == 'old'
    assert summary['max_oldest_L_ready_age_s'] == 5.0
    assert meter.log_path.read_bytes().startswith(original_log)
    assert summary['allocated_observed_gpu_h'] == pytest.approx(sum(row['allocated_gpu_h'] for row in everything))

def test_observations_of_paired_arms_are_ph_lane_work(tmp_path):
    from trex.tests.fixtures.proton_admission import paired_launch
    from trex.proton.contracts import arm_key, paired_arms
    ledger = ph_ledger(tmp_path)
    group = digest('ph')
    contract = {'comparison_group_id': group, 'design_keys': [arm_key(group, a) for a in paired_arms()], 'cpu_cap_core_h': 0.4, 'stage': 'A', 'family': 'H', 'origin_parent_key': digest(['parent', 'ph'])}
    ledger.reserve_wave(request_id='wave', launches=[{'candidate_id': 'ph', 'native_cap_gpu_h': 0.1, 'lease_expires_at': time.time() + 600, 'paired_contract': contract}, {'candidate_id': 'core', 'native_cap_gpu_h': 0.1, 'lease_expires_at': time.time() + 600, 'native_max_outputs': 1}])
    ledger.offer('ph', rows=[{**row(ledger, 0), 'design_key': contract['design_keys'][0]}])
    ledger.offer('core', rows=[row(ledger, 1)])
    before = ledger.summary()['ph_spent_plus_committed']['gpu_h']
    paired_row = ledger.read()['batches']['ph']['final_rows'][0]
    add_observation(ledger, 'ph', paired_row, key='ph_obs')
    add_observation(ledger, 'core', ledger.read()['batches']['core']['final_rows'][0], key='core_obs')
    records = {r['batch_id']: r for r in observation_ledger.records(ledger.read()).values()}
    assert records['ph']['cost_lane'] == 'ph' and records['core']['cost_lane'] == 'core'
    assert ledger.summary()['ph_spent_plus_committed']['gpu_h'] == pytest.approx(before + 0.02)
    with pytest.raises(ReservationRejected, match='pH commitment'):

        def big(state):
            observation_ledger.add(state, request_key=digest('huge'), kind='mouse_refold', protocol_id='p', protocol_spec_sha256=digest('s'), molecule_key=paired_row['molecule_key'], batch_id='ph', input_ref=paired_row['source_ref'], frozen={'source_ref': paired_row['source_ref']}, request_identity={'k': 'huge'}, execution_family='observation_af2', attempt_cap_gpu_h=5.0, max_attempts=2, barrier_contract='advisory_non_blocking', alias=digest('a'), request={'request_id': 'huge'})
        ledger._mutate('too_big', {}, big)

def test_one_tail_extension_rule_for_both_entry_points():
    from trex.execution import control_actions
    assert '_extend_tail' in inspect.getsource(control_actions.apply_actions)
    assert '_extend_tail' in inspect.getsource(TrancheLedger.evaluate_more)
    body = inspect.getsource(control_actions.apply_actions)
    assert '_new_round(state, local, request_id' not in body

def test_campaign_denominator_names_its_basis(campaign):
    from trex.execution import campaign_runtime as runtime
    (adapter, evidence) = campaign
    context = runtime.project(adapter, replace(evidence, task_context={}))
    denominator = context['parent_supply']['cost_denominator']
    assert denominator['spent_worker_GPU_h'] == adapter.ledger.read()['spent_gpu_h']
    assert 'not the SU objective denominator' in denominator['basis']
    assert 'outside the worker pool' in denominator['basis'] and denominator['cpu_core_h_outside_worker_pool'] == 0

def test_sampled_gaps_restart_the_unavailability_episode(campaign):
    (adapter, evidence) = campaign
    adapter.ledger.configure_ph({'gpu_h': 0.5, 'cpu_core_h': 8.0, 'total_cpu_core_h': 16.0, 'max_gpu_fraction': 0.1}, L_cpu_threads=4)
    adapter.config = {**adapter.config, 'proton': {'limits': {}, 'L_cpu_threads': 4, 'release_on_lane_unavailable_after_s': 600.0}}
    cap = {'qualification_status': 'qualified', 'executable': True, 'availability': 'available'}
    down = {**evidence.task_context, 'capabilities': {'proton_pottsmpnn_redesign': cap}, 'proton_plans': [], 'parent_supply': {'lane_status': 'unavailable', 'lane_reasons': ['registry: fixture']}}
    t0 = 1000000.0
    for elapsed in (0.0, 140.0, 280.0, 420.0, 560.0):
        assert adapter.review_ph_reservation(down, now=t0 + elapsed) is None
    assert adapter.review_ph_reservation(down, now=t0 + 600.0)['reason'] == 'lane_unavailable'
    other = adapter.ledger
    other._mutate('reset', {}, lambda s: s.update(ph_reservation_release=None, ph_lane_unavailable=None))
    for elapsed in (0.0, 100.0, 700.0):
        assert adapter.review_ph_reservation(down, now=t0 + 10000 + elapsed) is None
    state = other.read()
    assert state['ph_lane_unavailable']['since'] == t0 + 10700.0
    assert state['ph_lane_unavailable_history'][-1]['closed_by'] == 'continuity_unproven_observation_gap'

def test_repeated_deterministic_signature_on_distinct_inputs_is_evaluator_wide(tmp_path):
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    ledger.offer('g', rows=[row(ledger, n) for n in range(4)])
    oids = sorted(ledger.read()['obligations'], key=lambda o: ledger.read()['obligations'][o]['molecule_key'])

    def fail(oid, signature, token):
        ledger.claim_evaluation(oid, token=token)
        ledger.finish_evaluation(oid, token=token, cumulative_gpu_h=0.001, failure_reason='ValueError', failure_class='input_invalid', failure_signature=signature)
    fail(oids[0], 'ValueError: PAE head # not qualified', 't0')
    assert ledger.read()['evaluator_health'] == 'healthy'
    fail(oids[1], 'ValueError: chain <path> malformed', 't1')
    assert ledger.read()['evaluator_health'] == 'healthy'
    fail(oids[2], 'ValueError: PAE head # not qualified', 't2')
    assert ledger.read()['evaluator_health'] == 'healthy'
    fail(oids[3], 'ValueError: PAE head # not qualified', 't3')
    state = ledger.read()
    assert state['evaluator_health'] == 'degraded'
    assert state['evaluator_degraded']['last_failure_class'] == 'input_invalid_repeated_signature'
    assert all((state['obligations'][o]['status'] == 'incomplete' for o in oids))

def test_failure_signature_masks_paths_and_numbers(tmp_path):
    from trex.execution.tranche_controller import EvaluationFailure, failure_signature
    log_one = tmp_path / 'one.log'
    log_two = tmp_path / 'two.log'
    log_one.write_text('Traceback (most recent call last):\nValueError: PAE head 31.75 not qualified for /a/b/x1.pdb\n')
    log_two.write_text('Traceback (most recent call last):\nValueError: PAE head 31.0 not qualified for /c/y2.pdb\n')

    def slot(log):
        return SimpleNamespace(proc=SimpleNamespace(returncode=1, _trex_worker_log_path=log), out_dir=tmp_path, interruption_reason='', cand=SimpleNamespace(method_family='structure_refilter'))
    exc = EvaluationFailure('missing_receipt', 'no receipt')
    (one, two) = (failure_signature(slot(log_one), exc), failure_signature(slot(log_two), exc))
    assert one is not None and two is not None
    assert one == two and '/a/b' not in one

def test_pending_numeric_tier_parents_block_no_eligible_parent_release(campaign):
    from trex.execution.tranche_controller import TrancheController
    pending = TrancheController.pending_numeric_tier_parents
    measured = {'PH_admissible_parents': {'value': 0, 'status': 'measured', 'by_admission_status': {'review_required': 0}}}
    assert pending({'supply_summary': measured, 'admissions': []}) == 0
    aggregate = {'PH_admissible_parents': {'value': 0, 'status': 'measured', 'by_admission_status': {'review_required': 2}}}
    assert pending({'supply_summary': aggregate, 'admissions': []}) == 2
    unknown = {'PH_admissible_parents': {'value': 0, 'status': 'measured'}}
    assert pending({'supply_summary': unknown, 'admissions': []}) is None
    assert pending({'supply_summary': measured}) is None
    review = [{'tier': 'PH-P0', 'status': 'review_required'}]
    assert pending({'supply_summary': measured, 'admissions': review}) == 1
    incomplete = [{'tier': 'PH-P1', 'status': 'incomplete'}]
    assert pending({'supply_summary': measured, 'admissions': incomplete}) == 1
    (adapter, evidence) = campaign
    adapter.ledger.configure_ph({'gpu_h': 0.5, 'cpu_core_h': 8.0, 'total_cpu_core_h': 16.0, 'max_gpu_fraction': 0.1}, L_cpu_threads=4)
    adapter.config = {**adapter.config, 'proton': {'limits': {}, 'L_cpu_threads': 4, 'release_unused_if_no_eligible_parent_after_gpu_h': 0.0}}
    cap = {'qualification_status': 'qualified', 'executable': True, 'availability': 'available'}
    context = {**evidence.task_context, 'capabilities': {'proton_pottsmpnn_redesign': cap}, 'proton_plans': [], 'parent_supply': {'lane_status': 'available', 'lane_reasons': [], 'supply_summary': measured, 'admissions': review}}
    assert adapter.review_ph_reservation(context) is None
    context['parent_supply']['admissions'] = []
    assert adapter.review_ph_reservation(context)['reason'] == 'no_eligible_parent'

def test_production_start_refuses_a_ph_lane_that_can_never_execute(bridge, tmp_path, monkeypatch):
    from trex.execution import campaign_runtime, tranche_controller
    from trex.tests.fixtures.proton_lane_failure_boundaries import PROTON, production_config
    (adapter, _, _) = bridge
    config = production_config(adapter, tmp_path, monkeypatch)
    config['proton'] = {'limits': {'gpu_h': 0.5, 'cpu_core_h': 8.0, 'total_cpu_core_h': 16.0, 'max_gpu_fraction': 0.1}, 'L_cpu_threads': 4}
    config['campaign']['capabilities'] = {PROTON: {'qualification_receipt': 'x', 'qualification_sha256': digest('x')}}
    unqualified = {'executable': False, 'availability': 'unavailable', 'unavailable_class': 'configuration', 'unavailable_reason': 'not_executable: availability=available, qualification_status=qualification_only'}
    monkeypatch.setattr(campaign_runtime, 'capabilities', lambda a: {'fixture': {'executable': True}, PROTON: dict(unqualified)})
    with pytest.raises(ValueError, match='remove the pH lane before starting'):
        tranche_controller.TrancheController(Archive(tmp_path / 'fresh'), target=adapter.target, target_pdb=adapter.target_pdb, config=config)
    assert not (tmp_path / 'fresh' / 'tranche_controller_config.json').exists()
    plugin = {**unqualified, 'unavailable_class': 'recoverable', 'unavailable_reason': 'plugin_not_loaded: fixture'}
    monkeypatch.setattr(campaign_runtime, 'capabilities', lambda a: {'fixture': {'executable': True}, PROTON: dict(plugin)})
    started = tranche_controller.TrancheController(Archive(tmp_path / 'recoverable'), target=adapter.target, target_pdb=adapter.target_pdb, config=config)
    assert started.optional_lanes[PROTON]['unavailable_class'] == 'recoverable'
    monkeypatch.setattr(campaign_runtime, 'capabilities', lambda a: {'fixture': {'executable': True}, PROTON: dict(unqualified)})
    tranche_controller.TrancheController(Archive(tmp_path / 'recoverable'), target=adapter.target, target_pdb=adapter.target_pdb, config=config)
    source = inspect.getsource(campaign_runtime._proton_capability)
    plugin_branch = source[source.index('plugin_not_loaded'):]
    assert 'unavailable_class="recoverable"' in plugin_branch[:300]

def test_released_never_started_paired_block_frees_its_group(tmp_path):
    from trex.proton.budget import ledger_stage_a_blocks, stage_admission
    from trex.proton.registry import reserved_groups
    from trex.tests.fixtures.proton_admission import paired_launch
    ledger = ph_ledger(tmp_path)
    contract = paired_launch(ledger, lease_expires_at=time.time() + 0.5)
    ledger._mutate('pre_d_r2_lease', {}, lambda state: state['batches']['ph'].pop('lease_set_at', None))
    time.sleep(0.6)
    assert ledger.release_undispatchable() == {'ph': 'lease_expired_before_dispatch'}
    state = ledger.read()
    assert T.never_started(state['batches']['ph'])
    assert contract['comparison_group_id'] not in reserved_groups(state)
    assert ledger_stage_a_blocks(state) == {}
    assert stage_admission(state, contract)['allowed']
    paired_launch(ledger, name='ph_again', group=contract['comparison_group_id'])
    state = ledger.read()
    third = {'candidate_id': 'ph_third', 'cap_gpu_h': 0.1}
    with pytest.raises(ValueError, match='already reserved'):
        TrancheLedger.paired_contract(state, {'paired_contract': contract}, third)

def test_independent_proton_lease_does_not_inherit_pilot_native_floor(campaign, monkeypatch):
    from trex.execution import campaign_runtime as runtime
    from trex.execution.control_actions import apply_actions
    from trex.proton import registry
    from trex.tests.fixtures.campaign_control import launch
    (adapter, evidence) = campaign
    (_, candidate) = built(evidence)
    authority = {'request': {'cpu_threads': 4}}
    candidate = replace(candidate, method_family='proton_pottsmpnn_redesign', intent_contract={**candidate.intent_contract, 'proton_execution': authority})
    cap = dict(evidence.task_context['capabilities']['proteinmpnn_redesign'])
    monkeypatch.setattr(runtime, 'capabilities', lambda adapter_: {'proton_pottsmpnn_redesign': cap})
    monkeypatch.setattr(registry, 'execution_contract', lambda *args: authority)
    adapter.config = {**adapter.config, 'proton': {'pilot_block_caps': {'native_gpu_h': 0.5, 'native_cpu_core_h': 2.0}}}
    context = {**evidence.task_context, 'capabilities': {'proton_pottsmpnn_redesign': cap}}
    apply_actions(adapter, context, [action(evidence, candidate, budget=0.1)], [candidate], decision_id='independent', selected_launches=[launch(candidate)])
    batch = adapter.ledger.read()['batches'][candidate.candidate_id]
    assert 'admission_mode' not in batch
    assert batch['native_resource'] == 'cpu'
    assert batch['cap_gpu_h'] == 0.0 and batch['cap_wall_h'] == 0.1
    assert batch['native_cpu_threads'] == 4 and batch['cpu_cap_core_h'] == 0.4
