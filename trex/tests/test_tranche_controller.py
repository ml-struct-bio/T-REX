from trex.schemas import ActionCandidate
import json
import time
from dataclasses import replace
from types import SimpleNamespace
import pytest
from trex.archive import Archive
from trex.af2_observation import file_sha256
from trex.execution.tranche_controller import TrancheController
from trex.identity import digest, pose_identity
from trex.output_identity import chain_sequences
from trex.schemas import ActionCandidate, ResultRecord, TargetConstraint
from trex.tests.fixtures.fake_generator_plugin import register as register_fake_generator

from trex.tests.fixtures.tranche_controller import write_pdb, bridge, add_final  # noqa: F401


def test_frozen_primary_survives_native_path_change_and_queue_replay(bridge):
    (controller, candidate, pdb) = bridge
    add_final(bridge, status='rejected')
    controller.observe_generation(candidate, cumulative_gpu_h=0.001, final=False)
    pending = []
    controller.queue_evaluations(pending)
    original = list(pending)
    controller.queue_evaluations(pending)
    assert pending == original and len(original) == 1
    action = controller.evaluation_candidates()[0]
    frozen = controller.frozen_parent(action)
    original_sha = frozen['file_sha256']
    write_pdb(pdb, binder='HIS')
    assert file_sha256(pdb) != original_sha
    assert controller.frozen_parent(action)['file_sha256'] == original_sha
    from pathlib import Path
    Path(frozen['reference_path']).write_text('corrupted')
    with pytest.raises(ValueError, match='changed'):
        controller.frozen_parent(action)

def test_accepted_and_rejected_share_pool_no_score_ranking(bridge, tmp_path):
    (controller, candidate, _) = bridge
    other = tmp_path / 'other.pdb'
    write_pdb(other, binder='HIS')
    add_final(bridge, 'accepted', ordinal=2)
    add_final(bridge, 'rejected', status='rejected', path=other, ordinal=1)
    controller.observe_generation(candidate, cumulative_gpu_h=0.002, final=True)
    rows = controller.ledger.read()['batches']['g']['final_rows']
    assert [r['source_ref']['local_id'] for r in rows] == ['rejected', 'accepted']
    assert len(controller.evaluation_candidates()) == 2

def test_invalid_final_is_counted_without_af2_obligation_or_lost_cost(bridge):
    (controller, candidate, pdb) = bridge
    pdb.write_text('not a structure')
    add_final(bridge)
    controller.observe_generation(candidate, cumulative_gpu_h=0.01, final=True)
    summary = controller.ledger.summary()
    assert summary['spent_gpu_h'] == 0.01
    assert summary['batches']['g']['invalid_final_rows'] == 1
    assert summary['batches']['g']['final_rows'] == 1
    assert not controller.evaluation_candidates()

def test_archive_revision_is_checked_at_dispatch(bridge):
    (controller, candidate, _) = bridge
    add_final(bridge)
    controller.observe_generation(candidate, cumulative_gpu_h=0.001, final=True)
    action = controller.evaluation_candidates()[0]
    path = controller.archive.root / 'result_records.jsonl'
    body = json.loads(path.read_text())
    body['metrics']['fabricated'] = 99
    path.write_text(json.dumps(body) + '\n')
    with pytest.raises(ValueError, match='revision'):
        controller.frozen_parent(action)

def test_dispatch_cannot_duplicate_claim_and_crash_leaves_hold(bridge):
    (controller, candidate, _) = bridge
    add_final(bridge)
    controller.observe_generation(candidate, cumulative_gpu_h=0.001, final=True)
    action = controller.evaluation_candidates()[0]

    def crashed():
        raise OSError('Popen acknowledgement failed')
    with pytest.raises(OSError):
        controller.guarded_dispatch(action, crashed)
    assert next(iter(controller.ledger.read()['obligations'].values()))['status'] == 'held'
    with pytest.raises(ValueError, match='not claimable'):
        controller.guarded_dispatch(action, lambda : None)

def test_current_queue_ready_L_priority_and_streaming_capacity(bridge):
    from trex.controller import _prioritize_pending_queue, _high_cost_dispatch_defer_reason
    (controller, candidate, _) = bridge
    add_final(bridge)
    controller.observe_generation(candidate, cumulative_gpu_h=0.001, final=False)
    evaluation = controller.evaluation_candidates()[0]
    pending = [candidate.candidate_id, evaluation.candidate_id]
    _prioritize_pending_queue(controller.archive, pending, {x.candidate_id: x for x in [candidate, evaluation]})
    assert pending[0] == evaluation.candidate_id
    free = SimpleNamespace(busy=False, cand=None)
    native = SimpleNamespace(busy=True, cand=candidate)
    assert _high_cost_dispatch_defer_reason([native, free], candidate, controller.archive) is None
    assert _high_cost_dispatch_defer_reason([native, free], evaluation, controller.archive) is None
    assert _high_cost_dispatch_defer_reason([free], candidate, controller.archive) is None

def test_pose_identity_ignores_path_header_atom_order_but_not_transform(tmp_path):
    (first, second) = (tmp_path / 'a.pdb', tmp_path / 'b.pdb')
    write_pdb(first)
    second.write_text('REMARK renamed file\n' + first.read_text())
    options = {'target_chains': ('A',), 'binder_chain': 'B'}
    assert pose_identity(first, **options) == pose_identity(second, **options)
    write_pdb(second, shift=0.001)
    assert pose_identity(first, **options)['pose_sha256'] != pose_identity(second, **options)['pose_sha256']

def test_unqualified_adaptive_mode_rejected(bridge):
    (controller, _, _) = bridge
    with pytest.raises(ValueError, match='Unknown sequence-tranche execution mode'):
        TrancheController(controller.archive, target=controller.target, target_pdb=controller.target_pdb, config={**controller.config, 'mode': 'adaptive'})

def test_wrong_evaluation_receipt_is_ineligible_before_archive_write(bridge):
    from trex.campaign.runtime import WorkerSlot
    from trex.execution.worker_accounting import append_charged_result
    from trex.success_criteria import is_strict_success
    (controller, candidate, _) = bridge
    add_final(bridge)
    controller.observe_generation(candidate, cumulative_gpu_h=0.001, final=True)
    action = controller.evaluation_candidates()[0]
    record = ResultRecord('wrong_report', [action.candidate_id], controller.target.target_id, 'structure_refilter',  {'pLDDT': 99.0, 'iPAE': 0.01, 'binder_scRMSD': 0.1},   0.001, 'ok', {'evaluation_status': 'complete', 'canonical_evaluation_class': 'strict'})
    assert is_strict_success(record.metrics)
    slot = WorkerSlot(0, '0', cand=action, out_dir=controller.archive.root / 'wrong_report', launched_at=time.time())
    append_charged_result(controller.archive, slot, record, observed_at=time.time())
    stored = next((r for r in controller.archive.iter_records(ResultRecord) if r.result_id == record.result_id))
    assert not is_strict_success(stored.metrics)
    assert stored.bins['evaluation_status'] == 'incomplete'
    assert stored.gpu_h == 0.001

def test_stale_attempt_cannot_consume_retry_or_reuse_old_candidate(bridge):
    (controller, candidate, _) = bridge
    add_final(bridge)
    controller.observe_generation(candidate, cumulative_gpu_h=0.001, final=True)
    first = controller.evaluation_candidates()[0]
    oid = first.config_delta['tranche_obligation_id']
    controller.ledger.claim_evaluation(oid, token='a1')
    controller.ledger.finish_evaluation(oid, token='a1', cumulative_gpu_h=0.001, failure_reason='worker_failed', failure_class='process_exit')
    with pytest.raises(ValueError, match='different attempt'):
        controller.frozen_parent(first)
    second = controller.evaluation_candidates()[0]
    assert second.candidate_id != first.candidate_id
    pending = [first.candidate_id]
    controller.queue_evaluations(pending)
    assert pending == [second.candidate_id]
    controller.ledger.claim_evaluation(oid, token='a2')
    stale = SimpleNamespace(cand=first)
    controller.settle(stale, cumulative_gpu_h=0.001, final=True)
    assert controller.ledger.read()['obligations'][oid]['status'] == 'running'

def test_restart_claim_without_process_receipt_blocks_dispatch(bridge):
    (controller, candidate, _) = bridge
    controller.ledger.dispatch_generation(candidate.candidate_id, token='maybe_spawned')
    with pytest.raises(RuntimeError, match='recovery receipts'):
        controller.assert_recovery_settled()

def test_scheduler_idle_intervals_are_nonoverlapping_and_segmented(tmp_path):
    from trex.execution.scheduler_accounting import SchedulerMeter
    slots = [SimpleNamespace(busy=True), SimpleNamespace(busy=False)]
    barrier = {'blocks_planning': True, 'evaluator_health': 'healthy'}
    meter = SchedulerMeter(tmp_path)
    meter.observe(slots, barrier=barrier, ready_L=0, pending_generation=0, now=100)
    meter.observe(slots, barrier=barrier, ready_L=0, pending_generation=0, now=136)
    meter.observe(slots, barrier=barrier, ready_L=1, pending_generation=0, now=172)
    meter.observe(slots, barrier=barrier, ready_L=0, pending_generation=0, now=170)
    assert json.loads(meter.path.read_text())['segment_breaks'][-1]['reason'] == 'clock_step_back'
    resumed = SchedulerMeter(tmp_path)
    resumed.observe(slots, barrier=barrier, ready_L=0, pending_generation=0, now=500)
    state = json.loads(meter.path.read_text())
    assert state['allocated_observed_gpu_h'] == pytest.approx(0.04)
    assert state['barrier_idle_gpu_h'] == pytest.approx(0.02)
    assert state['barrier_idle_fraction_of_observed_allocation'] == pytest.approx(0.5)
    assert len(state['intervals']) == 2

def test_main_fixed_wave_drains_and_resume_does_not_spawn_again(bridge, tmp_path, monkeypatch):
    """Real controller loop and CPU children; only predictor/preflight are fixtures."""
    import subprocess
    import sys
    from trex import controller
    from trex.campaign.runtime import ControllerLoopConfig, RuntimePaths
    from trex.execution.progress_checkpoint import ProgressCheckpointResult
    from trex.schemas import to_jsonable
    (original, generation, pdb) = bridge
    config = {**original.config, 'fixed_wave': [to_jsonable(generation)], 'evaluator_qualification_report': 'fixture-only'}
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

    def tick(*args, **kwargs):
        assert kwargs.get('evidence_only'), 'pipeline qualification must not call adaptive planning'
        return {'evidence': {'state_label': 'low_evidence', 'n_all_results': 0, 'run_su_count': 0}}
    monkeypatch.setattr(controller, 'run_live_tick', tick)
    started = []

    def launch(candidate, **kwargs):
        output = root / candidate.candidate_id
        output.mkdir(exist_ok=True)
        # The fake native worker must emit the launch metadata consumed at parse.
        (output / 'launch.json').write_text(json.dumps({
            'candidate_id': candidate.candidate_id, 'family': candidate.method_family,
            'method_definition': {'family': candidate.method_family,
                                  'runtime_bucket_id': 'fixture'}}))
        proc = subprocess.Popen([sys.executable, '-c', 'pass'], start_new_session=True)
        started.append(candidate.candidate_id)
        return (proc, output, str(pdb), candidate.parent_result_id or '', 'A', 'B')
    monkeypatch.setattr(controller, '_dispatch_candidate_unchecked', launch)

    def native_parser(output, ctx):
        return [ResultRecord('native1', list(ctx.parent_ids), ctx.target_id, 'fake_generator',  {},   0.0, 'ok', {'final_emission_ordinal': '0'}, {'pdb_path': str(pdb)})]

    def af2_parser(output, ctx):
        return [ResultRecord('L1', list(ctx.parent_ids), ctx.target_id, 'structure_refilter',  {'pLDDT': 95.0, 'iPAE': 0.1, 'binder_scRMSD': 0.5},   0.0, 'ok', {'evaluation_status': 'complete', 'canonical_evaluation_class': 'strict'}, {'pdb_path': str(pdb)})]
    from trex.tests.fixtures import fake_generator_plugin
    monkeypatch.setattr(fake_generator_plugin, 'parse_records', native_parser)
    monkeypatch.setattr(controller, 'parse_af2_refilter_output', af2_parser)
    argv = ['--archive-root', str(root), '--target-constraint', str(target_path), '--target-pdb', str(original.target_pdb), '--enabled-families', 'fake_generator,structure_refilter', '--worker-gpus', '0', '--max-wall-h', '1', '--llm-model', 'claude-cli/claude-opus-5']
    paths = RuntimePaths.from_environment({}, default_repo_root=tmp_path)
    loop = ControllerLoopConfig(maximum_iterations=100, poll_interval_seconds=0.01, state_probe_cache_seconds=0.0)
    controller.main(argv, runtime_paths=paths, loop_config=loop)
    from trex.execution.tranches import TrancheLedger
    state = TrancheLedger(root).summary()
    assert state['batches'][generation.candidate_id]['pool_evaluation_complete']
    assert len(started) == 2
    from trex.schemas import LaunchDecision
    completed = Archive(root)
    fixed = next((row for row in completed.iter_records(LaunchDecision) if row.candidate_id == generation.candidate_id))
    assert fixed.mode is None and 'resource_class_concrete' not in to_jsonable(fixed)
    stored = next((row for row in completed.iter_records(ActionCandidate) if row.candidate_id == generation.candidate_id))
    lease = generation.config_delta['resource_lease']
    assert stored.config_delta['resource_lease'] == lease
    batch = TrancheLedger(root).read()['batches'][generation.candidate_id]
    assert batch['cap_gpu_h'] == lease['max_worker_gpu_h']
    assert batch['lease_expires_at'] == lease['lease_expires_at'] + batch['lease_queue_shift_s']
    raw_launches = (root / 'launch_decisions.jsonl').read_bytes()
    spent = state['spent_gpu_h']
    controller.main(argv, runtime_paths=paths, loop_config=loop)
    assert len(started) == 2
    assert (root / 'launch_decisions.jsonl').read_bytes() == raw_launches
    assert TrancheLedger(root).summary()['spent_gpu_h'] == spent
