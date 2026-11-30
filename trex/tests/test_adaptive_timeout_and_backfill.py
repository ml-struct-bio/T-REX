"""Regression tests for worker timeouts, incremental output recovery, and evaluation
backfill.
"""
from __future__ import annotations
import json
from trex.schemas import DispatchRecord
from trex.worker_process import view as worker_process_view
from trex.schemas import LaunchDecision
from trex.schemas import ActionCandidate
from trex.schemas import ActionCandidate
import os
import socket
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import pytest
from trex.archive import Archive
from trex.controller import HARD_CEILING_S, _WorkerSlot, _parse_and_archive_slot, _acquire_controller_lock, _archive_resume_state, _cheap_checkpoint_evidence, _checkpoint_charged_gpu_count, _read_controller_checkpoint, _write_controller_checkpoint, _dispatch_pending_to_free_slots, _fence_started_dispatch_for_recovery, _high_value_score_conversion_pending, _score_conversion_feedback_inflight, _pid_start_ticks, _recover_undispatched_launch_ids, PermanentDispatchSkip
from trex.schemas import ActionCandidate, DispatchRecord, EvidenceSummary, LaunchDecision,  ResultRecord, RouteValueSummary, TargetConstraint
from trex.campaign.runtime import worker_timeout_reason as _worker_timeout_reason
from trex.tests.fixtures.fake_generator_plugin import fake_generator  # noqa: F401

def _started(cid: str, i: int=0) -> DispatchRecord:
    return DispatchRecord(dispatch_id=f'd_{cid}_{i}', tick_id='t', candidate_id=cid, status='started', worker_slot='0', gpu_id='0', system_reason='history')

def _would_kill(elapsed, ceiling, *, fam, now, last_yield_at, primed, progress_count=None, prev_yield_n=0):
    """Use the controller's timeout decision helper.
    `primed` mirrors the loop's first post-floor probe."""
    (reason, _, _) = _worker_timeout_reason(fam, elapsed_slot_s=elapsed, ceiling_s=ceiling, now_t=now, progress_count=progress_count, prev_yield_n=prev_yield_n if primed else -1, last_yield_at=last_yield_at)
    return reason is not None

def test_adaptive_kill_decision():
    now = time.time()
    mcts_ceiling = HARD_CEILING_S['complexa_mcts']
    assert not _would_kill(mcts_ceiling - 1, mcts_ceiling, fam='complexa_mcts', now=now, last_yield_at=0.0, primed=False)
    assert _would_kill(mcts_ceiling + 1, mcts_ceiling, fam='complexa_mcts', now=now, last_yield_at=0.0, primed=False)

def test_timeout_dicts_cover_enabled_families():
    enabled = {'complexa_beam', 'complexa_fk_steering', 'complexa_mcts', 'proteinmpnn_redesign', 'structure_refilter'}
    assert enabled <= set(HARD_CEILING_S), f'missing: {enabled - set(HARD_CEILING_S)}'
    for f in enabled:
        assert HARD_CEILING_S[f] > 0, f

def test_plugin_incremental_parse_dedupes_and_delta_charges(tmp_path: Path, monkeypatch, fake_generator):
    arc = Archive(tmp_path / 'inc')
    cand = ActionCandidate(candidate_id='cand_bc', hypothesis_refs=[], parent_result_id=None, method_family='fake_generator', config_delta={})
    slot = _WorkerSlot(slot_id=0, gpu_id='1')
    slot.cand = cand
    slot.out_dir = tmp_path
    slot.tick_id = 'tick000'
    (tmp_path / 'launch.json').write_text(json.dumps({'candidate_id': cand.candidate_id, 'family': cand.method_family, 'method_definition': {'family': cand.method_family, 'runtime_bucket_id': 'rb'}}))
    target = TargetConstraint(target_id='smoke', target_class='test')

    def rec(rid: str) -> ResultRecord:
        return ResultRecord(result_id=rid, parent_ids=[cand.candidate_id], target_id='smoke', method_family='fake_generator',  metrics={},   gpu_h=999.0, exit_status='ok', bins={}, artifacts={})
    seq = [[rec('bc_A')], [rec('bc_A')], [rec('bc_A'), rec('bc_B')], [rec('bc_A'), rec('bc_B')]]
    monkeypatch.setattr(fake_generator, 'parse_records', lambda out_dir, ctx: seq.pop(0))
    assert _parse_and_archive_slot(slot, rc=0, archive=arc, target=target, chain_seq_ref=[0], elapsed_gpu_h=1.0, incremental=True) == 1
    assert _parse_and_archive_slot(slot, rc=0, archive=arc, target=target, chain_seq_ref=[0], elapsed_gpu_h=2.0, incremental=True) == 0
    assert _parse_and_archive_slot(slot, rc=0, archive=arc, target=target, chain_seq_ref=[0], elapsed_gpu_h=3.0, incremental=True) == 1
    assert _parse_and_archive_slot(slot, rc=0, archive=arc, target=target, chain_seq_ref=[0], elapsed_gpu_h=3.5, incremental=False) == 0
    records = list(arc.iter_records(ResultRecord))
    ids = [r.result_id for r in records]
    assert ids.count('bc_A') == 1
    assert ids.count('bc_B') == 1
    assert abs(sum((float(r.gpu_h) for r in records)) - 3.5) < 1e-09

from trex.tests.fixtures.adaptive_timeout_and_backfill import (  # noqa: F401
    _chain,
    _generator_candidate,
    _diagnostic_result,
    _chain_for_parent,
    _route_value_evidence,
)


def test_startup_recovers_selected_but_not_dispatched_candidate(tmp_path: Path):
    arc = Archive(tmp_path / 'b3')
    cand = _chain('chain_a')
    arc.append(cand)
    arc.append(LaunchDecision(launch_id='l0', tick_id='tick001', candidate_id='chain_a', status='selected', mode=None, system_reason='selected-before-crash'))
    seen: set[str] = set()
    ids = _recover_undispatched_launch_ids(arc, chain_backfill_seen=seen)
    assert ids == ['chain_a']
    assert seen == {'chain_a'}

def test_startup_recovers_legacy_started_candidate_only_with_explicit_opt_in(tmp_path: Path, monkeypatch):
    arc = Archive(tmp_path / 'b3_started')
    cand = _chain('chain_a')
    arc.append(cand)
    arc.append(LaunchDecision(launch_id='l0', tick_id='tick001', candidate_id='chain_a', status='selected', mode=None, system_reason='selected-before-crash'))
    monkeypatch.setenv('TREX_RECOVER_LEGACY_STARTED', '1')
    arc.append(DispatchRecord(dispatch_id='d0', launch_id='l0', tick_id='tick001', candidate_id='chain_a', status='started'))
    seen: set[str] = set()
    ids = _recover_undispatched_launch_ids(arc, chain_backfill_seen=seen)
    assert ids == ['chain_a']
    assert seen == {'chain_a'}

def test_startup_does_not_duplicate_legacy_started_candidate_by_default(tmp_path: Path, monkeypatch):
    monkeypatch.delenv('TREX_RECOVER_LEGACY_STARTED', raising=False)
    arc = Archive(tmp_path / 'legacy_started_default')
    arc.append(_chain('chain_a'))
    arc.append(LaunchDecision(launch_id='l0', tick_id='tick001', candidate_id='chain_a', status='selected', mode=None, system_reason='selected-before-crash'))
    arc.append(DispatchRecord(dispatch_id='d0', launch_id='l0', tick_id='tick001', candidate_id='chain_a', status='started'))
    assert _recover_undispatched_launch_ids(arc) == []

def test_startup_recovers_identity_tracked_dead_worker(tmp_path: Path):
    arc = Archive(tmp_path / 'dead_started')
    arc.append(_chain('chain_a'))
    arc.append(LaunchDecision(launch_id='l0', tick_id='tick001', candidate_id='chain_a', status='selected', mode=None, system_reason='selected-before-crash'))
    arc.append(DispatchRecord(dispatch_id='d0', launch_id='l0', tick_id='tick001', candidate_id='chain_a', status='started', system_reason=None, worker_process={'pid': 999999999, 'host': socket.gethostname(), 'slurm_job_id': os.environ.get('SLURM_JOB_ID')}))
    assert _recover_undispatched_launch_ids(arc) == ['chain_a']

def test_restart_fencing_detects_pid_reuse_without_signalling_current_process():
    current_start = _pid_start_ticks(os.getpid())
    assert current_start is not None
    dispatch = DispatchRecord(dispatch_id='d_reused', tick_id='tick001', candidate_id='chain_a', status='started', system_reason=None, worker_process={'pid': os.getpid(), 'start_ticks': current_start + 1, 'host': socket.gethostname(), 'slurm_job_id': os.environ.get('SLURM_JOB_ID')})
    assert _fence_started_dispatch_for_recovery(dispatch)

def test_startup_recovery_excludes_dispatch_terminal_status(tmp_path: Path):
    arc = Archive(tmp_path / 'b4')
    cand = _chain('chain_a')
    arc.append(cand)
    arc.append(LaunchDecision(launch_id='l0', tick_id='tick001', candidate_id='chain_a', status='selected', mode=None, system_reason='selected'))
    arc.append(DispatchRecord(dispatch_id='d0', launch_id='l0', tick_id='tick001', candidate_id='chain_a', status='dispatch_failed'))
    assert _recover_undispatched_launch_ids(arc) == []

def test_startup_recovery_keeps_high_cost_defer_recoverable(tmp_path: Path):
    arc = Archive(tmp_path / 'b4_high_cost')
    cand = _chain('chain_a')
    arc.append(cand)
    arc.append(LaunchDecision(launch_id='l0', tick_id='tick001', candidate_id='chain_a', status='selected', mode=None, system_reason='selected'))
    arc.append(DispatchRecord(dispatch_id='d0', launch_id='l0', tick_id='tick001', candidate_id='chain_a', status='dispatch_deferred', system_reason='high_cost_inflight_cap:complexa_beam:active=1 cap=1 state=stalled'))
    assert _recover_undispatched_launch_ids(arc) == ['chain_a']

def test_archive_resume_state_preserves_round_identity_and_elapsed_wall(tmp_path: Path):
    arc = Archive(tmp_path / 'resume_state')
    row = RouteValueSummary(strategy_key='family::complexa_beam', scope='family', family='complexa_beam', root_family='complexa', action_family='complexa_beam', scoring_family=None, operator_id=None, config_signature='')
    evidence = replace(_route_value_evidence(row), tick_id='tick009', elapsed_wall_h=7.5)
    arc.append(evidence)
    arc.append(LaunchDecision(launch_id='l12', tick_id='tick012', candidate_id='candidate_12', status='selected', mode=None, system_reason='selected'))
    (round_base, elapsed_offset_h) = _archive_resume_state(arc)
    assert round_base == 12
    assert elapsed_offset_h == pytest.approx(7.5)

def test_archive_resume_state_uses_newer_barrier_checkpoint(tmp_path: Path):
    arc = Archive(tmp_path / 'resume_checkpoint')
    row = RouteValueSummary(strategy_key='family::complexa_beam', scope='family', family='complexa_beam', root_family='complexa', action_family='complexa_beam', scoring_family=None, operator_id=None, config_signature='')
    arc.append(replace(_route_value_evidence(row), target_id='t', tick_id='tick001', elapsed_wall_h=0.1))
    checkpoint_path = _write_controller_checkpoint(arc, target_id='t', round_id=1, elapsed_wall_h=0.75, remaining_wall_h=46.25, evidence={'state_label': 'productive', 'run_su_count': 2})
    assert checkpoint_path.name == 'controller_checkpoint.json'
    assert _read_controller_checkpoint(arc)['evidence']['run_su_count'] == 2
    (round_base, elapsed_offset_h) = _archive_resume_state(arc, target_id='t')
    assert round_base == 1
    assert elapsed_offset_h == pytest.approx(0.75)

def test_archive_resume_state_ignores_foreign_or_malformed_checkpoint(tmp_path: Path):
    arc = Archive(tmp_path / 'resume_bad_checkpoint')
    (arc.root / 'controller_checkpoint.json').write_text('not-json')
    assert _read_controller_checkpoint(arc) is None
    assert _archive_resume_state(arc, target_id='t') == (0, 0.0)
    _write_controller_checkpoint(arc, target_id='other', round_id=9, elapsed_wall_h=9.0, remaining_wall_h=38.0, evidence={})
    assert _archive_resume_state(arc, target_id='t') == (0, 0.0)

def test_cheap_checkpoint_evidence_refreshes_wall_accounting(monkeypatch):
    latest = SimpleNamespace(state_label='productive_duplicate', run_su_count=3)
    payload = _cheap_checkpoint_evidence(latest, latest_state='low_evidence', elapsed_wall_h=2.5, remaining_wall_h=44.5, charged_gpu_count=4, worker_wall_gpu_count=3)
    assert payload['state_label'] == 'productive_duplicate'
    assert payload['run_su_count'] == 3
    assert payload['elapsed_wall_h'] == 2.5
    assert payload['charged_gpu_h_total'] == 10.0
    assert payload['allocated_worker_gpu_h_total'] == 7.5
    assert payload['run_su_per_charged_gpu_h_total'] == 0.3
    assert payload['run_su_per_allocated_worker_gpu_h_total'] == 0.4
    monkeypatch.setenv('TREX_CHARGED_GPUS', 'bad')
    assert _checkpoint_charged_gpu_count(default=4) == 4

def test_controller_archive_lock_is_exclusive(tmp_path: Path):
    arc = Archive(tmp_path / 'locked_archive')
    first_fd = _acquire_controller_lock(arc.root)
    try:
        with pytest.raises(SystemExit, match='active controller'):
            _acquire_controller_lock(arc.root)
    finally:
        os.close(first_fd)
    second_fd = _acquire_controller_lock(arc.root)
    os.close(second_fd)

def test_route_evidence_snapshots_canonical_conversion_count():
    from trex.evidence_reducer import build_route_values
    generator = _generator_candidate('gen_cx', 'complexa_beam', {'beam_width': 4})
    parent = _diagnostic_result('cx_parent', 'complexa_beam', generator.candidate_id)
    chain = _chain_for_parent('chain_cx_001', parent.result_id)
    converted = ResultRecord(result_id='af2_cx_001', parent_ids=[chain.candidate_id, parent.result_id], target_id='t', method_family='structure_refilter',  metrics={'pLDDT': 84.0, 'iPAE': 0.2, 'binder_scRMSD': 1.0},   gpu_h=0.01, exit_status='ok', artifacts={}, bins={'refilter_role': 'canonical_score_conversion', 'refilter_source': parent.result_id, 'refilter_source_family': 'complexa_beam'})
    rows = build_route_values([parent, converted], [parent, converted], {parent.result_id: generator, converted.result_id: chain})
    route = next((r for r in rows if r.scope == 'route' and r.action_family == 'complexa_beam'))
    family = next((r for r in rows if r.scope == 'family' and r.action_family == 'complexa_beam'))
    assert route.canonical_score_conversion_count == 1
    assert family.canonical_score_conversion_count == 1

class _FakeProc:

    def poll(self):
        return None

def test_score_conversion_feedback_refresh_detects_high_value_scoring(tmp_path: Path):
    arc = Archive(tmp_path / 'score_before_plan')
    pdb = tmp_path / 'bc_parent.pdb'
    pdb.write_text('ATOM      1  CA  ALA A   1       0.0   0.0   0.0  1.00 90.00           C\nEND\n')
    parent = ResultRecord(result_id='bc_parent', parent_ids=['bc_cand'], target_id='t', method_family='complexa_beam',  metrics={'complexa_native_pLDDT': 93.0, 'complexa_native_iPAE': 0.22, 'complexa_native_binder_scRMSD': 1.12},   gpu_h=0.4, exit_status='ok', artifacts={'pdb_path': str(pdb)}, bins={})
    chain = _chain('chain_t0_complexa_beam_to_structure_refilter_001')
    arc.append(parent)
    arc.append(chain)
    pool = [_WorkerSlot(slot_id=0, gpu_id='0', proc=_FakeProc(), cand=chain)]
    assert _high_value_score_conversion_pending(arc)
    assert _score_conversion_feedback_inflight(arc, pool)

def test_running_score_conversion_does_not_hold_generator_dispatch(tmp_path: Path):
    arc = Archive(tmp_path / 'score_before_plan_dispatch')
    chain = _chain('chain_t0_complexa_beam_to_structure_refilter_001')
    gen = ActionCandidate(candidate_id='cand_new_complexa_beam', parent_result_id=None, method_family='complexa_beam', config_delta={}, hypothesis_refs=[])
    arc.append(chain)
    arc.append(gen)
    pending = [gen.candidate_id, chain.candidate_id]
    cand_by_id = {gen.candidate_id: gen, chain.candidate_id: chain}
    pool = [_WorkerSlot(slot_id=0, gpu_id='0'), _WorkerSlot(slot_id=1, gpu_id='1')]

    def fake_dispatch(cand, *, gpu_id, archive, target, target_pdb, round_id, archive_root):
        out_dir = tmp_path / f'out_{cand.candidate_id}'
        out_dir.mkdir(exist_ok=True)
        return (_FakeProc(), out_dir, '', '')
    n = _dispatch_pending_to_free_slots(pool, pending, cand_by_id, archive=arc, target=None, target_pdb=str(tmp_path / 'target.pdb'), archive_root=tmp_path, round_id=7, dispatch_fn=fake_dispatch, dispatch_retries={}, dispatch_defer_seen=set())
    assert n == 2
    assert {slot.cand.candidate_id for slot in pool} == {gen.candidate_id, chain.candidate_id}
    assert pending == []

def test_dispatch_records_worker_start_for_queued_candidate(tmp_path: Path):
    arc = Archive(tmp_path / 'f')
    cand = _chain('chain_dispatch_me')
    arc.append(cand)
    arc.append(LaunchDecision(launch_id='l0', tick_id='tick001', candidate_id=cand.candidate_id, status='selected', mode=None, system_reason='selected'))
    pool = [_WorkerSlot(slot_id=0, gpu_id='1')]
    pending = [cand.candidate_id]

    class _FakeProc:
        pid = 424242

    def _fake_dispatch(candidate, **kwargs):
        assert candidate.candidate_id == cand.candidate_id
        return (_FakeProc(), tmp_path / 'out', str(tmp_path / 'parent.pdb'), 'parent_r0')
    n = _dispatch_pending_to_free_slots(pool, pending, {cand.candidate_id: cand}, archive=arc, target=None, target_pdb=None, archive_root=tmp_path, round_id=1, dispatch_fn=_fake_dispatch, dispatch_retries={})
    assert n == 1
    assert pending == []
    dispatches = list(arc.iter_records(DispatchRecord))
    assert len(dispatches) == 1
    assert dispatches[0].status == 'started'
    assert dispatches[0].launch_id == 'l0'
    assert dispatches[0].candidate_id == cand.candidate_id
    assert dispatches[0].worker_process.pid == 424242
    assert worker_process_view(dispatches[0])['pgid'] == 424242
    assert dispatches[0].worker_process.host == socket.gethostname()

def test_dispatch_skips_duplicate_pending_candidate_in_same_controller(tmp_path: Path):
    """A chain selected by the selector and re-added by backfill must not launch
    twice before the first worker finishes."""
    arc = Archive(tmp_path / 'g')
    cand = _chain('chain_duplicate')
    arc.append(cand)
    arc.append(LaunchDecision(launch_id='l0', tick_id='tick001', candidate_id=cand.candidate_id, status='selected', mode=None, system_reason='selected'))
    pool = [_WorkerSlot(slot_id=0, gpu_id='1'), _WorkerSlot(slot_id=1, gpu_id='2')]
    pending = [cand.candidate_id, cand.candidate_id]
    calls = []

    def _fake_dispatch(candidate, **kwargs):
        calls.append(candidate.candidate_id)
        return (object(), tmp_path / f'out_{len(calls)}', str(tmp_path / 'parent.pdb'), 'parent_r0')
    n = _dispatch_pending_to_free_slots(pool, pending, {cand.candidate_id: cand}, archive=arc, target=None, target_pdb=None, archive_root=tmp_path, round_id=1, dispatch_fn=_fake_dispatch, dispatch_retries={})
    assert n == 1
    assert calls == [cand.candidate_id]
    assert pending == []
    dispatches = list(arc.iter_records(DispatchRecord))
    assert len(dispatches) == 1

def test_permanent_dispatch_skip_is_not_retried(tmp_path: Path):
    """Deterministic invalid parents should leave the queue immediately.

    Noncanonical BoltzGen PDBs are a permanent precondition failure, not a
    transient parent-file race. Retrying them pollutes the score-conversion
    backlog and can repeatedly consume reserve attempts.
    """
    arc = Archive(tmp_path / 'permanent')
    cand = _chain('chain_bad_boltzgen_to_structure_refilter_001')
    arc.append(cand)
    arc.append(LaunchDecision(launch_id='l0', tick_id='tick001', candidate_id=cand.candidate_id, status='selected', mode=None, system_reason='selected'))
    pool = [_WorkerSlot(slot_id=0, gpu_id='1')]
    pending = [cand.candidate_id]
    retries = {}

    def _fake_dispatch(candidate, **kwargs):
        raise PermanentDispatchSkip("noncanonical binder residues ['UNK']")
    n = _dispatch_pending_to_free_slots(pool, pending, {cand.candidate_id: cand}, archive=arc, target=None, target_pdb=None, archive_root=tmp_path, round_id=1, dispatch_fn=_fake_dispatch, dispatch_retries=retries)
    assert n == 0
    assert pending == []
    assert retries == {}
    dispatches = list(arc.iter_records(DispatchRecord))
    assert len(dispatches) == 1
    assert dispatches[0].status == 'dispatch_failed'
    assert 'noncanonical binder residues' in dispatches[0].system_reason

def _bc_result(rid, *, exit_status):
    return ResultRecord(result_id=rid, parent_ids=[], target_id='t', method_family='complexa_beam',  metrics={},   gpu_h=2.5, exit_status=exit_status, bins={})

def _bc_chain_strict(rid):
    return ResultRecord(result_id=rid, parent_ids=[], target_id='t', method_family='structure_refilter',  metrics={'pLDDT': 95.0, 'iPAE': 0.1, 'binder_scRMSD': 1.0},   gpu_h=0.05, exit_status='ok', bins={'refilter_source_family': 'complexa_beam', 'foldseek_su': 'c1'})

def _bc_chain_near(rid):
    return ResultRecord(result_id=rid, parent_ids=[], target_id='t', method_family='structure_refilter',  metrics={'pLDDT': 95.0, 'iPAE': 0.25, 'binder_scRMSD': 1.0},   gpu_h=0.05, exit_status='ok', bins={'refilter_source_family': 'complexa_beam', 'foldseek_near_miss': 'n1'})
