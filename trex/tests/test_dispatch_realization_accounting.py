"""Regression tests for selection-to-dispatch accounting."""
from __future__ import annotations
from dataclasses import replace
from trex.schemas import LaunchDecision
from trex.schemas import ActionCandidate
from trex.archive import Archive
from trex.live_tick import _execution_realization_summary
from trex.controller import _dispatch_record_metadata, _should_pause_initial_no_evidence_prefetch
from trex.schemas import ActionCandidate, CandidateDecision, DispatchRecord, EvidenceSummary, LaunchDecision,  SupervisorDecision
from trex.tests.fixtures.fake_generator_plugin import fake_generator  # noqa: F401

def _launch(cid: str, mode: str, launch_id: str | None=None, *, planned_completed_children: int=0, planned_state_label: str='low_evidence') -> LaunchDecision:
    return LaunchDecision(launch_id=launch_id or f'L_{cid}', tick_id='tick001', candidate_id=cid, status='selected', mode=mode, system_reason='test')

def _dispatch(cid: str, status: str, launch_id: str | None=None, why: str='') -> DispatchRecord:
    return DispatchRecord(dispatch_id=f'D_{cid}_{status}', tick_id='tick002', candidate_id=cid, status=status, launch_id=launch_id or f'L_{cid}', system_reason=why)


def _cand(cid: str, family: str) -> ActionCandidate:
    return ActionCandidate(candidate_id=cid, parent_result_id=None, method_family=family, config_delta={}, hypothesis_refs=[])

def _decision(cid: str, rank: int) -> CandidateDecision:
    return CandidateDecision(candidate_id=cid, mode='explore', global_rank=rank, evidence_refs=['ev'], reasoning_trace='test')

def test_unselected_proposals_are_not_reported_as_under_started() -> None:
    actions = [_cand(f'bc_{i}', 'complexa_beam') for i in range(6)]
    supervisors = [SupervisorDecision(tick_id='tick001', mode_mixture={'exploit': 0.0, 'rescue': 0.0, 'explore': 1.0}, candidate_decisions=[_decision(c.candidate_id, i) for (i, c) in enumerate(actions, 1)], clamps_applied=[], fallback_used=False, rationale='test')]
    launches = [_launch(actions[0].candidate_id, 'explore')]
    dispatches = [_dispatch(actions[0].candidate_id, 'started')]
    summary = _execution_realization_summary(actions, launches, dispatches, supervisors)
    row = summary['by_family']['complexa_beam']
    assert row['proposal_to_start_gap'] == 5
    assert row['selection_to_start_gap'] == 0
    assert summary['under_started_families'] == []

def test_automatic_af2_start_does_not_satisfy_supervisor_proposal() -> None:
    automatic = _cand('task_eval_src_native_0', 'structure_refilter')
    proposed = _cand('manual_refilter', 'structure_refilter')
    supervisor = SupervisorDecision(tick_id='tick001', mode_mixture={'exploit': 0.0, 'rescue': 0.0, 'explore': 1.0}, candidate_decisions=[_decision(proposed.candidate_id, 1)], clamps_applied=[], fallback_used=False, rationale='test')
    launches = [_launch(automatic.candidate_id, 'chain_refilter'), _launch(proposed.candidate_id, 'explore')]
    dispatches = [_dispatch(automatic.candidate_id, 'started')]
    row = _execution_realization_summary([automatic, proposed], launches, dispatches, [supervisor])['by_family']['structure_refilter']
    assert row['selected'] == 2 and row['started'] == 1
    assert row['automatic_selected'] == row['automatic_started'] == 1
    assert row['proposal_to_start_gap'] == 1
    assert row['selection_to_start_gap'] == 1
    assert row['started_fraction_of_proposals'] == 0.0

def test_dispatch_realization_uses_dispatch_metadata_when_action_missing():
    launch = _launch('cand_missing_action', 'explore')
    dispatch = DispatchRecord(dispatch_id='d_started', tick_id='tick002', candidate_id='cand_missing_action', status='started', launch_id=launch.launch_id, method_family='complexa_beam', system_reason=None)
    realization = _execution_realization_summary([], [launch], [dispatch], [], recent_started_window_k=10)
    summary = realization["mode_summary"]
    assert summary['started_by_family'] == {'complexa_beam': 1}
    assert [row['method_family'] for row in realization['recent_started']['items']] == ['complexa_beam']
    exec_summary = _execution_realization_summary([], [launch], [dispatch], [])
    assert exec_summary['by_family']['complexa_beam']['started'] == 1




def test_dispatch_metadata_keeps_method_without_repeated_scoring_labels(fake_generator):
    canonical = _cand('chain_1', 'structure_refilter')
    canonical = replace(canonical, refilter_role='canonical_score_conversion')
    meta = _dispatch_record_metadata(cand=canonical)
    assert meta['method_family'] == 'structure_refilter'
    assert 'operator_id' not in meta
    assert 'supervisor_mode' not in meta
    assert 'refilter_role' not in meta
    assert canonical.refilter_role == 'canonical_score_conversion'
    assert 'score_credit_basis' not in meta
    direct = _cand('cx_1', 'complexa_beam')
    meta = _dispatch_record_metadata(cand=direct)
    assert meta['method_family'] == 'complexa_beam'
    assert 'score_credit_basis' not in meta
    diagnostic = _cand('bc_1', 'fake_generator')
    meta = _dispatch_record_metadata(cand=diagnostic)
    assert meta['method_family'] == 'fake_generator'
    assert 'score_credit_basis' not in meta


def _evidence() -> EvidenceSummary:
    return EvidenceSummary(tick_id='tick010', target_id='t', target_class='c', elapsed_wall_h=1.0, remaining_wall_h=1.0, completed_children=10, pending_children=0, recorded_gpu_h_total=10.0, recent_allocated_worker_gpu_h=3.0, strict_count=8,  run_su_count=2, run_su_count_delta=0, su_per_gpu_h_recent=0.0, duplicate_fraction=0.9, top_bin_share=None, axis_stats={}, joint_patterns=[], near_miss_count=0,      state_label='productive_duplicate', design_examples=[])

def _decision(cid: str, rank: int) -> CandidateDecision:
    return CandidateDecision(candidate_id=cid, mode='exploit', evidence_refs=['ev'], reasoning_trace='test')

def test_dispatch_realization_summary_separates_selected_started_and_stale() -> None:
    actions = [_cand('beam', 'complexa_beam'), _cand('mcts', 'complexa_mcts')]
    launches = [_launch('beam', 'exploit'), _launch('mcts', 'explore')]
    dispatches = [_dispatch('beam', 'started'), _dispatch('mcts', 'dispatch_failed', why='stale scientific prefetch')]
    realization = _execution_realization_summary(actions, launches, dispatches, [], recent_started_window_k=10)
    summary = realization["mode_summary"]
    assert summary['selected_by_mode'] == {'exploit': 1, 'explore': 1, 'rescue': 0}
    assert summary['started_by_mode'] == {'exploit': 1, 'explore': 0, 'rescue': 0}
    assert summary['stale_dropped_by_mode'] == {'exploit': 0, 'explore': 1, 'rescue': 0}
    assert summary['selected_not_started_by_mode'] == {'exploit': 0, 'explore': 1, 'rescue': 0}
    assert summary['started_by_family'] == {'complexa_beam': 1}
    assert summary['stale_dropped_by_family'] == {'complexa_mcts': 1}
    assert summary['selected_not_started_by_family'] == {'complexa_mcts': 1}
    assert realization['recent_started']['window_k'] == 10
    assert 'window_k' not in summary

def test_dispatch_realization_summary_counts_high_cost_defer() -> None:
    actions = [_cand('bc', 'complexa_beam')]
    launches = [_launch('bc', 'explore')]
    dispatches = [_dispatch('bc', 'dispatch_deferred', why='high_cost_inflight_cap:complexa_beam:active=1 cap=1 state=stalled')]
    realization = _execution_realization_summary(actions, launches, dispatches, [], recent_started_window_k=10)
    summary = realization["mode_summary"]
    assert summary['dispatch_deferred_by_mode'] == {'exploit': 0, 'explore': 1, 'rescue': 0}
    assert summary['dispatch_deferred_by_family'] == {'complexa_beam': 1}
    assert summary['selected_not_started_by_family'] == {'complexa_beam': 1}
    assert summary['dispatch_defer_reason_counts'] == {'high_cost_inflight_cap': 1}

def test_initial_no_evidence_prefetch_pause_helper() -> None:
    assert _should_pause_initial_no_evidence_prefetch(completed_children=0, busy_count=3, pool_size=3)
    assert not _should_pause_initial_no_evidence_prefetch(completed_children=1, busy_count=3, pool_size=3)
    assert not _should_pause_initial_no_evidence_prefetch(completed_children=0, busy_count=2, pool_size=3)


def test_unified_scopes_share_one_exact_join_and_preserve_automatic_and_fixed_starts(monkeypatch):
    from trex import live_tick
    actions = [_cand("ordinary", "complexa_beam"), _cand("fixed", "complexa_beam"),
               _cand("task_eval_src_native", "structure_refilter")]
    launches = [_launch("ordinary", "explore"), _launch("fixed", None),
                _launch("task_eval_src_native", "chain_refilter")]
    dispatches = [_dispatch(c.candidate_id, "started") for c in actions]
    original_index = live_tick._unambiguous_launch_index
    original_resolve = live_tick._resolve_dispatch_launch
    indexed, joined = [], []
    def index(rows):
        indexed.append(len(rows))
        return original_index(rows)
    def resolve(row, lookup):
        joined.append(row.dispatch_id)
        return original_resolve(row, lookup)
    monkeypatch.setattr(live_tick, "_unambiguous_launch_index", index)
    monkeypatch.setattr(live_tick, "_resolve_dispatch_launch", resolve)
    summary = live_tick._execution_realization_summary(
        actions, launches, dispatches, [], recent_started_window_k=2)
    assert indexed == [3] and joined == [d.dispatch_id for d in dispatches]
    assert summary["by_family"]["complexa_beam"]["started"] == 2
    assert summary["by_family"]["structure_refilter"]["automatic_started"] == 1
    assert summary["mode_summary"]["started_by_family"] == {"complexa_beam": 1}
    assert summary["mode_summary"]["started_by_mode"] == {"exploit": 0, "explore": 1, "rescue": 0}
    assert summary["recent_started"] == {"window_k": 2, "items": [{
        "dispatch_id": dispatches[0].dispatch_id, "candidate_id": "ordinary",
        "launch_id": launches[0].launch_id, "method_family": "complexa_beam", "mode": "explore"}]}
