"""Fixtures and helpers that ``test_adaptive_timeout_and_backfill.py`` shares with other test modules."""
from __future__ import annotations

from trex.schemas import ActionCandidate
from trex.schemas import ActionCandidate
from trex.controller import _WorkerSlot
from trex.schemas import ActionCandidate, EvidenceSummary, ResultRecord, RouteValueSummary


def _chain(cid: str, ok: bool=True) -> ActionCandidate:
    feas = {'backend_healthy': ok, 'runtime_bucket_id': 'rb1', 'compiler_ok': True, 'verifier_ok': True, 'route_cap_ok': True, 'cost_ok': ok}
    return ActionCandidate(candidate_id=cid, parent_result_id='r0', method_family='structure_refilter', config_delta={}, hypothesis_refs=[])


def _generator_candidate(cid: str, family: str, cfg: dict | None=None) -> ActionCandidate:
    feas = {'backend_healthy': True, 'runtime_bucket_id': 'rb1', 'compiler_ok': True, 'verifier_ok': True, 'route_cap_ok': True, 'cost_ok': True}
    return ActionCandidate(candidate_id=cid, parent_result_id=None, method_family=family, config_delta=dict(cfg or {}), hypothesis_refs=[])


def _diagnostic_result(rid: str, family: str, action_id: str) -> ResultRecord:
    return ResultRecord(result_id=rid, parent_ids=[action_id], target_id='t', method_family=family,  metrics={},   gpu_h=0.1, exit_status='ok', artifacts={'pdb_path': f'/tmp/{rid}.pdb'}, bins={})


def _chain_for_parent(cid: str, parent_rid: str) -> ActionCandidate:
    feas = {'backend_healthy': True, 'runtime_bucket_id': 'rb1', 'compiler_ok': True, 'verifier_ok': True, 'route_cap_ok': True, 'cost_ok': True}
    return ActionCandidate(candidate_id=cid, parent_result_id=parent_rid, method_family='structure_refilter', config_delta={}, hypothesis_refs=[])


def _route_value_evidence(row: RouteValueSummary) -> EvidenceSummary:
    return EvidenceSummary(tick_id='ev', target_id='t', target_class='test', elapsed_wall_h=1.0, remaining_wall_h=1.0, completed_children=0, pending_children=0, recorded_gpu_h_total=1.0, recent_allocated_worker_gpu_h=1.0, strict_count=0,  run_su_count=0, run_su_count_delta=0, su_per_gpu_h_recent=None, duplicate_fraction=None, top_bin_share=None, axis_stats={}, joint_patterns=[], near_miss_count=0,      state_label='stalled', design_examples=[],  route_values=[row])
