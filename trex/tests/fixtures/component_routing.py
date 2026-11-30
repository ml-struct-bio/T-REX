"""Fixtures and helpers that ``test_component_routing.py`` shares with other test modules."""
from __future__ import annotations

from trex.schemas import EvidenceSummary


def _evidence(*, design_examples=None, parent_artifact_result_ids=None, route_values=None) -> EvidenceSummary:
    return EvidenceSummary(tick_id='t1', target_id='t', target_class='c', elapsed_wall_h=1, remaining_wall_h=10, completed_children=0, pending_children=0, recorded_gpu_h_total=1, recent_allocated_worker_gpu_h=1, strict_count=0,  run_su_count=0, run_su_count_delta=0, su_per_gpu_h_recent=None, duplicate_fraction=None, top_bin_share=None, axis_stats={}, joint_patterns=[], near_miss_count=0,      state_label='productive', design_examples=design_examples or [],  parent_artifact_result_ids=parent_artifact_result_ids or [], route_values=route_values or [])
