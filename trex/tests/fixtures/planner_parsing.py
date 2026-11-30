"""Fixtures and helpers that ``test_planner_parsing.py`` shares with other test modules."""
from __future__ import annotations

from trex.schemas import EvidenceSummary


def _valid_card():
    return {'description': 'Evidence supports a testable sampling comparison; choose the next method using observed quality and cost.', 'intent': 'structural_improvement', 'evidence_refs': ['e1'], 'proposals': [{'method_family': 'complexa_beam', 'config_delta': {}}], 'comparison_refs': [], 'requested_observations': []}


def _empty_evidence() -> EvidenceSummary:
    return EvidenceSummary(tick_id='t1', target_id='t', target_class='c', elapsed_wall_h=0, remaining_wall_h=10, completed_children=0, pending_children=0, recorded_gpu_h_total=0, recent_allocated_worker_gpu_h=0, strict_count=0,  run_su_count=0, run_su_count_delta=0, su_per_gpu_h_recent=None, duplicate_fraction=None, top_bin_share=None, axis_stats={}, joint_patterns=[], near_miss_count=0,      state_label='low_evidence', design_examples=[])
