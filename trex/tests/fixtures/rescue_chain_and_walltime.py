"""Fixtures and helpers that ``test_rescue_chain_and_walltime.py`` shares with other test modules."""
from __future__ import annotations

from trex.schemas import EvidenceSummary


def _evidence(remaining_wall_h: float=48.0) -> EvidenceSummary:
    return EvidenceSummary(tick_id='t1', target_id='t', target_class='c', elapsed_wall_h=0, remaining_wall_h=remaining_wall_h, completed_children=0, pending_children=0, recorded_gpu_h_total=0, recent_allocated_worker_gpu_h=0, strict_count=0,  run_su_count=0, run_su_count_delta=0, su_per_gpu_h_recent=None, duplicate_fraction=None, top_bin_share=None, axis_stats={}, joint_patterns=[], near_miss_count=0,      state_label='rescue_rich', design_examples=[])
