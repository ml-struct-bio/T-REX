"""Fixtures and helpers that ``test_selector.py`` shares with other test modules."""
from __future__ import annotations

from trex.schemas import CandidateDecision


def _sup_decision(cid: str, mode: str, rank: int, rc: str='standard', *, global_rank: int | None=None) -> CandidateDecision:
    return CandidateDecision(candidate_id=cid, mode=mode, evidence_refs=['e1'], global_rank=global_rank, reasoning_trace='...')


def _evidence(state: str='productive'):
    """Minimal evidence stub with attributes the selector reads."""
    from trex.schemas import EvidenceSummary
    return EvidenceSummary(tick_id='t1', target_id='t', target_class='c', elapsed_wall_h=1, remaining_wall_h=10, completed_children=0, pending_children=0, recorded_gpu_h_total=1, recent_allocated_worker_gpu_h=1, strict_count=0,  run_su_count=0, run_su_count_delta=0, su_per_gpu_h_recent=None, duplicate_fraction=None, top_bin_share=None, axis_stats={}, joint_patterns=[], near_miss_count=0,      state_label=state, design_examples=[])
