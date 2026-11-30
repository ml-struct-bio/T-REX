"""Fixtures and helpers that ``test_near_miss_yield_and_structural_progress.py`` shares with other test modules."""
from __future__ import annotations

from trex.schemas import ResultRecord


def _rec(rid, fam, metrics, bins=None, parent_ids=None):
    return ResultRecord(result_id=rid, parent_ids=list(parent_ids or []), target_id='t1', method_family=fam,  metrics=metrics,   gpu_h=0.5, exit_status='ok', bins=bins or {})
