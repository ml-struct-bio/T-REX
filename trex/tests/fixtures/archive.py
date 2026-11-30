"""Fixtures and helpers that ``test_archive.py`` shares with other test modules."""
from __future__ import annotations

from trex.schemas import ResultRecord


def _result(rid: str, target: str='t') -> ResultRecord:
    return ResultRecord(result_id=rid, parent_ids=[], target_id=target, method_family='complexa_beam',  metrics={'pLDDT': 85.0, 'iPAE': 0.3},   gpu_h=1.0, exit_status='ok')
