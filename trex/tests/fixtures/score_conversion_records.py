"""Candidate and result record builders for score-conversion tests."""
from __future__ import annotations

from pathlib import Path

from trex.schemas import ActionCandidate, ResultRecord


def _source_candidate(method_family: str = 'proteinmpnn_redesign', *,
                      downstream_method_families: list[str] | None = None) -> ActionCandidate:
    return ActionCandidate(candidate_id='source-candidate', parent_result_id='source-parent', method_family=method_family,
                           config_delta={}, hypothesis_refs=[])


def _result(result_id: str, structure_path: Path, *, method_family: str = 'proteinmpnn_redesign',
            metrics: dict[str, float] | None = None, bins: dict[str, str] | None = None) -> ResultRecord:
    return ResultRecord(result_id=result_id, parent_ids=['source-candidate'], target_id='target-1',
                        method_family=method_family, metrics=metrics or {}, gpu_h=0.1, exit_status='ok',
                        bins=bins or {}, artifacts={'pdb_path': str(structure_path)})
