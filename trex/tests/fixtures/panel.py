"""Fixtures and helpers that ``test_panel.py`` shares with other test modules."""
from __future__ import annotations

from trex.schemas import ResultRecord


def _strict_candidate(
    rid: str, pdb: str, *, fs: str, seq: str, p: float = 92.0, canonical: str | None = None
) -> ResultRecord:
    """``canonical``: an observation profile; the candidate is then that profile's complete, primary
    canonical L row (structure_refilter), the campaign's strict evidence."""
    canonical_bins = {} if canonical is None else {
        "observation_profile": canonical, "evaluation_status": "complete", "canonical_primary": "true",
        "canonical_evaluation_class": "strict", "refilter_role": "canonical_score_conversion"}
    return ResultRecord(
        result_id=rid,
        parent_ids=[],
        target_id="t",
        method_family="complexa_beam" if canonical is None else "structure_refilter",
        
        metrics={"pLDDT": p, "iPAE": 0.18, "binder_scRMSD": 1.1},
        
        
        gpu_h=0.2,
        exit_status="ok",
        bins={"foldseek_su": fs, "strict_sequence_cluster_id": seq, **canonical_bins},
        artifacts={"pdb_path": pdb},
    )
