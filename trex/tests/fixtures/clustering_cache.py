"""Fixtures and helpers that ``test_clustering_cache.py`` shares with other test modules."""
from __future__ import annotations

from pathlib import Path
from trex.schemas import ResultRecord
from trex.success_criteria import STRICT_SUCCESS


_PASS_METRICS = {
    "pLDDT": STRICT_SUCCESS["pLDDT"][0] + 2.0,
    "iPAE": STRICT_SUCCESS["iPAE"][0] - 0.05,
    "binder_scRMSD": STRICT_SUCCESS["binder_scRMSD"][0] - 0.3,
}


def _pdb(path: Path, x: float = 0.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"ATOM      1  CA  GLY B   1       {x:6.3f}   0.000   0.000"
        "  1.00  0.00           C\nEND\n"
    )


def _result(rid: str, pdb_path: Path, *, seq: str = "GS") -> ResultRecord:
    return ResultRecord(
        result_id=rid,
        parent_ids=[],
        target_id="t1",
        method_family="complexa_beam",
        
        metrics=dict(_PASS_METRICS),
        
        
        gpu_h=0.1,
        exit_status="ok",
        bins={"binder_sequence": seq},
        artifacts={"pdb_path": str(pdb_path)},
    )
