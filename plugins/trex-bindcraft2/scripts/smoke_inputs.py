"""Upstream PD-L1 fixtures for software checks, never an efficacy panel."""
import json
from pathlib import Path


def paired_profile(repo: Path, target_id: str, path: Path) -> Path:
    profile = {"schema": "trex.bindcraft2.targets.v1", "primary": "human", "targets": [
        {"name": "human", "target_id": target_id,
         "pdb": str(repo / "settings/target/structures/hPDL1.pdb"), "chain": "A",
         "hotspots": ["A54", "A56", "A66", "A115"], "taxon_id": 9606, "weight": 1},
        {"name": "mouse", "target_id": "bc2_software_smoke_mPDL1",
         "pdb": str(repo / "settings/target/structures/mPDL1.pdb"), "chain": "A",
         "hotspots": ["A36", "A38", "A48", "A97"], "taxon_id": 10090, "weight": 1},
    ], "evaluation_conditions": []}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(profile, stream, indent=2)
    return path
