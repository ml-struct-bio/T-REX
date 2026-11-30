"""Fixtures and helpers that ``test_public_cli.py`` shares with other test modules."""
from __future__ import annotations

import json
from pathlib import Path
import yaml


_ONE_RESIDUE_PDB = """\
ATOM      1  N   ALA A   1      11.104  13.207   9.121  1.00 20.00           N
ATOM      2  CA  ALA A   1      12.560  13.207   9.121  1.00 20.00           C
ATOM      3  C   ALA A   1      13.000  14.620   9.500  1.00 20.00           C
TER
END
"""


def _custom_campaign(tmp_path: Path) -> Path:
    constraint = tmp_path / "target.json"
    pdb = tmp_path / "target.pdb"
    constraint.write_text(
        json.dumps(
            {
                "target_id": "custom_001",
                "target_class": "protein",
                "chain_ids": ["A"],
                "hotspots": ["A1"],
                "panel_size_K": 8,
            }
        )
    )
    pdb.write_text(_ONE_RESIDUE_PDB)
    source = tmp_path / "campaign.yaml"
    source.write_text(
        yaml.safe_dump(
            {
                'schema': 'trex.campaign',
                "name": "public-interface-test",
                "target": {
                    "name": "custom",
                    "constraint": str(constraint),
                    "pdb": str(pdb),
                },
                "llm": {"model": "claude-cli/claude-opus-5"},
                "execution": {"tranche_config_path": str(Path(__file__).resolve().parents[3] / "config/campaigns/structural.template.json")},
                "run": {
                    "archive_root": str(tmp_path / "archive"),
                    "max_wall_hours": 2.5,
                    "seed": 4,
                    "worker_gpus": [0, 1],
                    "llm_gpu": None,
                    "enabled_families": ["complexa_beam"],
                },
            },
            sort_keys=False,
        )
    )
    return source
