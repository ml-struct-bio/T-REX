"""Fixtures and helpers that ``test_native_target_preflight.py`` shares with other test modules."""

import json
from trex.tests.fixtures.validation import _ONE_RESIDUE_PDB


def native_fixture(tmp_path):
    config = tmp_path / "target.json"
    pdb = tmp_path / "target.pdb"
    pdb.write_text(_ONE_RESIDUE_PDB)
    config.write_text(json.dumps({"target_id": "fixture", "chain_ids": ["A"], "hotspots": ["A1"]}))
    table = tmp_path / "configs/targets/targets_dict.yaml"
    table.parent.mkdir(parents=True)
    entry = {"source": "fixture", "target_filename": "target", "pdb_id": None, "target_path": str(pdb), "target_input": "A1-1",
             "hotspot_residues": ["A1"], "binder_length": [80, 150]}
    return config, pdb, table, entry
