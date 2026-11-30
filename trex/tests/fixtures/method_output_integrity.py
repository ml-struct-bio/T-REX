"""Fixtures and helpers that ``test_method_output_integrity.py`` shares with other test modules."""

import json
from trex.methods.contracts import sha256, write_json


def refresh_marker(root, **changes):
    path = root / "completed_0000.json"
    row = json.loads(path.read_text())
    row.update(changes)
    row["launch_sha256"] = sha256(root / "launch.json")
    row["files"] = {name: sha256(root / name) for name in row["files"]}
    write_json(path, row)
