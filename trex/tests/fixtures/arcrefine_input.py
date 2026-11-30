"""Fixtures and helpers that ``test_arcrefine_input.py`` shares with other test modules."""

import pytest
from trex.af2_observation import file_sha256
from trex.identity import RecordRef


@pytest.fixture
def parent(tmp_path):
    path = tmp_path / "parent.pdb"
    lines = []
    for serial, chain in enumerate(("A", "B", "C", "D"), 1):
        lines.append(f"ATOM  {serial:5d}  CA  ALA {chain}   1    {float(serial):8.3f}{0.:8.3f}{0.:8.3f}  1.00 90.00           C")
    path.write_text("\n".join(lines) + "\nEND\n")
    return dict(parent_ref=RecordRef("00000000-0000-4000-8000-000000000001", "result", "parent", "a" * 64),
                parent_pdb=path, parent_sha256=file_sha256(path), binder_chain="D",
                target_sequences={"A": "A", "B": "A", "C": "A"},
                use_target_msa=True, seed=0)
