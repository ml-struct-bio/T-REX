"""Verified AF2 projections expose existing strict/near-miss gates without inventing a new model."""

import pytest

from trex.archive import Archive
from trex.tasks.evidence import cards_from_archive
from trex.tasks.profiles import digest
from trex.tests.fixtures.evidence_methods import pdb_file, record
from trex.tests.fixtures.task_portfolio import write_bundle


@pytest.mark.parametrize(("metrics", "strict", "near"), [
    ({"pLDDT": 95.0, "iPAE": 0.10, "binder_scRMSD": 1.0}, 1.0, 0.0),
    ({"pLDDT": 89.0, "iPAE": 0.23, "binder_scRMSD": 1.2}, 0.0, 1.0),
    ({"pLDDT": 77.0, "iPAE": 0.98, "binder_scRMSD": 89.0}, 0.0, 0.0),
    ({"iPAE": 0.10}, None, None),
])
def test_derived_structural_gate_requires_complete_verified_axes(tmp_path, metrics, strict, near):
    bundle = write_bundle(tmp_path, paired=False)
    structure = pdb_file(tmp_path / "complex.pdb")
    row = record("observed", target_id="toy_a", metrics=metrics,
                 bins={"scoring_protocol_status": "verified",
                       "scoring_protocol_id": bundle.protocol_id,
                       "scoring_protocol_sha256": bundle.protocol_sha256},
                 artifacts={"pdb_path": str(structure),
                            "pdb_sha256": digest(structure.read_bytes())})
    archive = tmp_path / "archive"
    Archive(archive).append(row)
    cards, _ = cards_from_archive(bundle, archive)
    observations = {item.metric: item.value for item in cards[0].observations}
    assert observations.get("af2.strict_success") == strict
    assert observations.get("af2.near_miss") == near
