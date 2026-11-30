"""Cross-archive result IDs are local; binder identity is the sequence."""

from __future__ import annotations

import yaml
import pytest

from trex.archive import Archive
from trex.methods.contracts import target_identity
from trex.tasks.pool import pool_archives
from trex.tasks.profiles import digest, load_bundle
from trex.tests.fixtures.evidence_methods import pdb_file, record
from trex.tests.fixtures.task_portfolio import write_bundle


def _bundle(root, target_pdb, target_id):
    root.mkdir()
    bundle = write_bundle(root, paired=False)
    profile = bundle.path.parent / "target.yaml"
    target = yaml.safe_load(profile.read_text())
    target["states"]["state_a"]["target_id"] = target_id
    identity = target_identity(target_pdb, "A")
    target["states"]["state_a"]["structure"] = {
        "path": str(target_pdb), "sha256": identity["sha256"],
        "chain": identity["chain"], "residue_numbers": identity["residue_numbers"],
    }
    profile.write_text(yaml.safe_dump(target))
    return load_bundle(bundle.path)


def _archive(root, bundle, binder, metrics=None):
    root.mkdir()
    structure = pdb_file(root / "complex.pdb")
    if binder == "KA":
        structure.write_text(structure.read_text().replace("GLY B", "ALA B"))
    row = record("reused", target_id=bundle.states[bundle.primary_state].target_id,
                 metrics=metrics if metrics is not None else {"iPAE": .2, "pLDDT": 91, "binder_scRMSD": 1.0},
                 bins={"scoring_protocol_status": "verified",
                       "scoring_protocol_id": bundle.protocol_id,
                       "scoring_protocol_sha256": bundle.protocol_sha256},
                 artifacts={"pdb_path": str(structure),
                            "pdb_sha256": digest(structure.read_bytes())})
    Archive(root).append(row)
    return root


def test_same_raw_result_id_with_different_binders_is_not_conflated(tmp_path):
    target = pdb_file(tmp_path / "target.pdb", binder=False)
    first = _bundle(tmp_path / "first", target, "site_one")
    second = _bundle(tmp_path / "second", target, "site_two")
    archive_one = _archive(tmp_path / "archive_one", first, "KG")
    archive_two = _archive(tmp_path / "archive_two", second, "KA")
    original = [(root / "result_records.jsonl").read_bytes()
                for root in (archive_one, archive_two)]

    pooled = pool_archives([(first.path, archive_one), (second.path, archive_two)])
    assert len(pooled["candidates"]) == 2
    assert {row["sequence"] for row in pooled["candidates"]} == {"KG", "KA"}
    assert {row["sources"][0]["result_id"] for row in pooled["candidates"]} == {"reused"}
    assert len({row["sources"][0]["global_result_id"] for row in pooled["candidates"]}) == 2
    assert all(row["canonical_evaluation_count"] == 1 for row in pooled["candidates"])
    assert original == [(root / "result_records.jsonl").read_bytes()
                        for root in (archive_one, archive_two)]


def test_partial_canonical_metrics_do_not_count_as_valid_evaluation(tmp_path):
    target = pdb_file(tmp_path / "target.pdb", binder=False)
    bundle = _bundle(tmp_path / "single", target, "site_one")
    archive = _archive(tmp_path / "archive", bundle, "KG", metrics={"iPAE": .2})
    pooled = pool_archives([(bundle.path, archive)])
    assert pooled["candidates"][0]["verified_ipae_count"] == 1
    assert pooled["candidates"][0]["canonical_evaluation_count"] == 0
    with pytest.raises(ValueError, match="Same archive"):
        pool_archives([(bundle.path, archive), (bundle.path, archive)])




def test_pool_rejects_incompatible_scoring_protocol(tmp_path):
    target = pdb_file(tmp_path / "target.pdb", binder=False)
    first = _bundle(tmp_path / "first", target, "site_one")
    second = _bundle(tmp_path / "second", target, "site_two")
    task_path = second.path.parent / "task.yaml"
    task = yaml.safe_load(task_path.read_text())
    task["protocol_sha256"] = "a" * 64
    task_path.write_text(yaml.safe_dump(task))
    with pytest.raises(ValueError, match="disagree"):
        pool_archives([(first.path, _archive(tmp_path / "one", first, "KG")),
                       (second.path, tmp_path / "unused")])
