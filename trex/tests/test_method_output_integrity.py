"""Corrupt-output CPU regressions; these are not GPU qualification receipts."""
from dataclasses import replace
import json

import pytest

from trex.methods import adapters
from trex.methods.contracts import sha256, write_json
from trex.methods.worker import publish
from trex.tests.fixtures.evidence_methods import completed  # noqa: F401 fixture


from trex.tests.fixtures.method_output_integrity import refresh_marker  # noqa: F401


@pytest.mark.parametrize("artifact", ["complex_0.pdb", "assessment_0.json", "all"])
def test_completion_must_hash_required_artifacts(completed, artifact):
    root, _, context = completed
    path = root / "completed_0000.json"
    row = json.loads(path.read_text())
    if artifact == "all":
        row["files"] = {}
    else:
        del row["files"][artifact]
    write_json(path, row)
    with pytest.raises(ValueError, match="omits required artifact"):
        adapters.parse_output(root, context)


@pytest.mark.parametrize("field,value", [
    ("status", "failed"), ("family", "guideflip"), ("target_id", "other"),
    ("target_sequence", "AAA"), ("binder_sequence", "KK"),
    ("protocol", {}), ("metrics", {"esmfold2_full_iptm": .99}), ("parent", None),
])
def test_valid_hash_does_not_make_inconsistent_assessment_valid(completed, field, value):
    root, _, context = completed
    path = root / "assessment_0.json"
    report = json.loads(path.read_text())
    report[field] = value
    write_json(path, report)
    refresh_marker(root)
    with pytest.raises(ValueError, match="Assessment differs"):
        adapters.parse_output(root, context)


def test_launch_protocol_body_is_verified(completed):
    root, launch, context = completed
    launch["protocol"]["unexpected_override"] = True
    write_json(root / "launch.json", launch)
    refresh_marker(root)
    with pytest.raises(ValueError, match="protocol hash mismatch"):
        adapters.parse_output(root, context)


def test_target_residue_map_is_checked_against_structure(completed):
    root, launch, context = completed
    launch["target"]["residue_numbers"][0] += 1
    write_json(root / "launch.json", launch)
    refresh_marker(root)
    with pytest.raises(ValueError, match="target metadata"):
        adapters.parse_output(root, context)


def test_parent_lineage_is_not_just_copied_from_context(completed):
    root, _, context = completed
    with pytest.raises(ValueError, match="parent differs"):
        adapters.parse_output(root, replace(context, parent_ids=[context.candidate_id, "wrong"]))


def test_changed_parent_structure_fails_closed(completed):
    root, _, context = completed
    parent = root / "parent.pdb"
    parent.write_text(parent.read_text() + "REMARK changed parent\n")
    with pytest.raises(ValueError, match="Parent changed"):
        adapters.parse_output(root, context)


def test_refilter_cannot_publish_new_binder_under_old_parent(completed):
    root, launch, context = completed
    path = root / "parent.pdb"
    path.write_text(path.read_text().replace("LYS B", "ALA B"))
    launch["parent"]["sha256"] = sha256(path)
    launch["parent"]["binder_sequence"] = "AG"
    write_json(root / "launch.json", launch)
    assessment = root / "assessment_0.json"
    report = json.loads(assessment.read_text())
    report["parent"] = launch["parent"]
    write_json(assessment, report)
    refresh_marker(root)
    with pytest.raises(ValueError, match="selected parent binder"):
        adapters.parse_output(root, context)


@pytest.mark.parametrize("key", ["family", "metrics", "status", "binder_sequence", "parent"])
def test_plugin_extras_cannot_overwrite_protected_provenance(completed, key):
    root, launch, _ = completed
    with pytest.raises(ValueError, match="protected provenance"):
        publish(root, launch, 1, "KG", root / "parent.pdb", {"iptm": .8}, {key: None}, [])
    assert not (root / "completed_0001.json").exists()
