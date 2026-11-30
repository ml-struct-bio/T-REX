"""Target-independent malformed-input and exact-reference boundaries."""
import copy
import json
import uuid

import pytest

from trex.evidence_pages import project_page, validate_request, verify_page
from trex.identity import EvidenceSnapshot, RecordRef, archive_uuid, digest, validated_snapshot_id


ORIGIN = "00000000-0000-0000-0000-000000000001"


def reference(**changes):
    fields = dict(archive_id=ORIGIN, kind="evidence", local_id="r1", row_sha256=digest({}))
    return RecordRef(**{**fields, **changes})


@pytest.mark.parametrize("value", [None, [], {}, True, 123, uuid.UUID(ORIGIN), "not-a-uuid"])
def test_malformed_archive_id_is_a_validation_error(value):
    with pytest.raises(ValueError, match="archive UUID"):
        reference(archive_id=value)


@pytest.mark.parametrize("value", [None, [], {}, True, 123, "unknown"])
def test_malformed_reference_kind_is_a_validation_error(value):
    with pytest.raises(ValueError, match="reference kind"):
        reference(kind=value)


@pytest.mark.parametrize("value", [None, [], "r1", {},
                                  {**reference().to_dict(), "extra": 1},
                                  {k: v for k, v in reference().to_dict().items() if k != "local_id"}])
def test_malformed_page_ref_is_a_validation_error(value):
    with pytest.raises(ValueError):
        validate_request(dict(ref=value, field="items", offset=0, limit=1))


@pytest.mark.parametrize("payload", [None, [], "origin", 7, True,
                                     {"schema": "trex.archive-identity.v1", "archive_id": None},
                                     {"schema": "trex.archive-identity.v1", "archive_id": []}])
def test_malformed_archive_manifest_is_a_validation_error(tmp_path, payload):
    path = tmp_path / "archive_identity.json"
    path.write_text(json.dumps(payload))
    original = path.read_bytes()
    with pytest.raises(ValueError):
        archive_uuid(tmp_path, create=True)
    assert path.read_bytes() == original


def test_snapshot_and_page_keep_exact_namespace_revision_and_detached_values():
    row = {"items": [{"value": 1.23456789}, {"value": None}]}
    ref = reference(row_sha256=digest(row))
    snapshot = EvidenceSnapshot([(ref, row)])
    assert validated_snapshot_id([(ref, row)]) == snapshot.snapshot_id
    with pytest.raises(ValueError, match="Duplicate namespaced record"):
        validated_snapshot_id([(ref, row), (ref, row)])
    with pytest.raises(ValueError, match="Record hash does not match"):
        validated_snapshot_id([(ref, {"items": []})])
    original = copy.deepcopy(row)
    row["items"][0]["value"] = 0
    resolved = snapshot.resolve(ref)
    assert resolved == original
    resolved["items"].clear()
    assert snapshot.resolve(ref) == original
    resumed = EvidenceSnapshot([(ref, json.loads(json.dumps(original)))])
    assert resumed.snapshot_id == snapshot.snapshot_id
    request = dict(ref=ref.to_dict(), field="items", offset=0, limit=1)
    page = project_page(snapshot.snapshot_id, request, original)
    verify_page(page, resumed.snapshot_id, request)
    assert page["data"] == original["items"][:1]
    assert page["complete_record"] is False
    for wrong in [reference(archive_id="00000000-0000-0000-0000-000000000002", row_sha256=digest(original)),
                  reference(kind="result", row_sha256=digest(original)),
                  reference(row_sha256=digest({"items": []}))]:
        with pytest.raises(ValueError, match="Reference absent"):
            resumed.resolve(wrong)
