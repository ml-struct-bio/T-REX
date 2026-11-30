"""Partial lookup boundaries; real providers require separate qualification."""
import copy
import json
import uuid
from dataclasses import replace
from functools import partial
from unittest.mock import MagicMock

import pytest

from trex import planner
from trex.evidence_pages import project_page, validate_request, verify_page
from trex.execution import campaign_runtime as runtime
from trex.identity import EvidenceSnapshot, RecordRef, digest
from trex.schemas import ResultRecord
from trex.tests.fixtures.lookup_dialogue import reply, final_card
from trex.tests.fixtures.campaign_control import campaign, bridge


def fixture_page(row, field="items", offset=0, limit=16):
    ref = RecordRef(str(uuid.uuid4()), "evidence", "same_local_id", digest(row))
    snapshot = EvidenceSnapshot([(ref, row)])
    request = dict(ref=ref.to_dict(), field=field, offset=offset, limit=limit)
    return snapshot, request


def test_list_pages_preserve_exact_values_and_restart_identity():
    row = {"items": [{"value": 89.123456789, "paired": [0, .3, .4, .5]} for _ in range(35)]}
    snapshot, req = fixture_page(row)
    first = project_page(snapshot.snapshot_id, req, snapshot.resolve(RecordRef(**req["ref"])))
    assert first["data"] == row["items"][:16]
    assert first["next_offset"] == 16 and not first["complete_record"] and not first["complete_field"]
    resumed = EvidenceSnapshot([(RecordRef(**req["ref"]), json.loads(json.dumps(row)))])
    assert project_page(resumed.snapshot_id, req, row) == first
    verify_page(first, snapshot.snapshot_id, req)
    req["offset"] = 32
    last = project_page(snapshot.snapshot_id, req, row)
    assert last["returned_items"] == 3 and last["next_offset"] is None
    assert not last["complete_field"]  # Last page alone is not the full field.


@pytest.mark.parametrize("field,value,limit,expected", [
    ("items", {"z": 1, "a": 2, "m": 3}, 2, {"a": 2, "m": 3}),
    ("items", None, 1, None), ("items", [], 16, []), ("items", {}, 16, {})])
def test_field_types_and_stable_map_order(field, value, limit, expected):
    row = {field: value}
    snapshot, req = fixture_page(row, field=field, limit=limit)
    assert project_page(snapshot.snapshot_id, req, row)["data"] == expected


@pytest.mark.parametrize("patch", [{"offset": True}, {"offset": -1}, {"limit": 17},
                                  {"limit": False}, {"field": ""}, {"extra": 1}])
def test_page_request_validation(patch):
    _, req = fixture_page({"items": []})
    req.update(patch)
    with pytest.raises(ValueError):
        validate_request(req)


@pytest.mark.parametrize("damage", ["row", "namespace", "field", "offset", "payload", "snapshot"])
def test_page_identity_and_partial_evidence_guards(damage):
    row = {"items": [1, 2, 3]}
    snapshot, req = fixture_page(row)
    page = project_page(snapshot.snapshot_id, req, row)
    with pytest.raises(ValueError):
        if damage == "row":
            project_page(snapshot.snapshot_id, req, {"items": [9]})
        elif damage == "namespace":
            req["ref"]["archive_id"] = str(uuid.uuid4())
            snapshot.resolve(RecordRef(**req["ref"]))
        elif damage in {"field", "offset"}:
            req[damage] = "missing" if damage == "field" else 3
            project_page(snapshot.snapshot_id, req, row)
        else:
            page["data" if damage == "payload" else "snapshot_id"] = [8] if damage == "payload" else digest("other")
            verify_page(page, snapshot.snapshot_id, req)


from trex.tests.fixtures.evidence_pages import page_request  # noqa: F401


def test_actual_planner_resolver_path_pages_oversized_row(campaign, monkeypatch):
    adapter, evidence = campaign
    original = next(adapter.archive.iter_records(ResultRecord))
    adapter.archive.append(replace(original, result_id="oversized",
                                  bins={**original.bins, "raw_log": "x" * 100000}))
    evidence = replace(evidence, task_context=runtime.project(adapter, evidence))
    req = page_request(evidence)
    req["needs_context_pages"][0]["ref"] = next(r["ref"] for r in evidence.task_context["input_rows"]
                                               if r["ref"]["local_id"] == "oversized")
    resolver = partial(runtime.resolve_context_refs, adapter, evidence.task_context)
    with pytest.raises(ValueError, match="byte limit"):
        resolver([req["needs_context_pages"][0]["ref"]])
    client = MagicMock(); client.chat.side_effect = [reply(req), reply(final_card(evidence))]
    monkeypatch.setattr(planner, "create_client", lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1, context_resolver=resolver)
    assert out.valid, out.fail_reason
    payload = json.loads(client.chat.call_args_list[1].args[0][0]["content"])
    assert "context_expansions" not in payload
    page = payload["context_pages"][0]
    assert page["data"] == original.metrics and page["complete_record"] is False
    assert out.usage["context_calls"][0]["lookup_kind"] == "needs_context_pages"


@pytest.mark.parametrize("damage", ["mixed", "empty", "repeat", "wrong_hash", "oversized_item"])
def test_invalid_or_unbounded_page_never_authorizes_work(campaign, monkeypatch, damage):
    adapter, evidence = campaign
    req = page_request(evidence)
    resolver = partial(runtime.resolve_context_refs, adapter, evidence.task_context)
    if damage == "mixed":
        req["needs_context_refs"] = [req["needs_context_pages"][0]["ref"]]
    elif damage == "empty":
        req["needs_context_pages"] = []
    elif damage == "wrong_hash":
        req["needs_context_pages"][0]["ref"]["row_sha256"] = digest("stale")
    elif damage == "oversized_item":
        from trex.decision_context import LIMITS
        monkeypatch.setitem(LIMITS, "max_expanded_bytes", 1)
    client = MagicMock(); client.chat.return_value = reply(req)
    monkeypatch.setattr(planner, "create_client", lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1, context_resolver=resolver)
    assert not out.valid and not out.cards
    assert client.chat.call_count == (2 if damage == "repeat" else 1)
