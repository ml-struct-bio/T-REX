"""Availability inventory is audit-only, never proof of comprehension/eligibility."""
import json

from trex.evidence_exposure import inventory
from trex.identity import RecordRef, digest
from trex.llm.context_packing import pack_request
from trex.tests.fixtures import prompt_growth as growth
from trex.tests.fixtures.context_efficiency import protected_context
from trex.decision_context import prompt_view
from trex import planner


def ref(row):
    return RecordRef("00000000-0000-0000-0000-000000000001", "result", "r", digest(row)).to_dict()


def receipt(body):
    serialized = json.dumps(body)
    return inventory({"payload": serialized, "validation_payload": serialized, "system": "fixture"})


def test_identity_only_does_not_imply_measurement_transmission():
    exact = ref({"metrics": {"x": 3}})
    got = receipt({"task_context": {"snapshot_id": "fixture", "detail_refs": [exact]}})
    assert got["inventory_valid"]
    assert got["records"][0]["occurrences"] == [{
        "path": "/task_context/detail_refs/0", "representation": "identity_only"}]


def test_projection_fields_are_view_relative_and_explicit_null_is_preserved():
    exact = ref({"metrics": {"x": 3, "unseen": 9}})
    got = receipt({"task_context": {"input_rows": [{"ref": exact, "metrics": {"x": None}}]}})
    projected = [o for o in got["records"][0]["occurrences"] if o["representation"] == "row_projection"]
    assert projected[0]["projection_field_paths"] == ["/metrics/x"]
    assert projected[0]["projection_sha256"] == digest({"metrics": {"x": None}})


def test_exact_lookup_hash_and_field_page_have_distinct_coverage():
    row = {"metrics": {"x": 3}}
    exact = ref(row)
    full = receipt({"context_expansions": [{"ref": exact, "row": row}]})
    assert full["inventory_valid"]
    assert any(o.get("exact_source_hash") for o in full["records"][0]["occurrences"])
    wrong = receipt({"context_expansions": [{"ref": exact, "row": {"metrics": {"x": 9}}}]})
    assert not wrong["inventory_valid"] and "/context_expansions/0" in wrong["invalid_locations"]
    page = receipt({"context_pages": [{"request": {"ref": exact, "field": "metrics", "offset": 0},
                                       "data": None, "complete_field": True}]})
    shown = [o for o in page["records"][0]["occurrences"] if o["representation"] == "field_page"][0]
    assert shown["projection_sha256"] == digest(None) and shown["projection_field_paths"] == ["/"]
    assert shown["complete_field"] and not shown["complete_record"]


def test_inventory_is_bound_to_final_packing_and_not_sent(monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    context = protected_context()
    context["context_sha256"] = digest({k: v for k, v in context.items() if k != "context_sha256"})
    # Use the actual serializer/packer, including its static system split.
    body = json.loads(planner.build_user_prompt(growth.evidence(context), [], []))
    packed = pack_request(body, planner.planner_system_prompt())
    manifest = packed["evidence_exposure"]
    effective = json.loads(packed["validation_payload"])
    assert manifest["inventory_valid"], manifest["invalid_locations"]
    assert manifest["effective_view_sha256"] == digest(effective)
    expected = {digest(r["ref"]): digest({k: v for k, v in r.items() if k != "ref"})
                for r in effective["task_context"]["input_rows"]}
    actual = {digest(r["ref"]): o["projection_sha256"] for r in manifest["records"]
              for o in r["occurrences"] if o["representation"] == "row_projection"}
    assert actual == expected
    assert "evidence_exposure" not in packed["payload"]
    assert "trex.evidence-exposure.v1" not in packed["system"]
    unsigned = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    assert manifest["manifest_sha256"] == digest(unsigned)


def test_default_transport_has_no_new_inventory(monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    context = growth.build_context(n_rows=100, n_decisions=8, n_failing=0, n_open=1,
                                   n_cards=2, n_groups=0, n_plans=0, n_admitted=0)
    packed = pack_request({"task_context": prompt_view(context)}, planner.planner_system_prompt())
    assert "evidence_exposure" not in packed


def test_schema_example_is_not_evidence_but_malformed_actual_ref_is_reported():
    shape = {"archive_id": "archive UUID", "kind": "record type", "local_id": "local identifier",
             "row_sha256": "content hash"}
    shown = receipt({"task_context": {"action_schema": {"reason_ref_fields": shape},
                         "presentation": {"detail_ref_catalog": {"ref_shape": shape}}}})
    assert shown["inventory_valid"] and shown["records"] == []
    actual = receipt({"task_context": {"input_rows": [{"ref": shape}]}})
    assert not actual["inventory_valid"]
