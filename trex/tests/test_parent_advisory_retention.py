"""Existing advisory observations survive bounded presentation and exact dependencies.

Synthetic facts exercise transport/identity only, not prediction quality or goals.
"""
from copy import deepcopy
import json

import pytest

from trex import decision_dependencies as dep
pass

from trex.decision_context import core_view, row_stub
from trex.identity import digest
from trex.llm.context_packing import _core_emergency, _core_minimum, pack_request

from trex.tests.fixtures.parent_advisory_retention import (  # noqa: F401
    ORIGIN,
    exact,
    advisory,
    source_context,
    decision,
    assessment,
)


@pytest.mark.parametrize("status", ["complete", "pending", "failed", "incomplete"])
@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_parent_observation_survives_core_minimum_and_emergency(role, status):
    context, row = source_context(status)
    original = deepcopy(context)
    assert row_stub(row)["advisory"] == row["advisory"]
    body = {"task_context": core_view(context, supervisor=role == "supervisor")}
    for advance in (lambda body: None, _core_minimum, _core_emergency):
        advance(body)
        kept = body["task_context"]["input_rows"]
        assert len(kept) == 1 and kept[0]["ref"] == row["ref"]
        assert kept[0]["advisory"] == [{**item, "kind": (item["kind"])}
                                         for item in row["advisory"]]
        assert kept[0]["metrics"] == row["metrics"]
        assert assessment(context, row, body)["eligible"]
    assert body["task_context"]["presentation"]["emergency"]
    assert context == original


def test_missing_existing_observation_requires_enrichment_not_new_measurement():
    context, row = source_context()
    shown = deepcopy(row)
    shown.pop("advisory")
    body = {"task_context": {"input_rows": [shown]}}
    result = dep.assess(decision(row), role="planner", context=context, payload=json.dumps(body))
    assert not result["proposals"][0]["eligible"]
    assert "advisory" in result["proposals"][0]["missing"][0]["components"]
    enriched = dep.enrich(body, context, result, max_refs=4)
    assert assessment(context, row, enriched)["eligible"]
    assert row["advisory"] == enriched[dep.KEY]["rows"][0]["facts"]["advisory"]
    assert "new decision" in enriched[dep.KEY]["instruction"]
    assert "advisory" not in body["task_context"]["input_rows"][0]


@pytest.mark.parametrize("status", ["complete", "pending", "failed", "incomplete"])
def test_existing_status_and_unfavorable_values_are_evidence_not_a_success_gate(status):
    context, row = source_context(status)
    assert assessment(context, row, {"task_context": {"input_rows": [row]}})["eligible"]
    shown = deepcopy(row)
    shown.pop("advisory")
    assert not assessment(context, row, {"task_context": {"input_rows": [shown]}})["eligible"]


@pytest.mark.parametrize("value", ["absent", [], None])
def test_no_observation_creates_no_new_requirement(value):
    context, row = source_context()
    if value == "absent":
        row.pop("advisory")
    else:
        row["advisory"] = value
    context["advisory_observations"] = {"items": []}
    context["goal"] = {"secondary_goals": []}
    context["context_sha256"] = digest({k: v for k, v in context.items() if k != "context_sha256"})
    body = {"task_context": {"input_rows": [deepcopy(row)]}}
    body["task_context"]["input_rows"][0].pop("advisory", None)
    result = assessment(context, row, body)
    assert result["eligible"] and "advisory" not in result["required"][0]["components"]


def test_same_exact_global_observation_does_not_require_duplicate_lookup():
    context, row = source_context()
    shown = deepcopy(row)
    shown.pop("advisory")
    global_item = {**deepcopy(row["advisory"][0]), "molecule_key": "fixture-molecule",
                   "barrier_contract": "advisory"}
    body = {"task_context": {"input_rows": [shown],
            "advisory_observations": {"items": [global_item]}}}
    assert assessment(context, row, body)["eligible"]


@pytest.mark.parametrize("change", ["identity_only", "other_archive", "other_hash",
                                     "other_protocol", "different_values", "boolean_number"])
def test_wrong_or_identity_only_global_observation_does_not_cover_parent(change):
    context, row = source_context()
    shown = deepcopy(row)
    shown.pop("advisory")
    item = deepcopy(row["advisory"][0])
    if change == "identity_only":
        item = {"detail_ref": item["detail_ref"]}
    elif change == "other_archive":
        item["detail_ref"]["archive_id"] = "22222222-2222-4222-8222-222222222222"
    elif change == "other_hash":
        item["detail_ref"]["row_sha256"] = "f" * 64
    elif change == "other_protocol":
        item["protocol_id"] = "another_panel"
    elif change == "boolean_number":
        item["comparison"]["sample_count"] = True
    else:
        item["comparison"]["parent_contrary_marker"] = 0.5
    body = {"task_context": {"input_rows": [shown],
            "advisory_observations": {"items": [item]}}}
    assert not assessment(context, row, body)["eligible"]


def test_mandatory_comparison_cannot_disappear_to_meet_byte_ceiling(monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    context, row = source_context()
    row["advisory"][0]["comparison"]["large_recorded_detail"] = "x" * 12000
    context["advisory_observations"] = {"items": []}
    context["summary_ref"] = exact("evidence", "summary", {"summary": "fixture"})
    with pytest.raises(ValueError, match="Mandatory context"):
        pack_request({"task_context": context}, "Fixture system", max_bytes=7000, role="planner")


def test_observation_order_duplicates_and_split_views_do_not_add_dependencies():
    context, row = source_context()
    other = advisory("pending")
    other["protocol_id"] = "second_protocol"
    other["detail_ref"] = exact("receipt", "observation:second", {"raw": "second"})
    row["advisory"].append(other)
    shown = deepcopy(row)
    shown["advisory"] = [deepcopy(other)]
    body = {"task_context": {"input_rows": [shown],
            "advisory_observations": {"items": [deepcopy(row["advisory"][0])]}}}
    assert assessment(context, row, body)["eligible"]
    shown["advisory"] = [deepcopy(other), deepcopy(row["advisory"][0]), deepcopy(other)]
    body["task_context"]["advisory_observations"]["items"] = []
    assert assessment(context, row, body)["eligible"]


@pytest.mark.parametrize("change", ["none", "identity_only", "other_archive", "other_hash", "missing_values"])
def test_exact_full_receipt_lookup_covers_only_values_actually_shown(change):
    from trex.observations.memory import snapshot_row
    context, row = source_context()
    required = row["advisory"][0]
    record = {"observation_id": "parent-panel", "kind": "complex_prediction", "protocol_id": required["protocol_id"],
              "status": required["status"], "input_ref": row["ref"]}
    receipt = {key: deepcopy(required[key]) for key in ("target_panel", "comparison", "state_failures")}
    if change == "missing_values":
        receipt.pop("comparison")
    raw = snapshot_row(record, receipt)
    ref = exact("receipt", "observation:parent-panel", raw)
    required["detail_ref"] = deepcopy(ref)
    shown = deepcopy(row)
    shown.pop("advisory")
    expansion = {"ref": deepcopy(ref), "row": raw}
    if change == "identity_only":
        expansion.pop("row")
    elif change == "other_archive":
        expansion["ref"]["archive_id"] = "22222222-2222-4222-8222-222222222222"
    elif change == "other_hash":
        expansion["ref"]["row_sha256"] = "f" * 64
    body = {"task_context": {"input_rows": [shown]}, "context_expansions": [expansion]}
    assert assessment(context, row, body)["eligible"] is (change == "none")
