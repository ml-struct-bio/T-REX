"""Raw lookup identities survive the separate method display projection."""
from copy import deepcopy

import pytest

from trex.evidence_pages import project_page, verify_page
from trex.identity import RecordRef, digest
from trex.method_lookup_view import project_expansions


from trex.tests.fixtures.method_lookup_view import card  # noqa: F401


def full_row(row, local_id="method_cards:fixture"):
    ref = RecordRef("00000000-0000-0000-0000-000000000001", "receipt", local_id, digest(row)).to_dict()
    return {"ref": ref, "row": row}


@pytest.mark.parametrize("schema", ["trex.method-card-view"])
def test_full_cards_keep_source_identity_without_retired_display_fields(schema):
    entry = full_row({"schema": schema, "goal_profile": "fixture", "cards": [card()]})
    body = {"context_expansions": [entry], "unrelated": {"nested": [1]}}
    before = deepcopy(body)
    view = project_expansions(body)
    shown = view["context_expansions"][0]
    assert body == before and digest(entry["row"]) == entry["ref"]["row_sha256"]
    assert shown["ref"] == entry["ref"]
    assert shown["row"]["goal_profile"] == "fixture"
    assert "cards" not in shown["row"]
    method = shown["row"]["methods"]["fixture"]
    assert "interpretation_limit" not in method
    assert "Fixture-specific output caveat." in method["outputs"]
    assert shown["row_projection"]["source_row_sha256"] == entry["ref"]["row_sha256"]
    assert shown["row_projection"]["source_schema"] == schema
    assert project_expansions(view) == view
    view["unrelated"]["nested"].append(2)
    assert body == before


def test_capability_notes_keep_exact_values_without_new_executable_authority():
    notes = {"runtime_evidence": {"measured_gpu_h": 1.25},
             "omitted_parameter_defaults": {"nsteps": {"initial": 60, "official": 60}},
             "limitations": ["Recorded qualification limitation."]}
    entry = full_row({"schema": "trex.capability-notes.v1", "families": {"fixture": notes},
                      "meaning": "Bound receipt notes."}, "capability_notes:fixture")
    shown = project_expansions({"context_expansions": [entry]})["context_expansions"][0]
    assert shown["row"]["methods"]["fixture"] == notes
    assert "executable" not in shown["row"]["methods"]["fixture"]
    assert shown["ref"] == entry["ref"]


@pytest.mark.parametrize("damage", ["unknown_schema", "retired_schema", "bad_hash", "malformed_cards", "duplicate_cards"])
def test_other_or_malformed_full_rows_are_unchanged(damage):
    row = {"schema": "trex.method-card-view", "cards": [card()]}
    if damage == "unknown_schema":
        row["schema"] = "trex.another-row"
    elif damage == "retired_schema":
        row["schema"] = "trex.method-card-view.v1"
    elif damage == "malformed_cards":
        row["cards"] = {"fixture": card()}
    elif damage == "duplicate_cards":
        row["cards"].append(card())
    entry = full_row(row)
    if damage == "bad_hash":
        entry["row"]["after_freeze"] = True
    body = {"context_expansions": [entry]}
    assert project_expansions(body) == body


def test_method_card_page_retains_order_coverage_refs_and_hash_scopes():
    row = {"schema": "trex.method-card-view", "cards": [card("z"), card("a"), card("m")]}
    entry = full_row(row)
    request = {"ref": entry["ref"], "field": "cards", "offset": 1, "limit": 2}
    page = project_page(digest("snapshot"), request, row)
    before = deepcopy(page)
    shown = project_expansions({"context_pages": [page]})["context_pages"][0]
    verify_page(shown, digest("snapshot"), request)
    assert page == before
    assert [item["method_family"] for item in shown["data"]] == ["a", "m"]
    for key in ("request", "snapshot_id", "field_kind", "total_items", "returned_items",
                "next_offset", "complete_field", "complete_record", "authority"):
        assert shown[key] == page[key]
    assert all("interpretation_limit" not in item for item in shown["data"])
    assert shown["row_projection"]["source_page_sha256"] == page["page_sha256"]
    assert shown["row_projection"]["source_row_sha256"] == request["ref"]["row_sha256"]
    assert shown["page_sha256"] != page["page_sha256"]
    assert project_expansions({"context_pages": [shown]}) == {"context_pages": [shown]}


@pytest.mark.parametrize("local_id,field", [("other-receipt", "cards"), ("method_cards:fixture", "other")])
def test_pages_outside_exact_method_card_receipt_and_field_are_unchanged(local_id, field):
    row = {"cards": [card()], "other": [card()]}
    ref = RecordRef("00000000-0000-0000-0000-000000000001", "receipt", local_id, digest(row)).to_dict()
    request = {"ref": ref, "field": field, "offset": 0, "limit": 1}
    page = project_page(digest("snapshot"), request, row)
    body = {"context_pages": [page]}
    assert project_expansions(body) == body


def test_raw_dialogue_lookup_deduplication_remains_bound_to_original_row():
    from trex.llm.lookup_dialogue import _received_lookups

    entry = full_row({"schema": "trex.method-card-view", "cards": [card()]})
    body = {"context_expansions": [entry]}
    received = _received_lookups(body)
    assert len(received) == 1
    project_expansions(body)
    assert _received_lookups(body) == received
    assert digest(body["context_expansions"][0]["row"]) == entry["ref"]["row_sha256"]

@pytest.mark.parametrize("with_hash", [False, True])
def test_full_lookup_input_alias_normalizes_without_inventing_source_hash(with_hash):
    source = card()
    source["inputs"] = "Use generation_conditioning.target_constraint and the authored hotspot."
    source.pop("card_sha256")
    if with_hash:
        source["card_sha256"] = digest(source)
    entry = full_row({"schema": "trex.method-card-view", "cards": [source]})
    before = deepcopy(entry)
    shown = project_expansions({"context_expansions": [entry]})["context_expansions"][0]
    method = shown["row"]["methods"]["fixture"]
    assert method["inputs"] == "Use task_context.target and the authored hotspot."
    assert "card_sha256" not in method
    if with_hash:
        assert method["source_card_sha256"] == source["card_sha256"]
    else:
        assert "source_card_sha256" not in method
    assert entry == before
    assert shown["ref"] == entry["ref"]
    assert digest(entry["row"]) == entry["ref"]["row_sha256"]


def test_paged_lookup_aliases_preserve_optional_source_hashes_and_raw_page():
    hashed = card("hashed")
    hashed["inputs"] = "Use generation_conditioning.target_constraint."
    hashed["card_sha256"] = digest({key: value for key, value in hashed.items() if key != "card_sha256"})
    hashless = {"method_family": "hashless", "inputs": "Use generation_conditioning.target_constraint."}
    row = {"schema": "trex.method-card-view", "cards": [hashed, hashless]}
    entry = full_row(row)
    request = {"ref": entry["ref"], "field": "cards", "offset": 0, "limit": 2}
    page = project_page(digest("snapshot"), request, row)
    before = deepcopy(page)
    shown = project_expansions({"context_pages": [page]})["context_pages"][0]
    assert [item["inputs"] for item in shown["data"]] == ["Use task_context.target."] * 2
    assert shown["data"][0]["source_card_sha256"] == hashed["card_sha256"]
    assert "source_card_sha256" not in shown["data"][1]
    assert page == before
    assert shown["request"] == request
    verify_page(shown, digest("snapshot"), request)
