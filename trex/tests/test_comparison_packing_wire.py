"""Selected comparison identity survives real packing and existing alias transport.

Recorded prose and comparison context create natural request pressure. The actual
packer and codec run unchanged; no provider, predictor or archive is used.
"""
from copy import deepcopy
import json

import pytest

from trex.candidate_comparisons import local_baseline_id
from trex.identity import digest
from trex.llm.context_packing import pack_request, request_bytes
from trex.reference_transport import AliasDialogue, PROFILE, restore_input


ORIGIN = "11111111-1111-4111-8111-111111111111"
FOREIGN = "22222222-2222-4222-8222-222222222222"
MAX_BYTES = 12000


def _ref(archive, local_id, char):
    return {"archive_id": archive, "kind": "result", "local_id": local_id,
            "row_sha256": char * 64}


def _request_body(form):
    parent = _ref(ORIGIN, "input-R21", "d")
    selected = [_ref(ORIGIN, "same-R17", "a"), _ref(FOREIGN, "same-R17", "b"),
                _ref(ORIGIN, "same-R17", "c")]
    prose = "Recorded expectation. " * (1000 if form != "full" else 1)
    context_refs = [_ref(ORIGIN, f"context-{i}", "e")
                    for i in range(100 if form == "core" else 0)]
    rows = []
    for i in range(7):
        contract = {"execution_parent_ref": deepcopy(parent),
                    "comparison_refs": deepcopy(context_refs)}
        if i < 3:
            contract["primary_comparison_ref"] = deepcopy(selected[i])
        elif i == 3:
            contract["primary_comparison_ref"] = None
        elif i == 6:
            contract["primary_comparison_ref"] = deepcopy(selected[1])
        row = {"candidate_id": f"comparison-wire-{i}", "hypothesis_refs": [],
               "method_family": "proteinmpnn_redesign", "config_delta": {"num_sequences": 2},
               "refilter_role": None, "parent_result_id": parent["local_id"],
               "expected_signal": prose, "intent_contract": contract}
        if i in (3, 6):
            row["baseline_result_id"] = None
        elif i == 5:
            row["baseline_result_id"] = "recorded-old-baseline"
        rows.append(row)
    summary = {"archive_id": ORIGIN, "kind": "evidence", "local_id": "tick-1",
               "row_sha256": "f" * 64}
    body = {"task_context": {"profile": "structural_campaign", "summary_ref": summary},
            "candidates": rows}
    context = {"snapshot_id": "9" * 64, "reference_profile": PROFILE,
               "detail_refs": [parent, *selected, summary]}
    return body, context, parent, selected


def _assert_comparison_meaning(view, parent, selected):
    rows = view["candidates"]
    assert len(rows) == 7
    for i, exact in enumerate(selected):
        assert rows[i]["intent_contract"].get("primary_comparison_ref") == exact
        assert rows[i]["intent_contract"]["execution_parent_ref"] == parent
        assert rows[i]["parent_result_id"] == "input-R21"
        assert rows[i]["intent_contract"]["primary_comparison_ref"]["local_id"] == "same-R17"
        assert "baseline_result_id" not in rows[i]
    assert "primary_comparison_ref" in rows[3]["intent_contract"]
    assert rows[3]["intent_contract"]["primary_comparison_ref"] is None
    assert "baseline_result_id" in rows[3] and rows[3]["baseline_result_id"] is None
    assert "primary_comparison_ref" not in rows[4]["intent_contract"]
    assert "baseline_result_id" not in rows[4]
    assert "primary_comparison_ref" not in rows[5]["intent_contract"]
    assert rows[5]["baseline_result_id"] == "recorded-old-baseline"
    assert rows[6]["intent_contract"]["primary_comparison_ref"] == selected[1]
    assert "baseline_result_id" in rows[6] and rows[6]["baseline_result_id"] is None
    # An old recorded null remains authoritative despite a conflicting nested ref.
    assert local_baseline_id(rows[6], archive_id=ORIGIN) is None


@pytest.mark.parametrize("form", ["full", "compact", "core"])
def test_actual_comparison_wire_and_alias_roundtrip_preserve_selected_identity(monkeypatch, form):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    body, context, parent, selected = _request_body(form)
    before = deepcopy(body)
    source_hash = digest(body)
    context_before = deepcopy(context)
    packed = pack_request(body, "Supervisor selected-comparison fixture", role="supervisor",
                          max_bytes=MAX_BYTES)
    assert packed["receipt"]["request_bytes"] <= MAX_BYTES
    assert request_bytes(packed["system"], packed["payload"]) <= MAX_BYTES
    payload = json.loads(packed["payload"])
    stages = [item["step"] for item in packed["receipt"].get("omissions", [])]
    if form == "full":
        assert "candidates" not in stages and "core_candidates" not in stages
    elif form == "compact":
        assert "candidates" in stages and "core_candidates" not in stages
        assert all(row.get("compact") and not row.get("core") for row in payload["candidates"])
    else:
        assert "candidates" in stages and "core_candidates" in stages
        assert stages.index("candidates") < stages.index("core_candidates")
        assert all(row.get("core") for row in payload["candidates"])
        assert all("primary_comparison_local_id" not in row["intent_contract"]
                   for row in payload["candidates"])
    _assert_comparison_meaning(payload, parent, selected)
    _assert_comparison_meaning(json.loads(packed["validation_payload"]), parent, selected)

    dialogue = AliasDialogue(context, "supervisor", call_id="comparison-scope-fixture")
    aliased = dialogue.encode(packed)
    assert request_bytes(aliased["system"], aliased["payload"]) <= MAX_BYTES
    wire = json.loads(aliased["payload"])
    aliases = [wire["candidates"][i]["intent_contract"]["primary_comparison_ref"]
               for i in range(3)]
    assert len(set(aliases)) == 3, "Equal local IDs must not merge archive or revision identity"
    manifest = aliased["reference_transport"]["manifest"]
    for alias, exact in zip(aliases, selected):
        assert isinstance(alias, str) and alias in manifest["exposed"]
        assert manifest["aliases"][alias] == exact
    # Existing input restoration uses encoded positions, preserving all four ref
    # components without reinterpreting historical prose or selecting a comparator.
    restored = json.loads(restore_input(aliased["wire_validation_payload"],
                                        aliased["reference_transport"]))
    assert restored == json.loads(aliased["validation_payload"])
    _assert_comparison_meaning(restored, parent, selected)
    assert body == before and digest(body) == source_hash
    assert context == context_before
