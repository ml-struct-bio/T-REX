"""Nested pages preserve exact source binding and the existing shared lookup flow."""
from copy import deepcopy
from dataclasses import replace
from functools import partial
from unittest.mock import MagicMock
import json
import uuid
import pytest

from trex import planner, supervisor
from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE
from trex.evidence_pages import project_page, validate_request, verify_page
from trex.execution import campaign_runtime as runtime
from trex.identity import RecordRef, digest
from trex.method_lookup_view import project_expansions
from trex.methods.evidence import evaluation_feedback
from trex.schemas import ResultRecord
from trex.tests.fixtures.lookup_dialogue import reply
from trex.tests.fixtures.campaign_control import bridge, campaign
from trex.tests.fixtures.method_lookup_view import card
from trex.tests.fixtures.planner_reply import planner_reply


def source_request(row, field, *, kind="evidence", local_id="nested"):
    ref = RecordRef(str(uuid.uuid4()), kind, local_id, digest(row)).to_dict()
    return {"ref": ref, "field": field, "offset": 0, "limit": 16}


def test_nested_pages_reconstruct_exact_list_without_mutating_source():
    row = {"independent_evaluations": {"protocols": [{"i": i, "score": .123456789} for i in range(35)]}}
    original = deepcopy(row)
    request = source_request(row, ["independent_evaluations", "protocols"])
    snapshot = digest("frozen")
    restored = []
    for offset in (0, 16, 32):
        page = project_page(snapshot, {**request, "offset": offset}, row)
        verify_page(page, snapshot, {**request, "offset": offset})
        assert page["total_items"] == 35 and not page["complete_record"]
        assert project_expansions({"context_pages": [page]}) == {"context_pages": [page]}
        restored.extend(page["data"])
    assert restored == row["independent_evaluations"]["protocols"] and row == original
    assert page["next_offset"] is None and page["returned_items"] == 3
    assert not page["complete_field"]


def test_literal_dotted_key_is_distinct_from_nested_path():
    row = {"a.b": ["literal"], "a": {"b": ["nested"]}}
    request = source_request(row, "a.b")
    assert project_page(digest("frozen"), request, row)["data"] == ["literal"]
    assert project_page(digest("frozen"), {**request, "field": ["a", "b"]}, row)["data"] == ["nested"]
    assert project_page(digest("frozen"), {**request, "field": ["a.b"]}, row)["data"] == ["literal"]


@pytest.mark.parametrize("field", [[], [""], ["a", 0], ["a", True], ["x" * 129], False, {"a": "b"}])
def test_invalid_path_selectors_are_rejected(field):
    with pytest.raises(ValueError):
        validate_request(source_request({"a": {}}, field))


@pytest.mark.parametrize("field", [["missing", "b"], ["a", "missing"], ["a", "b", "c"]])
def test_missing_or_nondictionary_path_never_falls_back(field):
    row = {"a": {"b": [1]}, "a.b.c": ["unrelated"]}
    with pytest.raises(ValueError, match="absent"):
        project_page(digest("frozen"), source_request(row, field), row)


def test_nested_null_is_present_and_path_changes_remain_hash_bound():
    row = {"a": {"b": None, "c": [1]}}
    request = source_request(row, ["a", "b"])
    request["limit"] = 1
    page = project_page(digest("frozen"), request, row)
    assert page["data"] is None and page["total_items"] == 1
    with pytest.raises(ValueError):
        verify_page(page, digest("frozen"), {**request, "field": ["a", "c"]})
    with pytest.raises(ValueError, match="hash"):
        project_page(digest("frozen"), request, {"a": {"b": 0}})


@pytest.mark.parametrize("field", [["cards"], ["observation_protocols"]])
def test_single_key_arrays_keep_existing_display_and_original_request(field):
    name = field[0]
    row = {name: [card()] if name == "cards" else {"fixture": {"kind": "af2_refold"}}}
    request = source_request(row, field, kind="receipt", local_id="method_cards:fixture" if name == "cards" else "observations")
    page = project_page(digest("frozen"), request, row)
    shown = project_expansions({"context_pages": [page]})["context_pages"][0]
    verify_page(shown, digest("frozen"), request)
    assert shown["request"] == request and shown["row_projection"]["source_page_sha256"] == page["page_sha256"]


def test_single_key_metrics_path_retains_existing_dependency_facts():
    from trex.decision_dependencies import _visible_rows
    row = {"metrics": {"pLDDT": 92., "iPAE": .1, "binder_scRMSD": 1.}}
    request = source_request(row, ["metrics"], kind="result")
    page = project_page(digest("frozen"), request, row)
    facts = list(_visible_rows({"task_context": {"snapshot_id": digest("frozen")}, "context_pages": [page]}))
    assert facts == [(request["ref"], {"metrics": row["metrics"]})]


@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("bridge", [STRUCTURAL_BINDER_PROFILE], indirect=True)
def test_both_roles_recover_full_summary_overflow_with_a_nested_page(campaign, monkeypatch, role):
    adapter, evidence = campaign
    from trex.context_profiles import SHARED_EVIDENCE
    adapter.config["campaign"]["context_profile"] = SHARED_EVIDENCE
    original = next(adapter.archive.iter_records(ResultRecord))
    rows = []
    for i in range(100):
        row = replace(original, result_id="independent_" + str(i), method_family="esmfold2_fast",
                      parent_ids=["fixture-launch"], metrics={"esmfold2_fast_iptm": .74}, gpu_h=.2,
                      bins={"output_chain_identity": "verified", "scoring_protocol_status": "verified",
                            "scoring_protocol_sha256": digest({"fixture_protocol": i}),
                            "critic_usage": "evaluation_only", "target_sequence_sha256": "target"},
                      artifacts={**original.artifacts, "output_chain_map": json.dumps({
                          "binder_chain": "B", "sequence_sha256": {"B": digest(i)}})})
        rows.append(row)
        adapter.archive.append(row)
    block = evaluation_feedback(rows)
    assert len(block["protocols"]) == 100
    assert "interpretation" not in block
    assert all("use_policy" not in group for group in block["protocols"])
    evidence = replace(evidence, independent_evaluations=block)
    evidence = replace(evidence, task_context=runtime.project(adapter, evidence))
    context = evidence.task_context
    source_ref = context["summary_ref"]
    request = {"ref": source_ref, "field": ["independent_evaluations", "protocols"], "offset": 0, "limit": 3}
    resolver = partial(runtime.resolve_context_refs, adapter, context)
    with pytest.raises(runtime.ContextTooLarge):
        resolver([source_ref])
    direct = resolver([request])[0]
    assert direct["data"] == block["protocols"][:3]
    assert direct["total_items"] == 100 and direct["next_offset"] == 3
    final = {"abstain": True, "rationale": "Inspect the three source-bound evaluation groups."}
    if role == "planner":
        final = planner_reply(**final)
    else:
        final.update(mode_mixture={}, candidate_decisions=[], actions=[])
    responses = [
        {"snapshot_id": context["snapshot_id"], "needs_context_refs": [source_ref], "rationale": "Inspect evaluation protocols."},
        {"snapshot_id": context["snapshot_id"], "needs_context_pages": [request], "rationale": "Read a bounded protocol page."},
        final,
    ]
    client = MagicMock()
    client.chat.side_effect = [reply(value) for value in responses]
    module = planner if role == "planner" else supervisor
    monkeypatch.setattr(module, "create_client", lambda *a, **k: client)
    if role == "planner":
        out = module.call_planner(evidence, [], [], tick_id_int=1, context_resolver=resolver)
    else:
        out = module.call_supervisor(evidence, [], [], context_resolver=resolver)
    assert out.valid and (len(out.cards) == 1 if role == "planner" else out.abstain), out.fail_reason
    assert client.chat.call_count == 3
    for call in client.chat.call_args_list:
        system = call.kwargs["system"]
        assert system.count("Independent evaluations are sequence- and protocol-specific diagnostics") == 1
        assert "Failed/missing evaluations are unknown." in system
    first = json.loads(client.chat.call_args_list[0].args[0][0]["content"])
    assert "independent_evaluations" not in first["evidence"]
    last = json.loads(client.chat.call_args.args[0][0]["content"])
    [page] = last["context_pages"]
    verify_page(page, context["snapshot_id"], request)
    assert page["data"] == direct["data"]
    for group in page["data"]:
        assert group["verified_sequence_count"] == 1 and "unique_sequences" not in group
        assert group["paired_evaluation_count"] == 0 and "paired_canonical_evaluations" not in group
        assert group["recorded_gpu_h"] == .2 and "worker_gpu_h" not in group
        assert group["metrics"]["esmfold2_fast_iptm"]["contributing_sequence_count"] == 1
        assert "unique_sequences" not in group["metrics"]["esmfold2_fast_iptm"]
    assert page["total_items"] == 100 and not page["complete_record"]
    assert out.usage["evidence_exposure"]["inventory_valid"]
    refs = module._allowed_evidence_refs(evidence, []) if role == "planner" else module._allowed_evidence_refs(evidence, [], [])
    assert {row["evaluation_result_id"] for group in page["data"] for row in group["examples"]} <= refs
