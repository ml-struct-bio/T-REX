"""Controller source proofs are shared by factual-use consumers."""
from copy import deepcopy
from dataclasses import replace
import json
import socket
from unittest.mock import MagicMock
import pytest
from trex import campaign_contract, planner, supervisor
from trex.assessment_memory import _prepare
from trex.evidence_exposure import inventory
from trex.evidence_refs import normalize_input_references
from trex.execution import campaign_runtime as runtime
from trex.identity import RecordRef, digest
from trex.llm import lookup_dialogue, context_packing
from trex.llm.context_packing import pack_request
from trex.method_lookup_view import project_expansions
from trex.reference_transport import AliasDialogue
from trex.schemas import ResultRecord
from trex.tests.fixtures.campaign_control import bridge, campaign, card
from trex.tests.fixtures.lookup_dialogue import final_card, reply, request
from trex.tests.fixtures.output_compaction import compact_output
from trex.tests.test_dependency_redecision import gated
from trex.tests.fixtures.reference_transport_runtime import aliased, wire_reply

@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("Lookup binding tests must not use network")
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)

def lookup_packet(kind="projection"):
    origin = "11111111-1111-1111-1111-111111111111"
    if kind == "projection":
        row = {"schema": "trex.method-card-view", "goal_profile": "structural_campaign",
               "cards": [{"method_family": "protenix", "role": "observation",
                          "protocol_id": "protenix_complex_prediction",
                          "mechanism": "Compare the same binder against an authored complex."}]}
        kind, local = "receipt", "method_cards:binding"
    elif kind == "receipt":
        row = {"observation_id": "binding-observation", "kind": "complex_prediction",
               "protocol_id": "protenix_complex_prediction", "status": "complete",
               "receipt_body": {"status": "complete", "pose_support": "inconclusive_or_unavailable"}}
        local = "observation:binding-observation"
    else:
        row = {"metrics": {"pLDDT": 92.125, "iPAE": 4.25, "binder_scRMSD": 0.875},
               "bins": {"canonical_evaluation_class": "strict", "observation_profile": "canonical_af2_binder_aligned"}}
        local = "binding-result"
    ref = RecordRef(origin, kind, local, digest(row)).to_dict()
    context = {"profile": "structural_campaign", "context_efficiency_profile": "shared_evidence",
               "snapshot_id": digest("binding-snapshot"), "detail_refs": [ref]}
    return {"task_context": context, "context_expansions": [{"ref": ref, "row": row}]}, ref

@pytest.mark.parametrize("kind", ["receipt", "result", "projection"])
def test_common_verifier_raw_and_source_bound_public_display(kind):
    from trex.method_lookup_view import verified_lookup_row
    body, ref = lookup_packet(kind)
    original = deepcopy(body)
    source = body["context_expansions"][0]
    shown = project_expansions(body)["context_expansions"][0]
    assert verified_lookup_row(source) == source["row"]
    if kind == "projection":
        assert digest(shown["row"]) != ref["row_sha256"]
        assert verified_lookup_row(shown) is None
    else:
        assert shown["row"] == source["row"]
        assert digest(shown["row"]) == ref["row_sha256"]
        assert verified_lookup_row(shown) == source["row"]
    assert verified_lookup_row(shown, body["context_expansions"]) == shown["row"]
    assert shown["ref"] == ref and body == original

@pytest.mark.parametrize("damage", ["display", "marker", "source", "source_ref", "missing_source"])
def test_common_verifier_rejects_changed_or_unbound_display(damage):
    from trex.method_lookup_view import verified_lookup_row
    body, ref = lookup_packet()
    shown = project_expansions(body)["context_expansions"][0]
    sources = deepcopy(body["context_expansions"])
    if damage == "display":
        shown["row"]["tampered"] = True
    elif damage == "marker":
        shown["row_projection"]["source_row_sha256"] = "f" * 64
    elif damage == "source":
        sources[0]["row"]["tampered"] = True
    elif damage == "source_ref":
        sources[0]["ref"]["local_id"] = "another-observation"
    else:
        sources = []
    assert verified_lookup_row(shown, sources) is None
    assert body["context_expansions"][0]["ref"] == ref

@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_actual_pack_keeps_verified_lookup_inventory(role):
    body, ref = lookup_packet()
    original = deepcopy(body)
    packed = pack_request(body, "Review exact evidence.", role=role, max_bytes=270000)
    shown = json.loads(packed["validation_payload"])["context_expansions"][0]
    exposure = packed["evidence_exposure"]
    assert shown["row"]["methods"]["protenix"]["protocol_id"] == "protenix_complex_prediction"
    assert exposure["inventory_valid"] and not exposure["invalid_locations"]
    record = next(item for item in exposure["records"] if item["ref"] == ref)
    assert any(o["representation"] == "row_projection" for o in record["occurrences"])
    assert not any(o["representation"] == "unverified_row" for o in record["occurrences"])
    assert body == original

def test_actual_pack_lookup_counts_as_supplied_evidence():
    body, ref = lookup_packet()
    packed = pack_request(body, "Review evidence.", role="planner", max_bytes=270000)
    supplied = {digest(item["ref"]) for item in packed["evidence_exposure"]["records"] if any(
        o.get("representation") not in {"identity_only", "unverified_row"}
        for o in item.get("occurrences", []))}
    assert digest(ref) in supplied

def test_actual_assessment_uses_same_source_before_and_after_projection():
    body, ref = lookup_packet()
    qref = RecordRef(ref["archive_id"], "hypothesis", "H-binding", digest("question")).to_dict()
    question = {"hypothesis_id": "H-binding", "assessment_evidence_signature": digest("scope"),
                "detail_ref": qref}
    body["task_context"]["detail_refs"].append(qref)
    body["task_context"]["active_question_memory"] = [question]
    original = deepcopy(body)
    update = [{"question_id": "H-binding", "assessment": "supported",
               "reason": "The supplied computational observation addresses this test question.",
               "supersedes_assessment_id": None, "evidence_refs": [ref]}]
    raw = {"system": "Review evidence.", "payload": json.dumps(body), "validation_payload": json.dumps(body)}
    accepted_raw, rejected_raw = _prepare(update, context=body["task_context"],
        user_payload=raw["validation_payload"], usage={"evidence_exposure": inventory(raw)})
    assert len(accepted_raw) == 1 and not rejected_raw
    packed = pack_request(body, "Review evidence.", role="planner", max_bytes=270000)
    accepted, rejected = _prepare(update, context=body["task_context"],
        user_payload=packed["validation_payload"], usage={"evidence_exposure": packed["evidence_exposure"]})
    assert len(accepted) == 1 and not rejected
    assert accepted[0]["evidence_refs"] == accepted_raw[0]["evidence_refs"] == [ref]
    assert body == original

@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_alias_inventory_rebuild_reuses_existing_raw_source(role):
    body, ref = lookup_packet()
    original = deepcopy(body)
    packed = pack_request(body, "Review evidence.", role=role, max_bytes=270000)
    encoded = AliasDialogue(body["task_context"], role, call_id="binding-fixture").encode(
        packed, source_expansions=body["context_expansions"])
    rebuilt = inventory(encoded, source_expansions=body["context_expansions"])
    assert rebuilt["inventory_valid"]
    record = next(item for item in rebuilt["records"] if item["ref"] == ref)
    assert any(o["representation"] == "row_projection" for o in record["occurrences"])
    assert "source_expansions" not in json.loads(encoded["payload"])
    wire = json.loads(encoded["payload"])
    assert wire["context_expansions"][0]["ref"] == "R1"
    assert wire["context_expansions"][0]["row"]["methods"]["protenix"]["protocol_id"] == "protenix_complex_prediction"
    assert body == original

@pytest.mark.parametrize("row", [[1, 2.25, False], "raw scalar", None])
def test_exact_raw_nonobject_lookup_inventory_remains_supported(row):
    ref = RecordRef("11111111-1111-1111-1111-111111111111", "receipt", "raw", digest(row)).to_dict()
    body = {"context_expansions": [{"ref": ref, "row": row}]}
    payload = json.dumps(body)
    exposure = inventory({"system": "Fixture", "payload": payload, "validation_payload": payload})
    assert exposure["inventory_valid"]
    assert any(o["representation"] == "full_row" for o in exposure["records"][0]["occurrences"])

@pytest.mark.parametrize("damage", ["display", "marker", "source", "source_ref", "source_absent"])
def test_inventory_rejects_forged_or_corrupted_projected_source(damage):
    body, _ = lookup_packet()
    shown = project_expansions(body)
    sources = deepcopy(body["context_expansions"])
    if damage == "display":
        shown["context_expansions"][0]["row"]["tampered"] = True
    elif damage == "marker":
        shown["context_expansions"][0]["row_projection"]["source_row_sha256"] = "f" * 64
    elif damage == "source":
        sources[0]["row"]["tampered"] = True
    elif damage == "source_ref":
        sources[0]["ref"]["local_id"] = "other"
    else:
        sources = []
    payload = json.dumps(shown)
    result = inventory({"system": "Fixture", "payload": payload, "validation_payload": payload},
                       source_expansions=sources)
    assert not result["inventory_valid"]
    assert result["invalid_locations"] == ["/context_expansions/0"]

def test_pruned_catalog_citation_requires_exact_shown_controller_source():
    body, ref = lookup_packet()
    body["task_context"]["detail_refs"] = []
    packed = pack_request(body, "Read exact evidence.", role="planner", max_bytes=270000)
    response = {"evidence_refs": [deepcopy(ref)]}
    allowed = {RecordRef(**ref).key}
    fixed, repairs, invalid = normalize_input_references(
        response, packed["validation_payload"], allowed, source_expansions=body["context_expansions"])
    assert not invalid and fixed["evidence_refs"] == [RecordRef(**ref).key]
    assert response["evidence_refs"] == [ref] and repairs
    _, _, invalid = normalize_input_references(response, packed["validation_payload"], allowed)
    assert invalid and invalid[0].startswith("unresolved_typed_evidence_ref:")
    _, _, invalid = normalize_input_references(
        response, packed["validation_payload"], set(), source_expansions=body["context_expansions"])
    assert invalid

def test_source_cache_cannot_grant_an_unshown_citation():
    body, ref = lookup_packet()
    body["task_context"]["detail_refs"] = []
    hidden_sources = deepcopy(body.pop("context_expansions"))
    response = {"evidence_refs": [ref]}
    _, _, invalid = normalize_input_references(
        response, json.dumps(body), {RecordRef(**ref).key}, source_expansions=hidden_sources)
    assert invalid and invalid[0].startswith("unresolved_typed_evidence_ref:")

@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("aliases", [False, True])
def test_actual_role_lookup_accepts_pruned_citation_with_source_binding(campaign, monkeypatch, role, aliases):
    adapter, initial = campaign
    original_result = next(adapter.archive.iter_records(ResultRecord))
    parent = initial.task_context["input_rows"][0]["ref"]
    adapter.archive.append(replace(original_result, result_id="source-binding-result",
        bins={**original_result.bins, "observation_profile": "canonical_af2_binder_aligned"}))
    evidence = gated(replace(initial, task_context=runtime.project(adapter, initial, slots=2)))
    if aliases:
        evidence = aliased(evidence)
    context = evidence.task_context
    ref = next(r["ref"] for r in context["input_rows"] if r["ref"]["local_id"] == "source-binding-result")
    original = deepcopy(context)
    real_pack = lookup_dialogue.pack_request
    def compact_after_lookup(body, system_prompt, **kwargs):
        body = deepcopy(body)
        if body.get("context_expansions"):
            assert context_packing._detail_catalog(body)
            body["task_context"]["input_rows"] = [r for r in body["task_context"].get("input_rows", [])
                                                  if r.get("ref") != ref]
            body["task_context"].pop("input_row_index", None)
        return real_pack(body, system_prompt, **kwargs)
    monkeypatch.setattr(lookup_dialogue, "pack_request", compact_after_lookup)
    base = final_card(evidence)
    base["cards"][0]["comparison_refs"] = [{"ref": parent, "primary": True}]
    citation = "context_expansions[0].row.bins.observation_profile" if aliases else deepcopy(ref)
    if role == "planner":
        base["cards"][0]["evidence_refs"] = [citation]
        final = base
    else:
        h = planner._materialize_cards(base, target_id=evidence.target_id, tick_id=1)[0]
        candidates = campaign_contract.build_candidates([h], evidence)
        final = compact_output(candidates[0].candidate_id)
        final["candidate_decisions"][0]["evidence_refs"] = [citation]
    client = MagicMock()
    lookup = request(evidence, refs=[ref])
    def provider(messages, **kwargs):
        obj = lookup if client.chat.call_count == 1 else final
        return wire_reply(obj, messages, context, role) if aliases else reply(obj)
    client.chat.side_effect = provider
    module = planner if role == "planner" else supervisor
    monkeypatch.setattr(module, "create_client", lambda *args, **kwargs: client)
    resolver = lambda refs: runtime.resolve_context_refs(adapter, context, refs)
    if role == "planner":
        out = planner.call_planner(evidence, [], [], tick_id_int=1, context_resolver=resolver)
        assert out.valid and len(out.cards) == 1, out.fail_reason
    else:
        out = supervisor.call_supervisor(evidence, [h], candidates, context_resolver=resolver,
            cfg=supervisor.SupervisorCallConfig())
        assert out.valid and len(out.candidate_decisions) == 1, out.fail_reason
    assert client.chat.call_count == 2
    assert out.usage["evidence_exposure"]["inventory_valid"]
    sent = json.loads(client.chat.call_args.args[0][0]["content"])
    assert "context_expansions" in sent
    if not aliases:
        shown = sent["context_expansions"][0]
        assert shown["ref"] == ref and shown["row_projection"]["source_row_sha256"] == ref["row_sha256"]
        assert ref not in sent["task_context"].get("detail_refs", [])
    assert evidence.task_context == original
