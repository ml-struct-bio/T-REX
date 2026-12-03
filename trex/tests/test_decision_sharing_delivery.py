"""Exact-sharing delivery across packing, source exposure and provider transport."""
from copy import deepcopy
from dataclasses import replace
import json
import socket
from unittest.mock import MagicMock

import pytest

from trex import decision_dependencies as dep, planner, supervisor
from trex.context_profiles import FULL_REFS, GOAL_CONTEXT, REFERENCE_ALIASES
from trex.evidence_refs import normalize_input_references
from trex.execution_examples import SEMANTICS
from trex.identity import digest
from trex.llm import context_packing as packing, decision_sharing
from trex.reference_transport import AliasDialogue, restore_input
from trex.tests.fixtures.role_dialogue import reply
from trex.tests.fixtures.campaign_control import campaign, bridge
from trex.tests.fixtures.execution_examples_delivery import FAMILY, _evidence
from trex.tests.fixtures.parent_advisory_retention import advisory
from trex.tests.fixtures.target_neutral_campaign import target_campaign
from trex.tests.fixtures.planner_reply import planner_reply


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("Sharing delivery tests must not call the network")
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)


def prepared(campaign, target_campaign, *, aliases=False):
    evidence = _evidence(campaign, target_campaign, families=(FAMILY, "complexa_beam"))
    context = deepcopy(evidence.task_context)
    context.update(context_efficiency_profile=GOAL_CONTEXT,
                   reference_profile=REFERENCE_ALIASES if aliases else FULL_REFS)
    execution = deepcopy(evidence.execution_realization)
    for value in execution["work_records"]["selection_by_family"].values():
        value["semantics"] = SEMANTICS
    context["context_sha256"] = digest({k: v for k, v in context.items() if k != "context_sha256"})
    return replace(evidence, task_context=context, execution_realization=execution)


def body_for(evidence, role):
    module = planner if role == "planner" else supervisor
    return json.loads(module.build_user_prompt(evidence, [], []))


def shared_work_records(body):
    return body["evidence"]["execution_realization"]["work_records"]


def add_offscreen_candidate_history(body):
    parent = body["task_context"]["input_rows"][0]["ref"]
    route = {
        "family": FAMILY, "root_family": "complexa_beam",
        "config": {"num_sequences": 8, "temperature": .125},
        "execution_scope": {"execution_parent_ref": deepcopy(parent),
                            "frozen_parent": {"path": "/fixture/input.pdb", "sha256": "d" * 64}},
        "launches": {"closed": 3}, "strict_rows": 7, "owned_su": 2,
        "native_gpu_h": .987654321, "canonical_evaluation_gpu_h": .123456789,
        "canonical_evaluation_incomplete": 1, "canonical_evaluation_failed_axes": {"binder_scRMSD": 2},
        "effective_configurations": [{"value": {"temperature": .125}, "records": 2}],
        "evaluation_conditions": [{"value": {"scoring_protocol_sha256": "c" * 64}, "records": 2}],
    }
    history = {
        "route_id": "off-top24-route", "status": "recorded", "row": route,
        "source": "EvidenceSummary.route_ledger",
        "meaning": "Requested setup history; absence is not proof of never tried.",
    }
    body["evidence"]["route_ledger"] = {
        "columns": list(route), "routes": {f"shown-{i}": list({**route, "owned_su": 5 + i}.values())
                                         for i in range(24)},
        "shown": 24, "total": 25,
    }
    body["candidates"] = [
        {"candidate_id": f"candidate-{i}", "method_family": FAMILY,
         "hypothesis_ids": [], "config_delta": deepcopy(route["config"]),
         "parent_result_id": parent["local_id"], "baseline_result_id": parent["local_id"],
         "intent_contract": {"execution_parent_ref": deepcopy(parent),
                             "frozen_parent": deepcopy(route["execution_scope"]["frozen_parent"])},
         "recorded_setup_history": deepcopy(history)}
        for i in range(2)
    ]
    return deepcopy(history), deepcopy(parent)


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_shared_packing_retains_parent_facts_exact_dependency_evidence_and_source_inventory(
        campaign, target_campaign, role):
    evidence = prepared(campaign, target_campaign)
    context = deepcopy(evidence.task_context)
    parent = context["input_rows"][0]
    observation = advisory("incomplete")
    observation["detail_ref"]["archive_id"] = context["archive_id"]
    parent["advisory"] = [observation]
    context["context_sha256"] = digest({k: v for k, v in context.items() if k != "context_sha256"})
    evidence = replace(evidence, task_context=context)
    body = body_for(evidence, role)
    # The dependency re-decision evidence block, built by the production enrich for this parent.
    body = dep.enrich(body, context, {"proposals": [{"missing": [{"ref": parent["ref"]}]}]}, max_refs=dep.MAX_REFS)
    bundle = body[dep.KEY]
    adapter, _ = campaign
    from trex.execution import campaign_runtime as runtime
    frozen = runtime.load_snapshot(adapter, context["snapshot_id"]).resolve(runtime.RecordRef(**parent["ref"]))
    before = deepcopy(body)
    request = packing.pack_request(body, "Fixture system", max_bytes=270000, role=role)
    wire = json.loads(request["payload"])
    restored = json.loads(request["validation_payload"])
    assert "decision_shared" in wire
    assert shared_work_records(restored) == shared_work_records(before)
    # (a) The block reaches the wire and the restored view exactly; its row names the exact frozen parent.
    assert wire[dep.KEY] == before[dep.KEY] and restored[dep.KEY] == before[dep.KEY]
    assert bundle["rows"][0]["ref"] == parent["ref"] and digest(frozen) == parent["ref"]["row_sha256"]
    assessed = dep.assess({"cards": [{"comparison_refs": [parent["ref"]]}]},
                          role="planner", context=context, payload=request["validation_payload"])
    assert assessed["proposals"][0]["eligible"]
    exposure = request["evidence_exposure"]
    assert exposure["inventory_valid"], exposure["invalid_locations"]
    assert exposure["effective_view_sha256"] == digest(restored)
    # (b) The inventory records the block's row as its exact contract projection of the frozen source.
    shown = next(item for item in exposure["records"] if item["ref"] == parent["ref"])
    projection, = [o for o in shown["occurrences"] if o["path"] == f"/{dep.KEY}/rows/0/facts"]
    assert projection["representation"] == "contract_projection"
    assert projection["projection_sha256"] == digest(bundle["rows"][0]["facts"])
    assert projection["source_context_sha256"] == context["context_sha256"] == bundle["source_context_sha256"]
    assert request["receipt"]["request_bytes"] == packing.request_bytes(request["system"], request["payload"])
    assert body == before


def test_candidate_history_outside_top24_survives_every_retention_stage(campaign, target_campaign):
    evidence = prepared(campaign, target_campaign)
    body = body_for(evidence, "supervisor")
    expected, parent = add_offscreen_candidate_history(body)
    original = deepcopy(body)
    out = packing._fresh(body, "Fixture system", "supervisor")
    for name, step in [("unreduced", lambda value: None), *packing.STEPS]:
        step(out)
        packing._recount_transmitted(out)
        shared, metadata = decision_sharing.present(out)
        restored = decision_sharing.expand(shared)
        for candidate in restored["candidates"]:
            assert candidate["recorded_setup_history"] == expected, name
            assert candidate["intent_contract"]["execution_parent_ref"] == parent, name
            assert candidate["config_delta"] == expected["row"]["config"], name
        assert "off-top24-route" not in restored["evidence"]["route_ledger"]["routes"], name
    assert body == original

@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_alias_transport_of_shared_refs_preserves_both_views(campaign, target_campaign, role):
    evidence = prepared(campaign, target_campaign, aliases=True)
    context = evidence.task_context
    body = body_for(evidence, role)
    expected, parent = add_offscreen_candidate_history(body)
    original = deepcopy(body)
    expected_public = deepcopy(expected)
    request = packing.pack_request(body, "Fixture system", max_bytes=270000, role=role)
    assert "decision_shared" in json.loads(request["payload"])
    encoded = AliasDialogue(context, role, call_id="sharing-fixture").encode(request)
    wire = json.loads(encoded["payload"])
    canonical = json.loads(encoded["validation_payload"])
    actual = json.loads(encoded["wire_validation_payload"])
    assert "decision_shared" in wire and "decision_shared" in actual
    for row in canonical["candidates"]:
        assert row["recorded_setup_history"] == expected_public
        assert row["intent_contract"]["execution_parent_ref"] == parent
    assert encoded["reference_transport"]["manifest"]["canonical_effective_view_sha256"] == digest(canonical)
    # Actual shared paths remain valid citations. Controller restoration must not
    # remove the wire representation used for response citation validation.
    response = {"evidence_refs": ["input:decision_shared.execution_semantics.s1"]}
    fixed, _, invalid = normalize_input_references(
        response, encoded["wire_validation_payload"], {"decision_shared", "input", "evidence"})
    assert not invalid
    assert fixed["evidence_refs"] == ["decision_shared.execution_semantics.s1"]
    restored_wire = decision_sharing.expand(actual)
    alias = AliasDialogue(context, role, call_id="unused").by_ref[digest(parent)]
    assert restored_wire["candidates"][0]["intent_contract"]["execution_parent_ref"] == alias
    assert body == original


def test_exact_sharing_counts_before_mandatory_byte_rejection(campaign, target_campaign):
    evidence = prepared(campaign, target_campaign)
    body = body_for(evidence, "planner")
    body["task_context"]["context_budget_kb"] = 10000
    for example in body["evidence"]["execution_realization"]["work_records"]["entries"]:
        if example["failure"] is not None:
            config = {"effective_config": {"large_recorded_fixture": "x" * 25000}}
            example["configuration"]["value"] = deepcopy(config)
            example["failure"]["execution"]["configuration"] = deepcopy(config)
    wire, metadata = decision_sharing.present(body)
    assert metadata
    before_bytes = packing.request_bytes("Fixture system", packing.encode(body))
    after_bytes = packing.request_bytes("Fixture system", packing.encode(wire))
    assert after_bytes < before_bytes - 30000
    ceiling = (before_bytes + after_bytes) // 2
    request = packing.pack_request(body, "Fixture system", max_bytes=ceiling, role="planner")
    restored = json.loads(request["validation_payload"])
    assert shared_work_records(restored) == shared_work_records(body)
    assert request["receipt"]["request_bytes"] <= ceiling


@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("aliases", [False, True])
def test_actual_provider_receives_shared_view_with_exact_execution_facts(
        campaign, target_campaign, monkeypatch, tmp_path, role, aliases):
    evidence = prepared(campaign, target_campaign, aliases=aliases)
    expected = deepcopy(evidence.execution_realization["work_records"])
    client = MagicMock()
    def respond(messages, **kwargs):
        shown = json.loads(messages[0]["content"])
        value = {"abstain": True, "confidence": .7, "rationale": "Offline presentation fixture"}
        if role == "planner":
            value = planner_reply(**value)
        else:
            value.update(candidate_decisions=[], actions=[],
                         mode_mixture={"exploit": 0, "rescue": 0, "explore": 1})
        if "reference_transport" in shown:
            value["reference_view_id"] = shown["reference_transport"]["reference_view_id"]
        return reply(value)
    client.chat.side_effect = respond
    monkeypatch.setenv("TREX_LLM_AUDIT_DIR", str(tmp_path / "shared-input"))
    module = planner if role == "planner" else supervisor
    monkeypatch.setattr(module, "create_client", lambda *args, **kwargs: client)
    output = (planner.call_planner(evidence, [], [], tick_id_int=2) if role == "planner"
              else supervisor.call_supervisor(evidence, [], []))
    assert output.valid, output.fail_reason
    assert client.chat.call_count == 1
    sent = json.loads(client.chat.call_args.args[0][0]["content"])
    assert "decision_shared" in sent
    restored = decision_sharing.expand(sent)
    assert shared_work_records(restored) == expected
    exposure = output.usage["evidence_exposure"]
    assert exposure["inventory_valid"], exposure["invalid_locations"]
    if aliases:
        assert exposure["reference_view_id"] == sent["reference_transport"]["reference_view_id"]
    assert packing.request_bytes(client.chat.call_args.kwargs["system"],
                                 client.chat.call_args.args[0][0]["content"]) <= 270000


@pytest.mark.parametrize("route_source", ["offscreen", "ledger"])
def test_shared_alias_input_restores_against_canonical_hash(campaign, target_campaign, route_source):
    evidence = prepared(campaign, target_campaign, aliases=True)
    context = evidence.task_context
    body = body_for(evidence, "supervisor")
    add_offscreen_candidate_history(body)
    if route_source == "ledger":
        ledger = body["evidence"]["route_ledger"]
        route_id = next(iter(ledger["routes"]))
        route = dict(zip(ledger["columns"], ledger["routes"][route_id]))
        for candidate in body["candidates"]:
            candidate["recorded_setup_history"].update(route_id=route_id, row=deepcopy(route))
    original = deepcopy(body)
    wire, metadata = decision_sharing.present(body)
    assert metadata["changed"]
    canonical = decision_sharing.expand(wire)
    request = {"payload": packing.encode(wire), "validation_payload": packing.encode(canonical),
               "wire_validation_payload": packing.encode(wire), "system": "Fixture without static split"}
    encoded = AliasDialogue(context, "supervisor", call_id="restore-sharing").encode(request)
    restored = restore_input(encoded["payload"], encoded["reference_transport"])
    assert json.loads(restored) == json.loads(encoded["validation_payload"])
    shown = json.loads(restored)
    assert shown["candidates"][0]["recorded_setup_history"]["row"]["canonical_evaluation_gpu_h"] == .123456789
    assert shown["candidates"][0]["recorded_setup_history"]["row"]["execution_scope"]["frozen_parent"]["sha256"] == "d" * 64
    # Keep the exact canonical-content guard: altered displayed facts must fail.
    tampered = json.loads(encoded["payload"])
    if route_source == "offscreen":
        row = next(iter(tampered["decision_shared"]["route_rows"].values()))["row"]
        row["native_gpu_h"] += 1
    else:
        ledger = tampered["evidence"]["route_ledger"]
        ledger["routes"][route_id][ledger["columns"].index("native_gpu_h")] += 1
    with pytest.raises(ValueError, match="reference_input_content_mismatch"):
        restore_input(json.dumps(tampered), encoded["reference_transport"])
    assert body == original
