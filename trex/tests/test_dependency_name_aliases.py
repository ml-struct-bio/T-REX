"""Presentation aliases cannot hide already supplied decision dependencies."""
from copy import deepcopy
import json

import pytest

from trex import decision_dependencies as dep
from trex.identity import digest
pass
from trex.tests.fixtures.campaign_control import campaign, bridge
from trex.tests.fixtures.parent_advisory_dialogue import prepared, role_call
from trex.tests.fixtures.parent_advisory_retention import source_context, decision
from trex.tests.fixtures.target_neutral_campaign import target_campaign


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_actual_role_uses_public_advisory_facts_without_an_unnecessary_second_call(
        campaign, target_campaign, monkeypatch, role):
    evidence = prepared(campaign, target_campaign, "incomplete")
    original = deepcopy(evidence.task_context)
    output, client = role_call(role, evidence, monkeypatch, redecide=False)
    assert output.valid, output.fail_reason
    assert client.chat.call_count == 1
    assert all(row["eligible"] for row in output.usage["decision_dependencies"]["proposals"])
    sent = json.loads(client.chat.call_args.args[0][0]["content"])
    assert sent["task_context"]["input_rows"][0]["advisory"][0]["kind"] == "complex_prediction"
    assert evidence.task_context == original


@pytest.mark.parametrize("status", ["complete", "pending", "failed", "incomplete"])
def test_raw_and_public_inline_facts_have_identical_coverage_and_original_wire_hash(status):
    context, row = source_context(status)
    row["requested_interpretation"] = {"meaning": "Inspect the canonical L row before another observation."}
    body = {"task_context": deepcopy(context)}
    before = deepcopy(body)
    for value in (body, deepcopy(body)):
        assessment = dep.assess(decision(row), role="planner", context=context, payload=json.dumps(value))
        assert assessment["proposals"][0]["eligible"]
        assert assessment["effective_view_sha256"] == digest(value)
    assert body == before


def test_raw_lookup_hash_is_checked_before_alias_normalization():
    context, row = source_context("incomplete")
    original_row = {key: deepcopy(value) for key, value in row.items() if key != "ref"}
    exact = {**row["ref"], "row_sha256": digest(original_row)}
    context["input_rows"] = [{**deepcopy(row), "ref": exact}]
    proposal = decision({"ref": exact})
    body = {"task_context": {"snapshot_id": context["snapshot_id"]},
            "context_expansions": [{"ref": exact, "row": original_row}]}
    before = deepcopy(body)
    valid = dep.assess(proposal, role="planner", context=context, payload=json.dumps(body))
    assert valid["proposals"][0]["eligible"]
    assert valid["effective_view_sha256"] == digest(body)
    tampered = deepcopy(body)
    tampered["context_expansions"][0]["row"] = {**deepcopy(original_row), "requested_interpretation": {"meaning": "Tampered interpretation"}}
    assert digest(tampered["context_expansions"][0]["row"]) != exact["row_sha256"]
    invalid = dep.assess(proposal, role="planner", context=context, payload=json.dumps(tampered))
    assert not invalid["proposals"][0]["eligible"]
    assert body == before


def test_public_global_advisory_alternative_is_used_without_changing_exact_refs():
    context, row = source_context("failed")
    shown = deepcopy(row)
    advisory = shown.pop("advisory")
    body = deepcopy({"task_context": {"input_rows": [shown],
                       "advisory_observations": {"items": advisory}}})
    original = deepcopy(body)
    result = dep.assess(decision(row), role="planner", context=context, payload=json.dumps(body))
    assert result["proposals"][0]["eligible"]
    assert body == original


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_actual_resolver_pack_and_dependency_check_use_exact_raw_result(campaign, role):
    from types import SimpleNamespace
    from trex import planner, supervisor
    from trex.execution import campaign_runtime as runtime
    from trex.llm.context_packing import pack_request
    from dataclasses import replace
    from trex.schemas import ResultRecord
    adapter, evidence = campaign
    original_result = next(adapter.archive.iter_records(ResultRecord))
    adapter.archive.append(replace(original_result, result_id="lookup_alias_result",
        bins={**original_result.bins, "observation_profile": "canonical_af2_binder_aligned"}))
    evidence = replace(evidence, task_context=runtime.project(adapter, evidence, slots=2))
    source_context = evidence.task_context
    ref = next(row["ref"] for row in source_context["input_rows"]
               if row["ref"]["local_id"] == "lookup_alias_result")
    sources = runtime.resolve_context_refs(adapter, source_context, [ref])
    original = deepcopy(sources)
    context = deepcopy(source_context)
    context["input_rows"] = [{"ref": ref, "metrics": sources[0]["row"]["metrics"],
                               "bins": sources[0]["row"]["bins"]}]
    context.pop("parent_history_coverage", None)
    module = planner if role == "planner" else supervisor
    body = json.loads(module.build_user_prompt(evidence, [], []))
    body["task_context"]["input_rows"] = []
    body["task_context"].pop("input_row_index", None)
    body["context_expansions"] = sources
    request = pack_request(body, "Fixture system", max_bytes=270000, role=role)
    displayed = json.loads(request["validation_payload"])
    shown = displayed["context_expansions"][0]
    assert shown["ref"] == ref and digest(shown["row"]) == ref["row_sha256"]
    assert shown["row_projection"]["source_row_sha256"] == ref["row_sha256"]
    candidates = [SimpleNamespace(candidate_id="c", intent_contract={"comparison_refs": [ref]})]
    proposal = (decision({"ref": ref}) if role == "planner" else {
        "candidate_decisions": [{"candidate_id": "c"}],
        "actions": [{"action": "continue", "subject_ref": {"kind": "candidate", "local_id": "c"}}]})
    kwargs = dict(role=role, context=context, payload=request["validation_payload"], candidates=candidates)
    # An unchanged exact raw row is verifiable from the transmitted input itself.
    assert all(row["eligible"] for row in dep.assess(proposal, **kwargs)["proposals"])
    assessed = dep.assess(proposal, source_expansions=sources, **kwargs)
    assert all(row["eligible"] for row in assessed["proposals"])
    assert assessed["effective_view_sha256"] == digest(displayed)
    for damage in ("raw_content", "ref_hash", "display_marker", "supplemental_copy"):
        changed, changed_sources = deepcopy(displayed), deepcopy(sources)
        if damage == "raw_content":
            changed["context_expansions"][0]["row"]["metrics"]["pLDDT"] = 0.0
        elif damage == "ref_hash":
            changed["context_expansions"][0]["ref"]["row_sha256"] = "f" * 64
        elif damage == "display_marker":
            changed["context_expansions"][0]["row_projection"]["source_row_sha256"] = "f" * 64
        else:
            changed_sources[0]["row"]["metrics"]["pLDDT"] = 0.0
        assessment = dep.assess(proposal, role=role, context=context, payload=json.dumps(changed),
                                candidates=candidates, source_expansions=changed_sources)
        assert assessment["effective_view_sha256"] == digest(changed)
        if damage in {"raw_content", "ref_hash"}:
            assert not all(row["eligible"] for row in assessment["proposals"]), damage
        else:
            # Exact raw facts need neither a projection marker nor an auxiliary copy.
            entry = changed["context_expansions"][0]
            assert digest(entry["row"]) == entry["ref"]["row_sha256"]
            assert all(row["eligible"] for row in assessment["proposals"]), damage
    assert sources == original
