"""Only observed, unambiguous prompt paths can recover shortened citations."""
import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from trex.evidence_refs import normalize_input_references


def test_observed_pxdesign_three_field_object_never_infers_row_hash():
    from trex.identity import RecordRef, digest
    ref = RecordRef("25cbd5ec-68c5-4ab3-9cfa-674459785b11", "evidence", "tick001", digest("row"))
    payload = json.dumps({"task_context": {"profile": "target_frame_campaign", "detail_refs": [ref.to_dict()]}})
    partial = {k: v for k, v in ref.to_dict().items() if k != "row_sha256"}
    raw = {"evidence_refs": [json.dumps(partial)]}
    fixed, repairs, invalid = normalize_input_references(raw, payload, {ref.key})
    assert invalid == ["malformed_typed_evidence_ref"] and not repairs
    assert fixed == raw
    fixed, repairs, invalid = normalize_input_references({"evidence_refs": [ref.key]}, payload, {ref.key})
    assert fixed["evidence_refs"] == [ref.key] and not repairs and not invalid


def test_unquoted_namespace_only_recovers_exact_supplied_ref():
    from trex.identity import RecordRef, digest
    ref = RecordRef("136ad7bf-b834-4d9d-bae0-fcd48c556cf6", "evidence", "tick001", digest("row"))
    payload = {"task_context": {"profile": "target_frame_campaign", "detail_refs": [ref.to_dict()]}}
    alias = f"[{ref.archive_id},{ref.kind},{ref.local_id}]"
    raw = {"evidence_refs": [alias]}
    fixed, repairs, invalid = normalize_input_references(raw, json.dumps(payload), {ref.key})
    assert fixed["evidence_refs"] == [ref.key] and not invalid
    assert repairs[0]["kind"] == "verified_unquoted_namespaced_citation"
    assert raw["evidence_refs"] == [alias]
    for wrong in (alias.replace("tick001", "tick002"), alias.replace("evidence", "result")):
        fixed, repairs, _ = normalize_input_references({"evidence_refs": [wrong]}, json.dumps(payload), {ref.key})
        assert fixed["evidence_refs"] == [wrong] and not repairs
    fixed, repairs, _ = normalize_input_references({"reason_refs": [alias]}, json.dumps(payload), {ref.key})
    assert fixed["reason_refs"] == [alias] and not repairs


def test_compact_route_list_requires_real_index_not_family_selector():
    payload = {"evidence": {"route_values": {"items": [{"route_id": "family::rfdiffusion3"}]}}}
    invented = "evidence.route_values.items[family::rfdiffusion3]"
    _, repairs, invalid = normalize_input_references(
        {"evidence_refs": [invented]}, json.dumps(payload), {"evidence"})
    assert invalid == [invented] and not repairs
    for existing in ("evidence.route_values.items", "evidence.route_values.items[0]"):
        _, repairs, invalid = normalize_input_references(
            {"evidence_refs": [existing]}, json.dumps(payload), {"evidence"})
        assert not invalid and not repairs
from trex.llm.base import LLMResponse
from trex.planner import evidence_tldr, build_evidence_for_prompt
from trex.supervisor import call_supervisor
from trex.tests.fixtures.campaign_evidence import case_stalled
from trex.tests.fixtures.campaign_control import bridge, campaign  # noqa: F401 - fixture graph
from trex.tests.fixtures.supervisor_duplicate_priority import _dec, _hyp_and_cand


@pytest.mark.parametrize("ref", ["cost_admission", "cost_admission.high_cost_caps"])
def test_unique_existing_suffix_recovers_without_changing_original(ref):
    raw = {"candidate_decisions": [{"evidence_refs": [ref]}]}
    payload = {"selector_context": {"cost_admission": {"high_cost_caps": {"complexa_beam": 2}}}}
    fixed, repairs, invalid = normalize_input_references(raw, json.dumps(payload), {"selector_context"})
    assert not invalid
    assert fixed["candidate_decisions"][0]["evidence_refs"] == ["selector_context." + ref]
    assert raw["candidate_decisions"][0]["evidence_refs"] == [ref]
    assert repairs == [{"from": ref, "to": "selector_context." + ref}]


@pytest.mark.parametrize("tamper", [None, "archive_id", "row_sha256", "kind"])
def test_serialized_typed_ref_requires_exact_supplied_identity(tamper):
    from trex.identity import RecordRef, digest
    ref = {"archive_id": "9e7d6638-9eb7-42dc-b839-bf726fc508f1", "kind": "evidence", "local_id": "r1", "row_sha256": digest("row")}
    payload = {"task_context": {"profile": "target_frame_campaign", "detail_refs": [ref]}}
    changed = dict(ref)
    if tamper:
        changed[tamper] = {"row_sha256": digest("foreign"), "archive_id": "9e7d6638-9eb7-42dc-b839-bf726fc508f2", "kind": "candidate"}[tamper]
    raw_ref = json.dumps(changed)
    raw = {"evidence_refs": [raw_ref], "reason_refs": [raw_ref]}
    fixed, repairs, invalid = normalize_input_references(raw, json.dumps(payload), {RecordRef(**ref).key})
    assert fixed["reason_refs"] == [raw_ref]
    assert raw["evidence_refs"] == [raw_ref]
    if tamper:
        assert invalid and not repairs
    else:
        assert not invalid and fixed["evidence_refs"] == [RecordRef(**ref).key]
        assert repairs[0]["kind"] == "verified_json_typed_citation"


@pytest.mark.parametrize("ref", ["cost_admission.missing", "selector_context.cost_admission.missing"])
def test_nonexistent_path_cannot_pass_by_known_namespace(ref):
    payload = {"selector_context": {"cost_admission": {"high_cost_caps": {}}}}
    fixed, repairs, invalid = normalize_input_references({"evidence_refs": [ref]}, json.dumps(payload), {"selector_context"})
    assert invalid == [ref] and repairs == []
    assert fixed["evidence_refs"] == [ref]


def test_ambiguous_suffix_is_not_guessed():
    payload = {"evidence": {"x": {"amount": 1}, "y": {"amount": 2}}}
    _, repairs, invalid = normalize_input_references({"evidence_refs": ["amount"]}, json.dumps(payload), {"evidence"})
    assert invalid == ["amount"] and not repairs


@pytest.mark.parametrize("exists", [True, False])
def test_evidence_summary_prefix_never_borrows_another_input_root(exists):
    ref = "EvidenceSummary.objective_summary"
    payload = {"evidence": {"objective_summary": {}} if exists else {},
               "selector_context": {"EvidenceSummary": {"objective_summary": {}}}}
    raw = {"evidence_refs": [ref]}
    fixed, repairs, invalid = normalize_input_references(
        raw, json.dumps(payload), {"evidence", "selector_context", "EvidenceSummary"})
    assert raw["evidence_refs"] == [ref]
    if exists:
        assert not invalid
        assert fixed["evidence_refs"] == ["evidence.objective_summary"]
        assert repairs == [{"from": ref, "to": "evidence.objective_summary"}]
    else:
        assert invalid == [ref] and not repairs


def test_unrelated_path_is_not_invented_and_unknown_id_stays_invalid():
    _, repairs, invalid = normalize_input_references(
        {"cards": [{"evidence_refs": ["result_fake"], "predicted_metric_changes": [{"baseline_refs": ["made_up"]}]}]},
        json.dumps({"evidence": {"execution_realization": {"by_family": {}}}}), {"execution_realization"},
    )
    assert set(invalid) == {"result_fake", "made_up"} and not repairs


@pytest.mark.parametrize("exists", [True, False])
def test_supervisor_call_recovers_only_input_backed_path(monkeypatch, exists, campaign):
    h, c = _hyp_and_cand("c1")
    _, ev = case_stalled()
    ev = replace(ev, target_id=campaign[1].target_id, task_context=campaign[1].task_context)
    ref = "decision_focus.resources.total_GPU_h"
    from trex import supervisor as supervisor_module
    original_prompt = supervisor_module.build_user_prompt
    prepared_total = campaign[1].task_context["decision_focus"]["resources"]["total_GPU_h"]
    def visible(*args, **kwargs):
        body = json.loads(original_prompt(*args, **kwargs))
        assert body["task_context"]["decision_focus"]["resources"]["total_GPU_h"] == prepared_total
        if not exists:
            body["task_context"]["decision_focus"]["resources"].pop("total_GPU_h")
        return json.dumps(body)
    monkeypatch.setattr(supervisor_module, "build_user_prompt", visible)
    raw = json.dumps({"abstain": False, "confidence": 0.7, "rationale": "r",
                      "mode_mixture": {"exploit": 1.0, "rescue": 0.0, "explore": 0.0},
                      "candidate_decisions": [{**_dec("c1", "exploit", 1), "evidence_refs": [ref]}], "actions": []})
    client = Mock()
    client.chat.return_value = LLMResponse(text=raw, usage={})
    monkeypatch.setattr("trex.supervisor.create_client", lambda *a, **k: client)
    output = call_supervisor(ev, [h], [c])
    assert output.valid is exists
    assert output.raw_text == raw
    if exists:
        assert output.candidate_decisions[0].evidence_refs == ["task_context." + ref]
        assert not output.usage.get("decision_citation_rejections")
    else:
        assert output.fail_reason == "schema_fail:no_valid_candidate_decisions:no_resolvable_evidence_refs"
        [rejected] = output.usage["decision_citation_rejections"]
        assert rejected["reasons"] == [{"ref": ref, "code": "unresolved_input_path"}]


@pytest.mark.parametrize("n", [1, 2, None])
def test_small_or_unknown_sample_concentration_is_not_called_collapse(n, monkeypatch):
    # Donor TL;DR/view: explicit task_portfolio opt-in.
    monkeypatch.setenv("TREX_POLICY_MODE", "task_portfolio")
    _, ev = case_stalled()
    ev = replace(ev, top_bin_share=1.0, top_bin_sample_count=n,
                 strict_su_top_bin_share=None)
    text = evidence_tldr(ev)
    assert f"n={n if n is not None else 'unknown'} binned records" in text
    assert "COLLAPSE>=0.5" not in text
    assert "cannot establish collapse" in text
    view = build_evidence_for_prompt(ev)
    assert view["structure_clustered_records_last60_records"] == n
