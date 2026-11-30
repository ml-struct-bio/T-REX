"""Decision compression and closed-snapshot lookup; no model qualification claim."""
import copy
import json
import uuid
from dataclasses import replace
from functools import partial
from unittest.mock import MagicMock

import pytest

from trex import campaign_contract, planner, supervisor
from trex.decision_context import LIMITS
from trex.execution import campaign_runtime as runtime
from trex.identity import digest
from trex.evaluation_policy import record_binding
from trex.llm.base import LLMResponse
from trex.llm.lookup_dialogue import chat, ContextRequestError
from trex.schemas import ResultRecord
from trex.tests.fixtures.campaign_control import campaign, bridge, card, built


from trex.tests.fixtures.lookup_dialogue import reply, request, final_card  # noqa: F401


def test_actual_qwen_intent_and_observation_shape_errors_are_not_repaired(campaign):
    _, evidence = campaign
    proposed = card(evidence)
    proposed["explicit_intent"] = proposed.pop("intent")
    with pytest.raises(ValueError, match="Unexpected hypothesis fields:.*explicit_intent"):
        campaign_contract.validate_intent(proposed)
    proposed["intent"] = proposed.pop("explicit_intent")
    proposed["requested_observations"] = proposed["requested_observations"][0]
    with pytest.raises(ValueError, match="Explicit requested observations"):
        campaign_contract.validate_intent(proposed)
    proposed["requested_observations"] = [proposed["requested_observations"]]
    proposed["requested_observations"][0]["kind"] = "generator"
    with pytest.raises(ValueError, match="Unknown observation kind"):
        campaign_contract.validate_intent(proposed)


@pytest.mark.parametrize("damage", ["length", "max_tokens", "tool_call"])
def test_valid_json_cannot_hide_truncation_or_unrequested_tools(campaign, monkeypatch, damage):
    from trex.llm.base import ToolCall
    _, evidence = campaign
    response = reply(final_card(evidence))
    if damage == "tool_call":
        response.tool_calls = [ToolCall(id="unexpected", name="execute", arguments={})]
    else:
        response.stop_reason = damage
    client = MagicMock(); client.chat.return_value = response
    monkeypatch.setattr(planner, "create_client", lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert not out.valid and not out.cards
    assert out.usage["context_calls"][0]["raw_response"] == response.text
    assert out.usage["input_tokens"] == 10


def test_compression_preserves_exact_values_and_old_comparison_authority(campaign):
    adapter, evidence = campaign
    original = next(adapter.archive.iter_records(ResultRecord))
    for i in range(80):
        adapter.archive.append(replace(original, result_id=f"later_{i}", metrics={"pLDDT": 81.123456789+i/1000},
            bins={**original.bins, **record_binding(adapter.evaluation_policy), "native_long_log": "x"*10000, "strict_su_tm08_recent_count": 77,
                  "native_stage": "refolded", "native_outcome": "rejected", "bindcraft2_failed_filters": "interface_unsat"}))
    evidence = replace(evidence, task_context=runtime.project(adapter, evidence))
    full = campaign_contract.shared_context(evidence)
    compact = campaign_contract.prompt_context(evidence)
    assert len(full["input_rows"]) == 81 and len(compact["input_rows"]) == 16
    assert compact["input_row_coverage"]["total"] == 81
    assert all("native_long_log" not in row["bins"] for row in compact["input_rows"])
    assert "tm08" not in json.dumps(compact)
    shown = next(row for row in compact["input_rows"] if row["ref"]["local_id"] == "later_79")
    assert shown["metrics"]["pLDDT"] == 81.123456789+79/1000
    assert shown["bins"]["native_stage"] == "refolded"
    assert shown["bins"]["native_outcome"] == "rejected"
    assert shown["bins"]["bindcraft2_failed_filters"] == "interface_unsat"
    assert len(json.dumps(compact)) < len(json.dumps(full))/5
    # Compression must not disqualify the oldest exact parent from Build.
    _, candidate = built(evidence)
    assert candidate.parent_result_id == original.result_id
    assert json.loads(planner.build_user_prompt(evidence, [], []))["task_context"] == compact
    assert json.loads(supervisor.build_user_prompt(evidence, [], []))["task_context"] == compact


def test_change_summary_distinguishes_new_rows_from_executed_actions(campaign):
    adapter, evidence = campaign
    adapter.archive.append(evidence)
    original = next(adapter.archive.iter_records(ResultRecord))
    adapter.archive.append(replace(original, result_id="new"))
    later = runtime.project(adapter, replace(evidence, tick_id="next"))
    focus = later["decision_focus"]
    assert focus["previous_snapshot_id"] == evidence.task_context["snapshot_id"]
    assert focus["changes"]["added_count"] == 1 and focus["changes"]["changed_count"] == 0
    assert "qualified_slot_counts" not in focus["portfolio"]


def test_old_active_work_survives_many_completed_batches(campaign):
    from trex.decision_context import prompt_view
    _, evidence = campaign
    ctx = copy.deepcopy(evidence.task_context)
    names = ["old-pending"] + [f"complete-{i}" for i in range(1000)]
    ctx["evaluation_state"]["batches"] = {n: {"obligation_closed": n != "old-pending"} for n in names}
    ctx["evaluation_state"]["barrier"]["open_round_ids"] = ["old-round"]
    ctx["leases"] = {n: {"dispatch_state": "claimed" if n == "old-pending" else "closed"} for n in names}
    ctx["subjects"]["batches"] = [{"local_id": n} for n in names]
    ctx["subjects"]["rounds"] = [{"local_id": "old-round"}] + [{"local_id": n} for n in names[1:]]
    original = copy.deepcopy(ctx)
    view = prompt_view(ctx)
    assert ctx == original
    assert "old-pending" in view["leases"]["items"]
    assert "old-pending" in view["evaluation_state"]["batches"]["items"]
    assert view["subjects"]["batches"]["items"][0]["local_id"] == "old-pending"
    assert view["subjects"]["rounds"]["items"][0]["local_id"] == "old-round"
    assert view["leases"]["shown"] == 17 and view["leases"]["total"] == 1001
    view["leases"]["items"]["old-pending"]["dispatch_state"] = "changed"
    assert ctx == original


def test_compact_paired_group_preserves_comparison_and_retention(campaign):
    from trex.decision_context import prompt_view
    _, evidence = campaign
    ctx = copy.deepcopy(evidence.task_context)
    arm = {"lambda": .3, "solver_seed": 0, "native_status": "complete", "canonical_evaluation_status": "complete",
           "canonical_evaluation_metrics": {"pLDDT": 83.12345}, "scores": {"H_stab": 1.2},
           "actual_mutations": [{"position": 10, "from": "A", "to": "H"}],
           "retention_diagnostic": {"status": "tau_unfrozen", "expansion_authorized": False},
           "matched_lambda0_contrast": {"canonical_evaluation_delta": {"pLDDT": -2.12345}}}
    group = {"comparison_group_id": digest("group"), "arms": [arm],
             "pinned_baseline": {"H_stab": 1.0}, "pareto_diagnostic": {"epsilon": 0},
             "center": 10, "mask": [9,10,11], "normalization": "frozen"}
    ctx["paired_proton_groups"] = [group]
    view = prompt_view(ctx)["paired_proton_groups"]["items"][0]
    expected = copy.deepcopy(arm)
    expected["canonical_evaluation_status"] = expected.pop("canonical_evaluation_status")
    expected["canonical_evaluation_metrics"] = expected.pop("canonical_evaluation_metrics")
    contrast = expected["matched_lambda0_contrast"]
    contrast["canonical_evaluation_delta"] = contrast.pop("canonical_evaluation_delta")
    assert view["arms"][0] == expected
    for key in ("pinned_baseline", "pareto_diagnostic", "center", "mask", "normalization"):
        assert view[key] == group[key]


@pytest.mark.parametrize("damage", ["namespace", "hash", "kind", "path", "snapshot_bytes"])
def test_lookup_rejects_foreign_or_tampered_evidence(campaign, damage):
    adapter, evidence = campaign
    ctx = evidence.task_context
    ref = copy.deepcopy(ctx["input_rows"][0]["ref"])
    if damage == "namespace":
        ref["archive_id"] = str(uuid.uuid4())  # Same local ID must not join.
    elif damage == "hash":
        ref["row_sha256"] = digest("different revision")
    elif damage == "kind":
        ref["kind"] = "candidate"
    elif damage == "path":
        ref["local_id"] = "../../secret"
    else:
        path = adapter.archive.root / "evidence_snapshots" / f"{ctx['snapshot_id']}.json"
        data = json.loads(path.read_text()); data["entries"][1]["row"]["metrics"]["pLDDT"] = 99
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        runtime.resolve_context_refs(adapter, ctx, [ref])


def test_real_planner_path_expands_then_builds_without_fabricated_metric_gain(campaign, monkeypatch, tmp_path):
    adapter, evidence = campaign
    monkeypatch.setenv("TREX_LLM_AUDIT_DIR", str(tmp_path / "inputs"))
    client = MagicMock()
    client.chat.side_effect = [reply(request(evidence)), reply(final_card(evidence))]
    factory = MagicMock(return_value=client)
    monkeypatch.setattr(planner, "create_client", factory)
    out = planner.call_planner(evidence, [], [], tick_id_int=1,
        available_families=["proteinmpnn_redesign"],
        context_resolver=partial(runtime.resolve_context_refs, adapter, evidence.task_context))
    assert out.valid and len(out.cards) == 1 and not hasattr(out.cards[0], "predicted_metric_changes")
    assert campaign_contract.build_candidates(out.cards, evidence)[0].parent_result_id == "r"
    assert client.chat.call_count == 2 and factory.call_args.kwargs["max_retries"] == 0
    assert out.usage["input_tokens"] == 20 and out.usage["cost_usd"] is None
    calls = out.usage["context_calls"]
    second = json.loads(client.chat.call_args_list[1].args[0][0]["content"])
    assert second["context_expansions"][0]["ref"] == request(evidence)["needs_context_refs"][0]
    assert len(calls) == 2 and calls[0]["raw_response"] and calls[0]["expanded_sha256"]
    from pathlib import Path
    assert all(Path(c["input_artifact"]["path"]).is_file() for c in calls)


def test_supervisor_expands_before_action_validation(campaign, monkeypatch):
    adapter, evidence = campaign
    client = MagicMock()
    final = {"abstain": True, "confidence": .7, "mode_mixture": {"exploit": 0, "rescue": 0, "explore": 1},
             "candidate_decisions": [], "actions": [], "rationale": "Missing qualified observation"}
    client.chat.side_effect = [reply(request(evidence)), reply(final)]
    monkeypatch.setattr(supervisor, "create_client", lambda *a, **kw: client)
    out = supervisor.call_supervisor(evidence, [], [],
        context_resolver=partial(runtime.resolve_context_refs, adapter, evidence.task_context))
    assert out.valid and out.abstain and out.actions == [] and client.chat.call_count == 2


def test_exact_typed_citation_survives_planner_build(campaign, monkeypatch):
    from trex.identity import RecordRef
    _, evidence = campaign
    final = final_card(evidence)
    exact = evidence.task_context["input_rows"][0]["ref"]
    final["cards"][0]["evidence_refs"] = [exact]
    client = MagicMock(); client.chat.return_value = reply(final)
    monkeypatch.setattr(planner, "create_client", lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert out.valid, out.fail_reason
    assert out.cards[0].evidence_refs == [RecordRef(**exact).key]
    assert out.usage["evidence_reference_repairs"][0]["kind"] == "verified_typed_citation"
    assert campaign_contract.build_candidates(out.cards, evidence)[0].parent_result_id == exact["local_id"]


@pytest.mark.parametrize("damage", ["archive_id", "row_sha256", "kind"])
def test_typed_citation_cannot_rebind_same_local_id(campaign, monkeypatch, damage):
    _, evidence = campaign
    final = final_card(evidence)
    exact = copy.deepcopy(evidence.task_context["input_rows"][0]["ref"])
    exact[damage] = {"archive_id": str(uuid.uuid4()), "row_sha256": digest("other"), "kind": "candidate"}[damage]
    final["cards"][0]["evidence_refs"] = [exact]
    client = MagicMock(); client.chat.return_value = reply(final)
    monkeypatch.setattr(planner, "create_client", lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert not out.valid and not out.cards
    assert "unresolved_typed_evidence_ref" in out.fail_reason
    assert client.chat.call_count == 1


@pytest.mark.parametrize("failure", ["repeat", "mixed", "stale", "too_many", "no_resolver", "unknown_model", "bytes"])
def test_context_errors_never_authorize_actions_or_retry_unbounded(campaign, monkeypatch, failure):
    adapter, evidence = campaign
    req = request(evidence)
    if failure == "mixed": req["cards"] = [card(evidence)]
    if failure == "stale": req["snapshot_id"] = digest("other")
    if failure == "too_many": req["needs_context_refs"] *= 5
    client = MagicMock(); response = reply(req)
    if failure == "unknown_model": response.usage["resolved_model_status"] = "unknown"
    client.chat.return_value = response
    monkeypatch.setattr(planner, "create_client", lambda *a, **kw: client)
    resolver = partial(runtime.resolve_context_refs, adapter, evidence.task_context)
    if failure == "bytes": monkeypatch.setitem(LIMITS, "max_expanded_bytes", 1)
    out = planner.call_planner(evidence, [], [], tick_id_int=1,
        context_resolver=None if failure == "no_resolver" else resolver)
    assert not out.valid and out.cards == []
    assert client.chat.call_count == (2 if failure == "repeat" else 1)
    assert len(out.usage["context_calls"]) == client.chat.call_count


def test_lookups_share_original_timeout_and_transport_budget(campaign, monkeypatch):
    from trex.llm import lookup_dialogue
    from trex.execution.provider_budget import ProviderBudget
    adapter, evidence = campaign
    budget = ProviderBudget(adapter.archive.root)
    budget.initialize({"max_attempts": 1, "max_output_tokens_per_call": 16384, "max_prompt_bytes": 200000})
    def bounded_chat(messages, **kwargs):
        token = budget.reserve(prompt=json.dumps(messages), max_output_tokens=kwargs["max_tokens"])
        result = reply(request(evidence))
        budget.finish(token, usage=result.usage)
        return result
    client = MagicMock(); client.chat.side_effect = bounded_chat
    with pytest.raises(ContextRequestError, match="ceiling") as exc:
        chat(evidence=evidence, user_payload=planner.build_user_prompt(evidence, [], []),
            system_prompt=planner.planner_system_prompt(), cfg=planner.PlannerCallConfig(),
            create_client=lambda *a, **kw: client, parse_json=planner._extract_json,
            resolver=partial(runtime.resolve_context_refs, adapter, evidence.task_context))
    assert len(exc.value.usage["context_calls"]) == 1 and budget.exhausted()
    times = iter([0., 0., 0., 11.])
    monkeypatch.setattr(lookup_dialogue.time, "monotonic", lambda: next(times))
    client = MagicMock(); client.chat.return_value = reply(request(evidence))
    with pytest.raises(ContextRequestError, match="time budget"):
        chat(evidence=evidence, user_payload=planner.build_user_prompt(evidence, [], []),
            system_prompt=planner.planner_system_prompt(), cfg=planner.PlannerCallConfig(timeout_s=10),
            create_client=lambda *a, **kw: client, parse_json=planner._extract_json,
            resolver=partial(runtime.resolve_context_refs, adapter, evidence.task_context))
    assert client.chat.call_count == 1


#: The declared `recomputed=True` KEEP rows are presentation receipts -- the
#: presentation hashes and the shown/total counters. Packing must restate them for what
#: actually went out, so they are exactly the fields that may differ between the original
#: and the sent context when only `evidence` was reduced. Every other value must be equal.
def _values_unchanged(sent, original):
    from trex.llm import retention_policy as rp
    receipts = {r.path.split(".", 1)[1] for r in rp.POLICY
                if r.disposition == rp.KEEP and r.recomputed and r.path.startswith("task_context.")}
    strip = lambda ctx: {k: v for k, v in ctx.items() if k not in receipts}
    assert strip(sent) == strip(original), "packing altered a value, not only a receipt"
    for key in receipts & set(sent) & set(original):
        if isinstance(sent[key], dict) and isinstance(original[key], dict):
            # the counters may be restated, but nothing else inside them may move
            counters = {"shown", "omitted", "protected_shown", "protected_omitted",
                        "transmitted", "counts_describe", "packed", "stub_form", "selection_receipt"}
            assert {k: v for k, v in sent[key].items() if k not in counters} ==\
                   {k: v for k, v in original[key].items() if k not in counters}, key
    return True


@pytest.mark.parametrize('provider_failure', [False, True])
def test_packed_role_call_retains_original_and_sent_audit(campaign, monkeypatch, tmp_path, provider_failure):
    from pathlib import Path
    _, evidence = campaign
    monkeypatch.setenv('TREX_LLM_AUDIT_DIR', str(tmp_path/'inputs'))
    body = json.loads(planner.build_user_prompt(evidence, [], []))
    original_context = copy.deepcopy(body['task_context'])
    # The Planner's view leaves out the Supervisor's decision_instruction and action
    # schema (the entries its own prompt cites stay); that is the role's view, not a packing change.
    from trex.llm.context_packing import PLANNER_ACTION_SCHEMA
    original_context.pop('decision_instruction')
    original_context['action_schema'] = {k: v for k, v in original_context['action_schema'].items()
                                         if k in PLANNER_ACTION_SCHEMA}
    body['evidence']['recent_ticks_history'] = {'items': ['historical prose '*20000]*16,
                                              'shown': 16, 'total': 300}
    client = MagicMock()
    if provider_failure:
        client.chat.side_effect = RuntimeError('fixture transport failure')
    else:
        client.chat.return_value = reply(final_card(evidence))
    args = dict(evidence=evidence, user_payload=json.dumps(body),
        system_prompt=planner.planner_system_prompt(), cfg=planner.PlannerCallConfig(),
        create_client=lambda *a, **kw: client, parse_json=planner._extract_json)
    if provider_failure:
        with pytest.raises(ContextRequestError, match='fixture transport failure') as caught:
            chat(**args)
        usage = caught.value.usage
    else:
        response, sent_payload = chat(**args)
        usage = response.usage
        assert _values_unchanged(json.loads(sent_payload)['task_context'], original_context)
    assert client.chat.call_count == 1
    assert usage['context_packing']['changed']
    original = json.loads(Path(usage['unpacked_input_artifact']['path']).read_text())
    sent = json.loads(Path(usage['input_artifact']['path']).read_text())
    assert len(original['messages'][0]['content']) > len(sent['messages'][0]['content'])
    sent_body = json.loads(sent['messages'][0]['content'])
    assert _values_unchanged(sent_body['task_context'], original_context)
    assert sent_body['evidence']['recent_ticks_history']['total'] == 300


def test_mandatory_overflow_stops_before_provider(campaign, monkeypatch, tmp_path):
    _, evidence = campaign
    monkeypatch.setenv('TREX_LLM_AUDIT_DIR', str(tmp_path/'inputs'))
    body = json.loads(planner.build_user_prompt(evidence, [], []))
    body['task_context']['mandatory_blob'] = 'x'*200000
    factory = MagicMock()
    with pytest.raises(ContextRequestError, match='Mandatory context'):
        chat(evidence=evidence,user_payload=json.dumps(body),system_prompt=planner.planner_system_prompt(),
             cfg=planner.PlannerCallConfig(),create_client=factory,parse_json=planner._extract_json)
    factory.assert_not_called()


def test_project_puts_each_designs_advisory_results_on_its_row(campaign):
    """Per-design advisory results ride on the design's own input row."""
    adapter, evidence = campaign
    plain = runtime.project(adapter, evidence)
    local_id = plain["input_rows"][0]["ref"]["local_id"]
    assert all("advisory" not in row for row in plain["input_rows"])
    result = [{"kind": "complex_prediction", "protocol_id": "fixture_R", "status": "complete", "pose_support": "support"}]
    context = runtime.project(adapter, evidence, advisory_rows={local_id: result, "not_a_row": result})
    rows = {row["ref"]["local_id"]: row for row in context["input_rows"]}
    assert rows[local_id]["advisory"] == result
    assert sum("advisory" in row for row in rows.values()) == 1


def test_serving_tokenizer_overflow_repacks_once_and_records_it(campaign, monkeypatch):
    """A context-window refusal before generation re-packs once to the reported room."""
    from trex.llm.context_guard import ContextWindowError
    _, evidence = campaign
    sent = []

    class Client:
        def chat(self, messages, *, system=None, **_):
            sent.append(len(system.encode()) + len(messages[0]["content"].encode()))
            if len(sent) == 1:
                raise ContextWindowError({"input_tokens": 1000, "reserved_output_tokens": 1000,
                                          "max_model_len": 1900, "safety_margin_tokens": 0,
                                          "source": "serving_tokenizer"})
            return reply(final_card(evidence))
    monkeypatch.setattr(planner, "create_client", lambda *a, **kw: Client())
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert out.valid and len(sent) == 2
    (repack,) = out.usage["context_repacks"]
    assert repack["reason"] == "serving_tokenizer_context_window"
    assert repack["repack_max_request_bytes"] == int(repack["sent_request_bytes"] * 0.9 * 0.95)
    assert sent[1] <= repack["repack_max_request_bytes"] < sent[0]


def test_a_second_overflow_after_the_repack_fails_the_call(campaign, monkeypatch):
    from trex.llm.context_guard import ContextWindowError
    _, evidence = campaign

    class Client:
        def chat(self, messages, **_):
            raise ContextWindowError({"input_tokens": 10 ** 6, "reserved_output_tokens": 1000,
                                      "max_model_len": 2000, "safety_margin_tokens": 0,
                                      "source": "serving_tokenizer"})
    monkeypatch.setattr(planner, "create_client", lambda *a, **kw: Client())
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert not out.valid and not out.cards


def test_structure_summary_lookup_round_trip(campaign, monkeypatch, tmp_path):
    """The model asks for the controller's structure summary of a result row, then decides."""
    adapter, evidence = campaign
    monkeypatch.setenv("TREX_LLM_AUDIT_DIR", str(tmp_path / "inputs"))
    import trex.structure_summary as structure_summary
    seen = []

    def summarize(row):
        seen.append(row)
        return {"profile": structure_summary.PROFILE, "pae": {"binder_to_target_A": {"median": 9.5}}}
    monkeypatch.setattr(structure_summary, "summarize", summarize)
    ref = evidence.task_context["input_rows"][0]["ref"]
    ask = {"snapshot_id": evidence.task_context["snapshot_id"], "needs_structure_summaries": [ref],
           "rationale": "Check whether the confident interface is real"}
    client = MagicMock()
    client.chat.side_effect = [reply(ask), reply(final_card(evidence))]
    monkeypatch.setattr(planner, "create_client", MagicMock(return_value=client))
    out = planner.call_planner(evidence, [], [], tick_id_int=1, available_families=["proteinmpnn_redesign"],
        context_resolver=partial(runtime.resolve_context_refs, adapter, evidence.task_context))
    assert out.valid and client.chat.call_count == 2 and len(seen) == 1
    second = json.loads(client.chat.call_args_list[1].args[0][0]["content"])
    (entry,) = second["context_structure_summaries"]
    assert entry["ref"] == ref and entry["structure_summary"]["pae"]["binder_to_target_A"]["median"] == 9.5
    assert out.usage["context_calls"][0]["lookup_kind"] == "needs_structure_summaries"


def test_structure_summary_lookup_refuses_non_result_refs(campaign, monkeypatch):
    adapter, evidence = campaign
    ref = evidence.task_context["summary_ref"]  # an evidence ref, not a result row
    ask = {"snapshot_id": evidence.task_context["snapshot_id"], "needs_structure_summaries": [ref],
           "rationale": "x"}
    client = MagicMock()
    client.chat.side_effect = [reply(ask), reply(final_card(evidence))]
    monkeypatch.setattr(planner, "create_client", MagicMock(return_value=client))
    out = planner.call_planner(evidence, [], [], tick_id_int=1, available_families=["proteinmpnn_redesign"],
        context_resolver=partial(runtime.resolve_context_refs, adapter, evidence.task_context))
    # this fixture's profile does not recover from model-correctable lookup errors (as for every kind)
    assert not out.valid and "needs an exact result ref" in out.fail_reason
