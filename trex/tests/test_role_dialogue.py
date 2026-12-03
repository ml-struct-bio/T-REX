"""Decision compression and bounded role calls; no model qualification claim."""
import copy
import json
import uuid
from dataclasses import replace
from unittest.mock import MagicMock

import pytest

from trex import campaign_contract, planner, supervisor
from trex.execution import campaign_runtime as runtime
from trex.identity import digest
from trex.evaluation_policy import record_binding
from trex.llm.base import LLMResponse
from trex.llm.role_dialogue import chat, ContextRequestError
from trex.schemas import ResultRecord
from trex.tests.fixtures.campaign_control import campaign, bridge, card, built


from trex.tests.fixtures.role_dialogue import reply, final_card  # noqa: F401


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


def test_real_planner_path_builds_without_fabricated_metric_gain(campaign, monkeypatch, tmp_path):
    adapter, evidence = campaign
    monkeypatch.setenv("TREX_LLM_AUDIT_DIR", str(tmp_path / "inputs"))
    client = MagicMock()
    client.chat.side_effect = [reply(final_card(evidence))]
    factory = MagicMock(return_value=client)
    monkeypatch.setattr(planner, "create_client", factory)
    out = planner.call_planner(evidence, [], [], tick_id_int=1,
        available_families=["proteinmpnn_redesign"])
    assert out.valid and len(out.cards) == 1 and not hasattr(out.cards[0], "predicted_metric_changes")
    assert campaign_contract.build_candidates(out.cards, evidence)[0].parent_result_id == "r"
    assert client.chat.call_count == 1
    assert out.usage["input_tokens"] == 10 and out.usage["cost_usd"] is None
    calls = out.usage["context_calls"]
    assert len(calls) == 1 and calls[0]["raw_response"]
    from pathlib import Path
    assert all(Path(c["input_artifact"]["path"]).is_file() for c in calls)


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


# REWRITE alternatives of (4)-56: the shared provider budget and role time across a re-decision.
def test_a_redecision_is_refused_by_the_shared_provider_budget(campaign, monkeypatch):
    from trex.execution.provider_budget import ProviderBudget
    from trex.tests.fixtures.redecision_dialogue import plan_with_redecision
    adapter, _ = campaign
    budget = ProviderBudget(adapter.archive.root)
    budget.initialize({"max_attempts": 1, "max_output_tokens_per_call": 16384, "max_prompt_bytes": 400000})
    tokens = []

    def bounded(number):  # every provider chat reserves from the one frozen budget
        tokens.append(budget.reserve(prompt=str(number), max_output_tokens=16384))

    def second(clock, evidence, blocked):
        raise AssertionError("the refused re-decision never answers")

    out, client, _ = plan_with_redecision(campaign, monkeypatch, second, before_each=bounded)
    budget.finish(tokens[0], usage={"cost_usd": 0.0})
    assert client.chat.call_count == 2 and len(tokens) == 1 and budget.exhausted()
    assert out.cards == [], "the blocked first proposal is not promoted"
    assert out.usage["dependency_deferrals"]["reason"] == "redecision_provider_budget_exhausted"
    assert out.usage["dependency_redecision_admission"] == {"status": "not_admitted", "reason": "attempt_limit"}
    assert len(out.usage["context_calls"]) == 1


def test_a_redecision_cannot_extend_the_role_time(campaign, monkeypatch):
    from trex.tests.fixtures.redecision_dialogue import TIMEOUT_S, plan_with_redecision
    out, client, _ = plan_with_redecision(campaign, monkeypatch, None, first_s=dialogue_calls() * TIMEOUT_S)
    assert client.chat.call_count == 1
    assert out.cards == []
    assert out.usage["dependency_deferrals"]["reason"] == "role_time_budget_exhausted"


def dialogue_calls():
    from trex.llm.role_dialogue import DIALOGUE_CALLS
    return DIALOGUE_CALLS
