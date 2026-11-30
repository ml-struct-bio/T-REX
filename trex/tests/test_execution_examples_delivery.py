"""Execution examples survive role transport and every context packing tier.

Synthetic data qualify retention, exact source linkage and byte accounting only.
"""
from copy import deepcopy
from dataclasses import replace
import json
import socket

import pytest

from trex import planner, supervisor
from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE
from trex.decision_context import core_view, evidence_view, prompt_view
from trex.evidence_reducer import _family_signals
from trex.evaluation_policy import record_binding
from trex.execution import campaign_runtime as runtime
from trex.identity import digest
from trex.llm.decision_sharing import expand as expand_decision_values
from trex.llm.context_packing import (
    _core_emergency, _core_evidence, _core_minimum,
    encode, pack_request, request_bytes,
)
from trex.schemas import ResultRecord, to_jsonable
from trex.tests.fixtures.campaign_control import campaign, bridge
from trex.tests.fixtures.failure_execution_feedback import _call_role
from trex.tests.fixtures.target_neutral_campaign import target_campaign

from trex.tests.fixtures.execution_examples_delivery import (  # noqa: F401
    FAMILY,
    _ref,
    _example,
    _view,
    _evidence,
)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("Execution-example delivery must not call the network")
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)


def _assert_selected(body, expected):
    assert "execution_examples" not in body["task_context"]
    restored = expand_decision_values(body)
    assert restored["evidence"]["execution_realization"]["work_records"] == expected
    assert all("execution_examples" not in row for row in
               restored["evidence"]["execution_realization"].get("by_family", {}).values())


def test_examples_preserve_execution_observations_and_separate_accounting(campaign, target_campaign):
    evidence = _evidence(campaign, target_campaign)
    execution = deepcopy(evidence.execution_realization)
    execution["by_family"]["complexa_beam"] = {"failure_categories": {"parser": 1}}
    evidence = replace(evidence, execution_realization=execution,
                       family_route_accounting={FAMILY: {"native_gpu_h": 4.}},
                       route_ledger={"columns": ["family", "owned_su", "strict_rows", "near_miss_rows"],
                                     "routes": {"fixture": [FAMILY, 3, 3, 0]}, "total": 1, "shown": 1})
    before = deepcopy(evidence)
    shown = evidence_view(evidence)
    assert "method_health" not in shown
    assert shown["execution_realization"]["work_records"] == evidence.execution_realization["work_records"]
    assert shown["execution_realization"]["by_family"][FAMILY]["failure_categories"] == {"oom": 2}
    assert shown["execution_realization"]["by_family"]["complexa_beam"]["failure_categories"] == {"parser": 1}
    assert shown["family_route_accounting"][FAMILY]["owned_su"] == 3
    assert evidence == before


def test_execution_observations_survive_without_selected_examples(campaign, target_campaign):
    evidence = _evidence(campaign, target_campaign)
    execution = deepcopy(evidence.execution_realization)
    execution.pop("work_records")
    raw = replace(evidence, execution_realization=execution)
    shown = evidence_view(raw)["execution_realization"]["by_family"][FAMILY]
    assert "execution_examples" not in shown
    assert shown["failure_categories"] == {"oom": 2}


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_selection_survives_full_core_minimum_and_emergency(campaign, target_campaign, role):
    evidence = _evidence(campaign, target_campaign)
    original = deepcopy(evidence)
    expected = evidence.execution_realization["work_records"]
    body = {"task_context": prompt_view(evidence.task_context),
            "evidence": evidence_view(evidence)}
    _assert_selected(body, expected)
    _assert_selected(body, expected)
    body["task_context"] = core_view(body["task_context"], supervisor=role == "supervisor")
    _core_evidence(body)
    _assert_selected(body, expected)
    _core_minimum(body)
    _assert_selected(body, expected)
    _core_emergency(body)
    _assert_selected(body, expected)
    assert body["task_context"]["presentation"]["emergency"]
    assert evidence == original


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_six_family_disjoint_selection_size_and_pressure(campaign, target_campaign, tmp_path, role):
    families = ("complexa_best_of_n", "complexa_beam", "complexa_fk_steering",
                "rfd4_proteina", "bindcraft2", FAMILY)
    evidence = _evidence(campaign, target_campaign, families=families, maximum=True)
    expected = evidence.execution_realization["work_records"]
    module = planner if role == "planner" else supervisor
    body = json.loads(module.build_user_prompt(evidence, [], []))
    _assert_selected(body, expected)
    full_bytes = request_bytes("Synthetic role system", encode(body))
    before = deepcopy(body)
    body["task_context"] = core_view(body["task_context"], supervisor=role == "supervisor")
    for stage in (_core_evidence, _core_minimum, _core_emergency):
        stage(body)
        _assert_selected(body, expected)
    strong_bytes = request_bytes("Synthetic role system", encode(body))
    assert strong_bytes <= 270000
    result = pack_request(before, "Synthetic role system", max_bytes=270000, role=role)
    _assert_selected(json.loads(result["payload"]), expected)
    assert result["receipt"]["request_bytes"] <= 270000
    report = {
        "scope": "Synthetic six-family input, twelve distinct executions each; not a live campaign",
        "role": role, "families": 6, "selected_executions": 72,
        "full_request_bytes": full_bytes, "strong_request_bytes": strong_bytes,
        "packed_request_bytes": result["receipt"]["request_bytes"],
        "max_request_bytes": 270000,
    }
    (tmp_path / "execution-example-input-size.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, sort_keys=True))


def test_oversized_protected_example_causes_explicit_ceiling(campaign, target_campaign):
    evidence = _evidence(campaign, target_campaign)
    execution = deepcopy(evidence.execution_realization)
    execution["work_records"]["entries"][0]["configuration"]["value"]["recorded_large_setting"] = "x" * 300000
    evidence = replace(evidence, execution_realization=execution)
    body = json.loads(planner.build_user_prompt(evidence, [], []))
    with pytest.raises(ValueError, match="Mandatory context"):
        pack_request(body, "Synthetic role system", max_bytes=270000, role="planner")


@pytest.mark.parametrize("bridge", [STRUCTURAL_BINDER_PROFILE], indirect=True)
@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_archive_projection_reaches_actual_role_input(campaign, target_campaign, monkeypatch, tmp_path, role):
    adapter, evidence = campaign
    parent = next(adapter.archive.iter_records(ResultRecord))
    config = {"requested_config": {"num_sequences": 3},
              "effective_config": {"num_sequences": 2},
              "effective_config_scope": "synthetic recorded overrides"}
    generated = replace(
        parent, result_id="example-generated", method_family=FAMILY, metrics={},
        bins={"worker_launch_key": "generator-worker", "effective_launch_config": json.dumps(config)},
        parent_ids=[], gpu_h=.2)
    failure = replace(
        generated, result_id="example-failure", gpu_h=.01, exit_status="nonzero_exit",
        bins={**generated.bins, "failure_category": "oom", "failure_certainty": "observed",
              "failure_phase": "native_execution", "failure_excerpt": "Fixture CUDA OOM"})
    evaluated = replace(
        generated, result_id="example-canonical", method_family="structure_refilter",
        parent_ids=["chain_example", generated.result_id], gpu_h=.05,
        metrics={"pLDDT": 95., "iPAE": .2, "binder_scRMSD": 1.},
        bins={**record_binding(adapter.evaluation_policy), "worker_launch_key": "evaluation-worker", "refilter_source": generated.result_id,
              "refilter_role": "canonical_score_conversion", "foldseek_su": "example-cluster",
              "observation_profile": STRUCTURAL_BINDER_PROFILE, "evaluation_status": "complete",
              "canonical_evaluation_class": "strict", "canonical_primary": "true"})
    for row in (generated, failure, evaluated):
        adapter.archive.append(row)
    rows = list(adapter.archive.iter_records(ResultRecord))
    before = [to_jsonable(row) for row in rows]
    from trex.execution_diagnostics import with_failure_counts
    evidence = replace(evidence, execution_realization=with_failure_counts(evidence.execution_realization, rows), task_context={})
    evidence = runtime.project_evidence(adapter, evidence, slots=2, classified_results=rows, spawning_actions={})
    context = evidence.task_context
    sent, audit, output = _call_role(role, evidence, monkeypatch, tmp_path)
    selected = evidence.execution_realization["work_records"]
    _assert_selected(sent, selected)
    [example] = [row for row in selected["entries"] if row["family"] == FAMILY]
    assert example["outcomes"]["owned_su"] == 1
    assert {"recent", "failure", "su"} <= set(example["selected_for"])
    assert example["configuration"]["value"] == config
    assert example["costs"]["recorded_native_gpu_h"] == pytest.approx(.21)
    assert example["costs"]["recorded_canonical_eval_gpu_h"] == .05
    assert example["failure"]["category"] == "oom"
    [resolved] = runtime.resolve_context_refs(adapter, context, [example["detail_ref"]])
    assert resolved["ref"] == example["detail_ref"]
    assert digest(resolved["row"]) == example["detail_ref"]["row_sha256"]
    assert [to_jsonable(row) for row in adapter.archive.iter_records(ResultRecord)] == before
    assert request_bytes(audit["system"], audit["messages"][0]["content"]) <= 270000


def test_execution_receipt_revision_is_not_another_observation(campaign, target_campaign):
    adapter, evidence = campaign
    target_campaign(adapter.target.target_id)
    parent = next(adapter.archive.iter_records(ResultRecord))
    first = replace(parent, result_id="receipt-source-first", method_family=FAMILY,
                    bins={"worker_launch_key": "same-worker"}, parent_ids=[])
    adapter.archive.append(first)
    first_evidence = runtime.project_evidence(adapter, evidence)
    context = first_evidence.task_context
    adapter.archive.append(first_evidence)
    first_ref = next(r["detail_ref"] for r in first_evidence.execution_realization["work_records"]["entries"] if r["family"] == FAMILY)
    adapter.archive.append(replace(first, result_id="receipt-source-second"))
    later_evidence = runtime.project_evidence(adapter, replace(evidence, tick_id="next-execution-tick"))
    later = later_evidence.task_context
    next_ref = next(r["detail_ref"] for r in later_evidence.execution_realization["work_records"]["entries"] if r["family"] == FAMILY)
    assert first_ref["local_id"] == next_ref["local_id"]
    assert first_ref["row_sha256"] != next_ref["row_sha256"]
    assert later["decision_focus"]["changes"]["added_count"] == 1
    assert later["decision_focus"]["changes"]["changed_count"] == 0
    [row] = runtime.resolve_context_refs(adapter, later, [next_ref])
    assert {r["local_id"] for r in row["row"]["source_refs"]} == {
        "receipt-source-first", "receipt-source-second"}


def test_only_verified_success_can_page_its_native_launch_metadata(campaign, target_campaign):
    adapter, evidence = campaign
    target_campaign(adapter.target.target_id)
    original = next(adapter.archive.iter_records(ResultRecord))
    args = ["++ckpt_path=/models", "++reward_weight=-2", "++seed=93", "++run_name=launch-1"]
    config = {"effective_config": {"weight": -2}, "requested_config": {"weight": -2},
              "native_overrides": args}
    adapter.archive.append(replace(original, result_id="pageable-worker-result", method_family=FAMILY,
        parent_ids=[], bins={"worker_launch_key": "pageable-worker", "effective_launch_config": json.dumps(config)}))
    evidence = runtime.project_evidence(adapter, replace(evidence, task_context={}), slots=2)
    def example(view):
        return next(row for row in view["work_records"]["entries"]
                    if (row.get("execution") or {}).get("worker_launch_key") == "pageable-worker")
    source = example(evidence.execution_realization)
    view = evidence_view(evidence)
    sent = example(view["execution_realization"])
    assert sent["configuration"]["value"]["native_overrides_excerpt"] == args[1:3]
    assert sent["configuration"]["value"]["effective_config"] == config["effective_config"]
    assert source["configuration"]["value"] == config
    request = {"ref": sent["detail_ref"], "field": ["configuration", "value", "native_overrides"],
               "offset": 0, "limit": 16}
    [page] = runtime.resolve_context_refs(adapter, evidence.task_context, [request])
    assert page["data"] == args
    assert example(evidence_view(replace(evidence, task_context={}))["execution_realization"]) == source
    failed = deepcopy(evidence.execution_realization)
    example(failed)["selected_for"].append("failure")
    assert example(evidence_view(replace(evidence, execution_realization=failed))["execution_realization"]
                   )["configuration"]["value"] == config
