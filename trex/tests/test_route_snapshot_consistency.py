"""Live-tick route display/source consistency without native or provider execution.

Role answers and generation outputs are synthetic. Archive persistence, controller
restart, candidate construction/admission, settled accounting, evidence assembly,
project(), immutable lookup and role prompt builders are real.
"""
from copy import deepcopy
from dataclasses import replace
import json
import socket

import pytest

from trex import live_tick, planner, supervisor
from trex.archive import Archive
from trex.evidence import route_ledger as routes
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import apply_actions
from trex.execution.tranche_controller import TrancheController
from trex.identity import digest
from trex.schemas import EvidenceSummary, PlannerOutput, ResultRecord, SupervisorOutput
from trex.tests.fixtures.campaign_control import action, bridge, built, campaign, launch  # noqa: F401
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa: F401
from trex.tick.config import FoldseekConfig, LiveTickConfig, SequenceDedupConfig


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("The route-snapshot regression must not call the network")
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)


from trex.tests.fixtures.route_snapshot_consistency import (  # noqa: F401
    _record_settled_parent_route,
    _config,
    _capture,
    _prepared_case,
)


def _assert_route_source(captured, candidate):
    evidence, source = captured["evidence"], captured["source"]
    rid = routes.candidate_route_id(candidate)
    live = routes.ledger_row(evidence.route_ledger, rid)
    assert live is not None
    assert live["config"] == candidate.config_delta
    assert live["execution_scope"] == routes.execution_scope(candidate)
    assert live["execution_scope"]["parent_ref"] == candidate.intent_contract["execution_parent_ref"]
    assert live["execution_scope"]["parent_ref"]["local_id"] == "r"
    assert live["execution_scope"]["parent_ref"]["row_sha256"]
    assert live["native_gpu_h"] == .25
    assert live["route_gpu_h"] == 2.
    assert live["su_per_route_gpu_h"] == 0.
    family = evidence.family_route_accounting[candidate.method_family]
    assert family["native_charged_gpu_h"] == 2.
    # The source must contain the same aggregate that the role receives.
    assert source.get("route_ledger") == evidence.route_ledger, captured["role"]
    assert source.get("family_route_accounting") == evidence.family_route_accounting
    assert routes.ledger_row(source["route_ledger"], rid) == live
    displayed = routes.ledger_row(captured["body"]["evidence"]["route_ledger"], rid)
    assert displayed is not None
    for key in ("config", "execution_scope", "route_gpu_h", "su_per_route_gpu_h"):
        assert displayed[key] == live[key]


def _assert_old_snapshots_unchanged(adapter, snapshots):
    directory = adapter.archive.root / "evidence_snapshots"
    assert {name: (directory / name).read_bytes() for name in snapshots} == snapshots


@pytest.mark.parametrize("reopen", [False, True], ids=["initial", "reopened-controller"])
def test_actual_initial_tick_summary_lookup_matches_both_role_route_views(
        campaign, target_campaign, monkeypatch, reopen):
    adapter, candidate, snapshots = _record_settled_parent_route(campaign)
    # Use the established current structural campaign fixture so both actual
    # role prompt builders deliver the route table being compared with its source.
    target_campaign(adapter.target.target_id)
    if reopen:
        # campaign() adds runtime observation metadata after bridge() froze this
        # config. A real resume must read the original file, not the mutable dict.
        frozen_path = adapter.archive.root / "tranche_controller_config.json"
        frozen_bytes = frozen_path.read_bytes()
        adapter = TrancheController(Archive(adapter.archive.root), target=adapter.target,
                                    target_pdb=adapter.target_pdb, config=json.loads(frozen_bytes))
        assert frozen_path.read_bytes() == frozen_bytes
    seen = []
    def planner_answer(evidence, **kwargs):
        seen.append(_capture("planner", adapter, evidence, kwargs))
        return PlannerOutput(True, True,  None, [], "Retain the existing budget.", "{}",
                             {"resolved_model_status": "verified"})
    def supervisor_answer(evidence, hypotheses, candidates, **kwargs):
        seen.append(_capture("supervisor", adapter, evidence, kwargs, hypotheses, candidates))
        return SupervisorOutput(True, True,  None, {}, [], "Retain the existing budget.", "{}",
                                {"resolved_model_status": "verified"}, [])
    monkeypatch.setattr(live_tick, "call_planner", planner_answer)
    monkeypatch.setattr(live_tick, "call_supervisor", supervisor_answer)
    live_tick.run_live_tick(adapter.archive, adapter.target, tick_id="route-source-tick", tick_id_int=2,
                            elapsed_wall_h=.01, remaining_wall_h=1., available_slots_override=1,
                            cfg=_config())
    assert [item["role"] for item in seen] == ["planner", "supervisor"]
    archived = list(adapter.archive.iter_records(EvidenceSummary))[-1]
    assert archived.route_ledger == seen[0]["evidence"].route_ledger
    _assert_old_snapshots_unchanged(adapter, snapshots)
    for captured in seen:
        _assert_route_source(captured, candidate)


@pytest.mark.parametrize("checked_attempt", [0, 1], ids=["before-refresh", "after-refresh"])
def test_actual_control_rejection_refresh_keeps_route_summary_source(
        campaign, target_campaign, monkeypatch, checked_attempt):
    adapter, candidate, snapshots = _record_settled_parent_route(campaign)
    target_campaign(adapter.target.target_id)
    seen = []
    def supervisor_answer(evidence, hypotheses, candidates, **kwargs):
        seen.append(_capture("supervisor", adapter, evidence, kwargs, hypotheses, candidates))
        if len(seen) == 1:
            # Real rejection validation drives the normal single refresh path.
            proposal = action(evidence, None, verb="extend", kind="batch",
                              local=candidate.candidate_id, budget=100.)
            return SupervisorOutput(True, False,  None, {}, [], "Request a larger lease.", "{}",
                                    {"resolved_model_status": "verified"}, [proposal])
        return SupervisorOutput(True, True,  None, {}, [], "Retain the existing budget.", "{}",
                                {"resolved_model_status": "verified"}, [])
    monkeypatch.setattr(live_tick, "call_supervisor", supervisor_answer)
    monkeypatch.setattr(live_tick, "call_planner",
                        lambda *a, **kw: pytest.fail("Control-only tick invoked Planner"))
    summary = live_tick.run_live_tick(adapter.archive, adapter.target, tick_id="route-source-refresh", tick_id_int=2,
                                     elapsed_wall_h=.01, remaining_wall_h=1., available_slots_override=0,
                                     control_review_only=True, cfg=_config())
    assert summary["rejection_reinvocations"] == 1
    assert len(seen) == 2
    assert seen[0]["context"]["snapshot_id"] != seen[1]["context"]["snapshot_id"]
    assert seen[1]["context"]["previous_rejections"]
    assert seen[0]["evidence"].route_ledger == seen[1]["evidence"].route_ledger
    # Complete refresh and role work before the baseline-failing assertion.
    _assert_old_snapshots_unchanged(adapter, snapshots)
    _assert_route_source(seen[checked_attempt], candidate)


def test_refresh_includes_new_settled_same_route_cost_without_rewriting_old_source(campaign, target_campaign):
    from trex.execution.control_actions import refreshed_context
    adapter, candidate, snapshots, records, spawning, prepared = _prepared_case(campaign, target_campaign)
    context = prepared.task_context
    old_source = runtime.resolve_context_refs(adapter, context, [context["summary_ref"]])[0]
    snapshots.update({path.name: path.read_bytes()
                      for path in (adapter.archive.root / "evidence_snapshots").glob("*.json")})
    second = replace(candidate, candidate_id="second-same-route-launch")
    adapter.archive.append(second)
    apply_actions(adapter, context, [action(prepared, second, budget=.5)], [second],
                  decision_id="second-same-route", selected_launches=[launch(second)])
    # A real new zero-output launch settles cost; closed historical charges stay immutable.
    adapter.observe_generation(second, cumulative_gpu_h=.5, final=True)
    fresh = refreshed_context(adapter, prepared, classified_results=records, spawning_actions=spawning)
    rid = routes.candidate_route_id(candidate)
    assert routes.candidate_route_id(second) == rid
    assert routes.ledger_row(prepared.route_ledger, rid)["route_gpu_h"] == 2.
    assert routes.ledger_row(fresh.route_ledger, rid)["route_gpu_h"] == 2.5
    source = runtime.resolve_context_refs(adapter, fresh.task_context,
                                          [fresh.task_context["summary_ref"]])[0]["row"]
    assert source["route_ledger"] == fresh.route_ledger
    assert source["family_route_accounting"] == fresh.family_route_accounting
    assert source["evaluation_state"] == fresh.evaluation_state
    assert fresh.evaluation_state == fresh.task_context["evaluation_state"]
    assert fresh.task_context["snapshot_id"] != context["snapshot_id"]
    assert runtime.resolve_context_refs(adapter, context, [context["summary_ref"]])[0] == old_source
    _assert_old_snapshots_unchanged(adapter, snapshots)


def test_selected_policy_summary_annotation_matches_its_frozen_source(campaign, target_campaign, monkeypatch):
    from trex.evaluation_policy import ResolvedEvaluationPolicy, baseline
    from trex.execution.control_actions import refreshed_context
    adapter, _, _, records, spawning, prepared = _prepared_case(campaign, target_campaign)
    values = baseline()
    values = replace(values, axes=tuple(replace(axis, threshold=88.) if axis.name == "pLDDT" else axis
                                       for axis in values.axes))
    selected = ResolvedEvaluationPolicy(adapter.observation_profile, values)
    monkeypatch.setattr(adapter, "evaluation_policy", selected)
    fresh = refreshed_context(adapter, prepared, classified_results=records, spawning_actions=spawning)
    context = fresh.task_context
    source = runtime.resolve_context_refs(adapter, context, [context["summary_ref"]])[0]["row"]
    assert source["evaluation_state"] == context["evaluation_state"] == fresh.evaluation_state
    assert fresh.evaluation_state["resolved_evaluation_policy"] == selected.document()
    assert source["route_ledger"] == fresh.route_ledger


@pytest.mark.parametrize("missing_classification", [True, False], ids=["classification-unavailable", "aggregation-error"])
def test_unavailable_route_refresh_cannot_reuse_old_family_totals(campaign, target_campaign, monkeypatch,
                                                                 missing_classification):
    from trex.execution.control_actions import refreshed_context
    adapter, _, _, records, spawning, prepared = _prepared_case(campaign, target_campaign)
    assert prepared.family_route_accounting
    before = deepcopy(prepared)
    def failure(*args, **kwargs):
        if missing_classification:
            pytest.fail("Missing classification must not trigger raw archive inference")
        raise RuntimeError("fixture route calculation unavailable")
    monkeypatch.setattr(routes, "evidence_fields", failure)
    fresh = refreshed_context(adapter, prepared,
                               classified_results=None if missing_classification else records,
                               spawning_actions=spawning)
    assert prepared == before
    assert fresh.route_ledger["status"] == "unavailable"
    assert fresh.family_route_accounting == {}
    context = fresh.task_context
    source = runtime.resolve_context_refs(adapter, context, [context["summary_ref"]])[0]["row"]
    assert source["route_ledger"] == fresh.route_ledger
    assert source["family_route_accounting"] == {}
