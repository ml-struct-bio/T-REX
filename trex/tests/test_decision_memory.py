import copy
from dataclasses import replace

import pytest

from trex.decision_memory import episodes, working_episodes
from trex.decision_context import prompt_view
from trex.identity import RecordRef, digest
from trex.candidate_hypotheses import hypothesis_ref
from trex.schemas import ActionCandidate,HypothesisCard,to_jsonable
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import apply_actions
from trex.tests.fixtures.campaign_control import campaign, bridge, built, action, launch

from trex.tests.fixtures.decision_memory import ORIGIN, fixture, project  # noqa: F401


def test_episode_replay_retains_tail_and_exact_receipt_without_success_claim():
    args = fixture()
    first = project(*args)
    assert first == project(*copy.deepcopy(args))
    capsule, sources = first
    assert capsule[0]["status"] == "admitted_measurements_complete"
    assert capsule[0]["batch_coverage"]["b"]["unselected_tail"] == 35
    assert not capsule[0]["batch_coverage"]["b"]["pool_evaluation_complete"]
    assert sources[0][1]["experimental_endpoints"] == "unmeasured"
    assert sources[0][0].row_sha256 == digest(sources[0][1])
    # Unrelated ledger bookkeeping must not make every old episode 'new evidence'.
    args[0]["revision"] += 1
    args[0]["unrelated_event"] = "later tick"
    assert project(*args) == first


@pytest.mark.parametrize("change", ["foreign", "stale", "missing"])
def test_missing_exact_outcome_keeps_episode_unresolved(change):
    state, summary, entries = fixture()
    ref = entries[0][0]
    if change == "missing":
        entries = entries[1:]
    elif change == "foreign":
        entries = [(replace(ref, archive_id="22222222-2222-4222-8222-222222222222"), entries[0][1]),*entries[1:]]
    else:
        row = {"metrics": {"pLDDT": 99}}
        entries = [(replace(ref, row_sha256=digest(row)), row),*entries[1:]]
    result, _ = project(state, summary, entries)
    assert result[0]["status"] == "unresolved"
    assert result[0]["unresolved_refs"]


def test_failed_and_empty_closed_are_not_measured_success():
    state, summary, entries = fixture()
    state["obligations"]["o"].update(status="incomplete", receipt_ref=None, failure_reason="timeout")
    assert project(state, summary, entries)[0][0]["status"] == "closed_with_execution_or_measurement_failures"
    state["batches"]["b"]["observation_ids"] = []
    assert project(state, summary, entries)[0][0]["status"] == "closed_without_new_measurements"
    state["scientific_decisions"]["d"]["approved_candidate_ids"] = []
    assert project(state, summary, entries)[0][0]["status"] == "control_committed_effect_unassessed"


def test_pending_and_old_route_failure_survive_10000_episode_growth():
    base = project(*fixture())[0][0]
    rows = [{**base, "decision_id": str(i)} for i in range(10000)]
    rows[0] = {**rows[0], "status": "unresolved"}
    rows[1] = {**rows[1], "has_execution_or_measurement_failure": True}
    view = working_episodes(rows)
    assert view["total"] == 10000 and view["shown"] == 18 and view["omitted"] == 9982
    assert view["items"][0]["retention_reasons"] == ["unresolved_episode"]
    assert "latest_route_operational_failure" in view["items"][1]["retention_reasons"]


def test_actual_committed_episode_lookup_and_rebuild(campaign):
    adapter, evidence = campaign
    hypothesis, candidate = built(evidence)
    apply_actions(adapter, evidence.task_context, [action(evidence, candidate)], [candidate],
                  decision_id="episode-test", selected_launches=[launch(candidate)])
    context = runtime.project(adapter, evidence)
    episode = prompt_view(context)["decision_episode_memory"]["items"][0]
    assert episode["status"] == "unresolved"
    assert episode["detail_ref"] in prompt_view(context)["detail_refs"]
    resolved = runtime.load_snapshot(adapter, context["snapshot_id"]).resolve(runtime.RecordRef(**episode["detail_ref"]))
    assert resolved["source_decision"]["approved_candidate_ids"] == [candidate.candidate_id]
    assert runtime.project(adapter, evidence)["decision_episode_memory"] == context["decision_episode_memory"]


def test_ph_supply_is_listed_only_where_the_campaign_runs_a_ph_lane(tmp_path):
    """A campaign without a pH lane (an SU-only campaign) carries no permanently unknown PH supply."""
    from types import SimpleNamespace
    from trex.decision_memory import PH_SUPPLY_FIELDS, supply_signals
    context = {"input_rows": []}
    without = supply_signals(SimpleNamespace(config={}, archive=SimpleNamespace(root=tmp_path)), None, context,
                             roots=None, root_error="fixture", previous=None)
    assert "ph" not in without and "ph_source" not in without
    assert not any(key.startswith("ph.") for key in without["change_vs_previous"].get("items") or {})
    context["capabilities"] = {"proton_pottsmpnn_redesign": {"executable": False}}
    with_lane = supply_signals(SimpleNamespace(config={"proton": {"enabled": True}},
                                               archive=SimpleNamespace(root=tmp_path)), None, context,
                               roots=None, root_error="fixture", previous=None)
    assert set(with_lane["ph"]) == set(PH_SUPPLY_FIELDS) and "ph_source" in with_lane
