"""A vacant-worker start must use the exact candidate's independently funded ranking."""
from dataclasses import replace
import json

import pytest

from trex import decision_rule_profiles, supervisor
from trex.execution import control_actions as ca
from trex.schemas import CandidateDecision, to_jsonable
from trex.tests.fixtures.campaign_control import action, built, campaign, launch  # noqa: F401
from trex.tests.fixtures.controller_standby_launches import _supervisor
from trex.tests.fixtures.tranche_controller import bridge  # noqa: F401


def ranked(candidate, rank, amount, evidence):
    grant = action(evidence, candidate, budget=amount)["resource_increment"] if amount is not None else None
    return CandidateDecision(candidate.candidate_id, "explore", ["evidence"], rank, "Explore this option.", grant)


def offers(adapter, evidence, candidates, answer, *, selected=(), slots=0):
    context = evidence.task_context
    result = ca.apply_actions(adapter, context, answer.actions, selected, decision_id="tick:ready",
                              candidate_decisions=answer.candidate_decisions,
                              selected_launches=[launch(c) for c in selected], dispatch_slots=slots,
                              ranked_candidate_ids=[c.candidate_id for c in candidates],
                              startup_offers=ca.ranked_startup_offers(answer, candidates, context))
    pending = ca.standby_launches(result, answer, candidates, context=context, tick_id="ready",
                                  decision_id="tick:ready", limit=0, adaptive=True)
    return result, pending


@pytest.fixture
def prepared(campaign, monkeypatch):
    monkeypatch.setattr(decision_rule_profiles, "a5x_decision_rules", lambda: True)
    adapter, evidence = campaign
    _, c = built(evidence)
    return adapter, evidence, [replace(c, candidate_id=c.candidate_id + str(i)) for i in range(4)]


def test_zero_forecast_keeps_independent_grants_and_continues_first(prepared):
    adapter, evidence, candidates = prepared
    first, continued, unfunded, unranked = candidates
    decisions = [ranked(c, i, h, evidence) for i, (c, h) in enumerate(
        [(first, 0.12), (continued, 0.17), (unfunded, None)], 1)]
    from trex.identity import RecordRef
    typed = next(row for row in evidence.task_context["detail_refs"] if row != evidence.task_context["summary_ref"])
    decisions[0] = replace(decisions[0], evidence_refs=["evidence", RecordRef.from_json(typed).key])
    explicit = action(evidence, continued, budget=0.09)
    answer = _supervisor([explicit], decisions)
    result, pending = offers(adapter, evidence, candidates, answer, selected=[continued])
    assert [(p.candidate.candidate_id, p.tier) for p in pending] == [
        (continued.candidate_id, "continued"), (first.candidate_id, "ranked")]
    assert pending[0].action == explicit and pending[1].action is None
    assert not result and set(result.startup_offers) == {first.candidate_id}
    assert all(c.candidate_id not in adapter.ledger.read()["batches"] for c in candidates)
    decision = ca.apply_standby(adapter, pending[1])
    assert decision.system_reason == "ranked_startup_grant"
    state = adapter.ledger.read()
    batch = state["batches"][first.candidate_id]
    assert batch["cap_gpu_h"] == 0.12 and batch["approval_action"]["action"] == "ranked_start"
    assert batch["approval_action"]["resource_increment"] == decisions[0].startup_grant
    receipt = state["scientific_decisions"][batch["wave_request_id"]]
    assert receipt["actions"] == [] and receipt["system_action"] == batch["approval_action"]
    assert receipt["system_action"]["source_decision_id"] == "tick:ready"
    assert receipt["system_action"]["reason_refs"] == [evidence.task_context["summary_ref"], typed]
    assert ca.apply_standby(adapter, pending[1]) == decision
    assert ca.apply_standby(adapter, pending[0]).system_reason is None
    assert adapter.ledger.read()["batches"][continued.candidate_id]["cap_gpu_h"] == 0.09


@pytest.mark.parametrize("violation", ["grant_swap", "cap", "candidate_change", "typed_ref"])
def test_commit_revalidates_budget_candidate_and_provenance(prepared, violation):
    adapter, evidence, candidates = prepared
    c = candidates[0]
    d = ranked(c, 1, 500 if violation == "cap" else 0.10, evidence)
    _, (pending,) = offers(adapter, evidence, candidates, _supervisor([], [d]))
    if violation == "grant_swap":
        pending = replace(pending, decision=replace(d, startup_grant={**d.startup_grant, "gpu_h": 0.02}))
    elif violation == "candidate_change":
        pending = replace(pending, candidate=replace(c, config_delta={**c.config_delta, "num_sequences": 1}))
    elif violation == "typed_ref":
        pending = replace(pending, context={**pending.context,
                          "summary_ref": {**pending.context["summary_ref"], "row_sha256": "b" * 64}})
    with pytest.raises(ca.ActionRejected) as refused:
        ca.apply_standby(adapter, pending)
    assert refused.value.code == {"grant_swap": "startup_grant_mismatch", "candidate_change": "startup_grant_mismatch",
                                  "cap": "resource_ceiling", "typed_ref": "evidence_ref_invalid"}[violation]
    assert c.candidate_id not in adapter.ledger.read()["batches"]


def test_rejected_continue_cannot_fall_back_to_its_rank(prepared):
    adapter, evidence, candidates = prepared
    bad, good = candidates[:2]
    invalid = action(evidence, bad)
    invalid["resource_increment"]["gpu_h"] = 0
    answer = _supervisor([invalid], [ranked(bad, 1, 0.15, evidence), ranked(good, 2, 0.08, evidence)])
    result, pending = offers(adapter, evidence, candidates, answer, selected=[bad], slots=1)
    assert [r.code for r in result.rejected] == ["schema_invalid"]
    assert [p.candidate for p in pending] == [good]
    assert ca.ranked_startup_offers(replace(answer, abstain=True), candidates, evidence.task_context) == {}
    assert ca.ranked_startup_offers(replace(answer, usage={}), candidates, evidence.task_context) == {}


def test_a_refused_launch_keeps_the_startup_offers_of_its_decision(prepared):
    """A refused action restores the transaction copy; the decision record still gets its startup offers."""
    adapter, evidence, candidates = prepared
    over, offered = candidates[:2]
    answer = _supervisor([action(evidence, over, budget=500)],
                         [ranked(over, 1, None, evidence), ranked(offered, 2, 0.08, evidence)])
    result, _ = offers(adapter, evidence, candidates, answer, selected=[over], slots=1)
    assert [r.code for r in result.rejected] == ["resource_ceiling"]
    assert set(adapter.ledger.read()["scientific_decisions"]["tick:ready"]["startup_offers"]) == {offered.candidate_id}


@pytest.mark.parametrize("bad", [0, False, "0.5", float("inf"), 10**400])
def test_malformed_grant_reports_only_that_field_and_preserves_ranking(prepared, bad):
    _, evidence, candidates = prepared
    c = candidates[0]
    decision = to_jsonable(ranked(c, 1, 0.1, evidence))
    decision["startup_grant"]["gpu_h"] = bad
    obj = {"abstain": False, "actions": [action(evidence, c)], "candidate_decisions": [decision]}
    kept, audit, status = supervisor._independent_decisions(obj, {c.candidate_id}, payload=json.dumps({"evidence": {}}),
        allowed_refs={"evidence"}, candidate_by_id={}, hypothesis_by_id={},
        current_time_unix=evidence.task_context["current_time_unix"])
    assert status == (True, "") and kept["actions"] == obj["actions"]
    assert audit["decision_unit_rejections"][0]["field"] == "startup_grant"
    assert supervisor._materialize_decisions(kept)[0].startup_grant is None


def test_live_tick_ranked_only_publishes_durably_without_a_second_answer(prepared, monkeypatch):
    from trex import live_tick
    from trex.execution.ready_pool import ReadyPool
    from trex.planner import _materialize_cards
    from trex.schemas import PlannerOutput, SupervisorDecision
    from trex.tests.fixtures.campaign_control import card

    adapter, _, _ = prepared
    monkeypatch.setattr(adapter, "adaptive", True)
    calls = []

    def plan(evidence, **kwargs):
        cards = _materialize_cards({"cards": [card(evidence)]}, target_id=evidence.target_id, tick_id=1)
        return PlannerOutput(True, False, None, cards, "fixture", "{}", {"resolved_model_status": "verified"})

    def rank(evidence, hypotheses, candidates, **kwargs):
        calls.append(evidence.tick_id)
        return _supervisor([], [ranked(c, i, 0.1, evidence) for i, c in enumerate(candidates, 1)])

    monkeypatch.setattr(live_tick, "call_planner", plan)
    monkeypatch.setattr(live_tick, "call_supervisor", rank)
    summary = live_tick.run_live_tick(adapter.archive, adapter.target, tick_id="tick001", tick_id_int=1,
                                      elapsed_wall_h=0.01, remaining_wall_h=1, available_slots_override=0)
    item, = summary["standby_launches"]
    assert calls == ["tick001"] and item.tier == "ranked"
    pool = ReadyPool(adapter.archive.root)
    assert pool.first() is None
    source = adapter.ledger.read()
    assert source["scientific_decisions"][item.decision_id]["ready_pool_sha256"]
    pool.recover(source)
    recovered = pool.first()
    assert recovered.decision == item.decision and recovered.action is None
    record, = adapter.archive.iter_records(SupervisorDecision)
    assert record.candidate_decisions[0].startup_grant == item.decision.startup_grant
    assert item.candidate.candidate_id not in adapter.ledger.read()["batches"]
    assert ca.apply_standby(adapter, recovered).system_reason == "ranked_startup_grant"
