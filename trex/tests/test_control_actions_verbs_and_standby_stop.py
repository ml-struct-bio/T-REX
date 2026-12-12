"""The Supervisor's typed actions are continue (a candidate launch), extend, stop and evaluate_more.

* the schema offers exactly these four verbs; any other verb gets the unknown-verb rejection
  (``schema_invalid``, reason naming the verb and the allowed ones) while, under the
  ``a5x_decision_rules`` profile, the decision's other valid actions still commit (target-frame
  rejects the whole decision);
* a control review lists the pending standby launches; ``stop`` on one of those candidates drops
  it before it starts; a ``stop`` on any other candidate is rejected;
* the refusal texts name only the four verbs;
* ledgers with ``paused_routes`` and decisions with verbs outside the four still load and read,
  and new decisions do not write ``paused_routes``.
"""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from trex import decision_rule_profiles
from trex.execution import campaign_runtime as runtime
from trex.execution import control_actions as ca
from trex.tests.fixtures.tranche_controller import bridge  # noqa: F401 - fixture
from trex.tests.fixtures.campaign_control import action, built, campaign, launch  # noqa: F401
from trex.tests.fixtures.observations_request_lifecycle import obs, reproject  # noqa: F401
from trex.tests.fixtures.controller_standby_launches import _supervisor, _two_ranked

FOUR = ["continue", "evaluate_more", "extend", "stop"]
REMOVED = ("seal_round", "pause_route", "resume_route", "switch")
ALLOWED = "allowed: continue, extend, stop, evaluate_more"


@pytest.fixture
def a5x(monkeypatch):
    monkeypatch.setattr(decision_rule_profiles, 'a5x_decision_rules', lambda: True)


def _removed(evidence, verb):
    kind = {"seal_round": "round", "pause_route": "route", "resume_route": "route", "switch": "route"}[verb]
    return action(evidence, None, verb=verb, kind=kind, local="proteinmpnn_redesign")


# --------------------------------------------------------------------------- the four verbs

@pytest.mark.parametrize("profile", ["structural_campaign", "target_frame_campaign"])
def test_schema_offers_exactly_the_four_verbs(monkeypatch, profile):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", profile)
    assert ca.ACTIONS == set(FOUR) and ca.VERBS == ("continue", "extend", "stop", "evaluate_more")
    assert ca.ACTION_SCHEMA["action_enum"] == FOUR
    schema = ca.action_schema()
    assert schema["action_enum"] == FOUR and sorted(schema["allowed_subject_kinds"]) == FOUR
    assert schema["allowed_subject_kinds"]["continue"] == ["candidate"]
    assert schema["allowed_subject_kinds"]["extend"] == ["batch"]
    assert schema["allowed_subject_kinds"]["evaluate_more"] == ["batch"]
    assert "route" not in schema["subject_ref"]["kind"] and "round" not in schema["subject_ref"]["kind"]
    assert not any(verb in schema for verb in REMOVED)
    a5x = profile != "target_frame_campaign"
    # A control review offers no continue (its only subject is a candidate launch).
    assert ca.control_review_action_enum() == (["extend", "stop", "evaluate_more"] if a5x else ["extend", "stop"])
    if a5x:  # stop may name a pending standby launch; the campaign stays the operator's
        assert schema["allowed_subject_kinds"]["stop"] == ["batch", "candidate"]
        assert "task_context.subjects.standby_launches" in schema["stop"]
    else:
        assert schema["allowed_subject_kinds"]["stop"] == ["batch", "campaign"] and "stop" not in schema


@pytest.mark.parametrize("verb", [*REMOVED, None, 7])
def test_unknown_verb_reason_names_the_verb_and_the_allowed_ones(campaign, verb):
    _, evidence = campaign
    proposal = action(evidence, None, verb="stop", kind="batch", local="g")
    proposal["action"] = verb
    with pytest.raises(ValueError) as error:
        ca.validate_shape(proposal)
    assert str(error.value) == f"Unknown scientific action {verb!r}; {ALLOWED}"


@pytest.mark.parametrize("verb", REMOVED)
def test_removed_verb_is_a_typed_rejection_and_other_actions_commit(obs, a5x, verb):
    adapter, evidence = obs
    _, candidate = built(evidence)
    proposals = [action(evidence, candidate), _removed(evidence, verb)]
    result = ca.apply_actions(adapter, evidence.task_context, proposals, [candidate], decision_id="mixed",
                              selected_launches=[launch(candidate)])
    assert list(result) == [candidate.candidate_id]  # the launch committed
    assert adapter.ledger.read()["batches"][candidate.candidate_id]["dispatch_state"] == "reserved"
    (rejected,) = result.rejected
    assert rejected.code == "schema_invalid"
    assert rejected.reason == f"Unknown scientific action {verb!r}; {ALLOWED}"
    assert rejected.details["action_index"] == 1 and rejected.details["action"] == verb
    assert "paused_routes" not in adapter.ledger.read()
    # The receipt reaches the next decision as previous_rejections (live_tick records it this way).
    ca.record_rejections(adapter, ca.rejection_rows(adapter, evidence.task_context, result.rejected,
                                                    role="supervisor", stage="transaction",
                                                    decision_id="mixed", attempt=0))
    context = runtime.project(adapter, replace(evidence, task_context={}))
    shown = [r for r in context["previous_rejections"] if r["code"] == "schema_invalid"]
    assert shown and shown[0]["reason"] == f"Unknown scientific action {verb!r}; {ALLOWED}"


@pytest.mark.parametrize("invalid", ["flat_subject", "non_object", "duplicate_id"])
def test_next_tick_projects_only_nonrejected_actions(obs, a5x, invalid):
    from trex.decision_memory import episodes, outcome_contexts

    adapter, evidence = obs
    _, candidate = built(evidence)
    good = action(evidence, candidate)
    if invalid == "flat_subject":
        bad = {"action": "continue", "subject_kind": "candidate", "subject_local_id": candidate.candidate_id}
    elif invalid == "non_object":
        bad = "continue"
    else:
        bad = {**good, "reason": "A rejected duplicate must not explain the launch."}
    raw_actions = [good, bad]
    result = ca.apply_actions(adapter, evidence.task_context, raw_actions, [candidate], decision_id="mixed",
                              selected_launches=[launch(candidate)])
    assert list(result) == [candidate.candidate_id]
    state = adapter.ledger.read()
    decision = state["scientific_decisions"]["mixed"]
    assert decision["actions"] == raw_actions
    assert all(r["details"]["action_index"] == 1 for r in decision["rejections"])
    context = runtime.project(adapter, replace(evidence, task_context={}))
    assert {r["reason"] for r in decision["rejections"]} <= {r["reason"] for r in context["previous_rejections"]}
    capsules, sources = episodes(adapter.origin, state, adapter.ledger.summary(), [],
                                 target_profile=adapter.target_profile, evaluator=adapter.evaluator)
    capsule = next(c for c in capsules if c["decision_id"] == "mixed")
    assert [a["reason"] for a in capsule["actions"]] == [good["reason"]]
    assert [a["reason"] for a in outcome_contexts(state, sources)[0][candidate.candidate_id]] == [good["reason"]]


def test_removed_batch_continue_is_a_typed_rejection(obs, a5x):
    adapter, evidence = obs
    _, candidate = built(evidence)
    old = action(evidence, None, verb="continue", kind="batch", local="g")
    result = ca.apply_actions(adapter, evidence.task_context, [action(evidence, candidate), old], [candidate],
                              decision_id="mixed", selected_launches=[launch(candidate)])
    assert list(result) == [candidate.candidate_id]
    (rejected,) = result.rejected
    assert (rejected.code, rejected.reason) == ("schema_invalid", "Action/subject combination is unsupported")


def test_target_frame_still_rejects_the_whole_decision(campaign):
    adapter, evidence = campaign  # target_frame_campaign: no per-action commit
    _, candidate = built(evidence)
    before = adapter.ledger.read()
    with pytest.raises(ca.ActionRejected) as error:
        ca.apply_actions(adapter, evidence.task_context, [action(evidence, candidate), _removed(evidence, "pause_route")],
                         [candidate], decision_id="mixed", selected_launches=[launch(candidate)])
    assert error.value.code == "schema_invalid"
    assert error.value.reason == f"Unknown scientific action 'pause_route'; {ALLOWED}"
    assert adapter.ledger.read() == before


# --------------------------------------------------------------------------- refusal texts

@pytest.mark.parametrize("profile", ["structural_campaign"])
def test_campaign_stop_refusal_names_only_kept_actions(campaign, monkeypatch, profile):
    adapter, evidence = campaign
    context = runtime.project(adapter, replace(evidence, task_context={}))
    stop = action(replace(evidence, task_context=context), None, verb="stop", kind="campaign",
                  local=adapter.target.target_id)
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", profile)
    with pytest.raises(ca.ActionRejected) as error:
        ca.apply_actions(adapter, context, [stop], [], decision_id="campaign_stop")
    assert error.value.code == "campaign_stop_reserved_for_operator"
    assert error.value.reason == "Ending the campaign is reserved for the operator; stop a launch instead"


def test_control_scope_refusal_names_only_kept_actions(obs, a5x):
    adapter, evidence = obs
    review = replace(evidence, task_context=runtime.project(adapter, replace(evidence, task_context={}),
                                                           control_only=True))
    _, candidate = built(review)
    with pytest.raises(ca.ActionRejected) as error:
        ca.apply_actions(adapter, review.task_context, [action(review, candidate)], [], decision_id="control:x")
    assert (error.value.code, error.value.reason) == ("control_scope", "Control-only review cannot launch new generation")


def test_target_frame_control_scope_refusal_is_unchanged(obs):
    adapter, evidence = obs
    review = replace(evidence, task_context=runtime.project(adapter, replace(evidence, task_context={}),
                                                           control_only=True))
    _, candidate = built(review)
    with pytest.raises(ca.ActionRejected) as error:
        ca.apply_actions(adapter, review.task_context, [action(review, candidate)], [], decision_id="control:x")
    assert (error.value.code, error.value.reason) == ("control_scope", "Control-only review cannot launch or admit new work")


# --------------------------------------------------------------------------- standby stop

def _standby(obs):
    adapter, evidence, first, extra, proposals, decisions, result = _two_ranked(obs)
    (item,) = ca.standby_launches(result, _supervisor(proposals, decisions), [first, extra],
                                  context=evidence.task_context, tick_id="t", decision_id="tick:t", limit=3)
    return adapter, evidence, first, extra, item


def _review(adapter, evidence, *pending):
    context = runtime.project(adapter, replace(evidence, task_context={}), control_only=True,
                              standby=tuple(("tick:t", cid) for cid in pending))
    return replace(evidence, task_context=context)


def test_stop_drops_a_pending_standby_launch_before_it_starts(obs, a5x):
    """A stop cancels the pending standby launch B; the launched one is untouched."""
    adapter, evidence, first, extra, item = _standby(obs)
    review = _review(adapter, evidence, extra.candidate_id)
    subjects = review.task_context["subjects"]
    assert [r["local_id"] for r in subjects["standby_launches"]] == [extra.candidate_id]
    assert subjects["standby_decision_id"] == "tick:t"
    assert set(review.task_context["action_schema"]["action_enum"]) <= set(FOUR)
    stop = action(review, None, verb="stop", kind="candidate", local=extra.candidate_id)
    result = ca.apply_actions(adapter, review.task_context, [stop], [], decision_id="control:review")
    assert result.responses[stop["request_id"]] == {"candidate_id": extra.candidate_id, "standby_stopped": True}
    state = adapter.ledger.read()
    assert state["standby_stops"]["tick:t:standby:" + extra.candidate_id]["decision_id"] == "control:review"
    assert state["batches"][first.candidate_id]["dispatch_state"] == "reserved"  # the launched one is untouched
    with pytest.raises(ca.ActionRejected) as error:
        ca.apply_standby(adapter, item)
    assert error.value.code == "standby_stopped"
    assert extra.candidate_id not in adapter.ledger.read()["batches"]
    assert not any(r["code"] == "standby_stopped" for r in ca.load_rejections(adapter))  # the asked outcome
    # A later review does not list it.
    again = _review(adapter, evidence, extra.candidate_id)
    assert "standby_launches" not in again.task_context["subjects"]


def test_stop_on_a_candidate_that_is_not_a_pending_standby_keeps_todays_rejection(obs, a5x):
    adapter, evidence, first, extra, item = _standby(obs)
    review = _review(adapter, evidence, extra.candidate_id)
    planning = reproject(adapter, evidence)  # lists no standby launch
    for context, local in ((review, first.candidate_id), (review, "not-a-candidate"), (planning, extra.candidate_id)):
        stop = action(context, None, verb="stop", kind="candidate", local=local)
        with pytest.raises(ca.ActionRejected) as error:
            ca.apply_actions(adapter, context.task_context, [stop], [], decision_id="control:" + local)
        assert (error.value.code, error.value.reason) == ("schema_invalid", "Action/subject combination is unsupported")
        assert error.value.details["action_index"] == 0
    assert "standby_stops" not in adapter.ledger.read()
    ca.apply_standby(adapter, item)  # still starts
    assert adapter.ledger.read()["batches"][extra.candidate_id]["dispatch_state"] == "reserved"


def test_an_identical_standby_stop_in_a_later_review_returns_the_earlier_result(obs, a5x):
    adapter, evidence, first, extra, item = _standby(obs)
    review = _review(adapter, evidence, extra.candidate_id)
    stop = action(review, None, verb="stop", kind="candidate", local=extra.candidate_id)
    first_result = ca.apply_actions(adapter, review.task_context, [stop], [], decision_id="control:r1")
    later = _review(adapter, evidence, extra.candidate_id)
    assert "standby_launches" not in later.task_context["subjects"]  # stopped: not listed
    again = action(later, None, verb="stop", kind="candidate", local=extra.candidate_id)
    assert again["request_id"] == stop["request_id"]
    result = ca.apply_actions(adapter, later.task_context, [again], [], decision_id="control:r2")
    assert not result.rejected
    assert result.responses[stop["request_id"]] == {**first_result.responses[stop["request_id"]],
                                                    "idempotent_replay_of_decision": "control:r1"}
    # A different request for the stopped launch is not a replay: today's rejection.
    other = {**again, "request_id": "stop-again"}
    with pytest.raises(ca.ActionRejected) as error:
        ca.apply_actions(adapter, later.task_context, [other], [], decision_id="control:r3")
    assert (error.value.code, error.value.reason) == ("schema_invalid", "Action/subject combination is unsupported")


def test_a_stop_after_the_controller_refused_the_standby_is_not_reported_as_stopped(obs, a5x):
    adapter, evidence, first, extra, item = _standby(obs)
    review = _review(adapter, evidence, extra.candidate_id)
    adapter.ledger._mutate("fixture_stop", {}, lambda state: state.update(scientific_stop_requested=True))
    with pytest.raises(ca.ActionRejected) as refused:
        ca.apply_standby(adapter, item)  # refused (campaign_stopped) and dropped by the controller
    assert refused.value.code == "campaign_stopped"
    stop = action(review, None, verb="stop", kind="candidate", local=extra.candidate_id)
    with pytest.raises(ca.ActionRejected) as error:
        ca.apply_actions(adapter, review.task_context, [stop], [], decision_id="control:late")
    assert error.value.code == "stale_subject" and "already refused (campaign_stopped)" in error.value.reason
    assert "standby_stops" not in adapter.ledger.read()


def test_a_standby_stop_is_accepted_only_under_the_shared_rules(obs):
    adapter, evidence = obs  # target_frame_campaign: no standby launches
    _, candidate = built(evidence)
    review = replace(evidence, task_context=runtime.project(adapter, replace(evidence, task_context={}),
                                                           control_only=True, standby=(("tick:t", candidate.candidate_id),)))
    assert "standby_launches" not in review.task_context["subjects"]
    stop = action(review, None, verb="stop", kind="candidate", local=candidate.candidate_id)
    with pytest.raises(ValueError, match="Action/subject combination is unsupported"):
        ca.validate_shape(stop, standby={candidate.candidate_id})  # even if a caller lists it


@pytest.mark.parametrize("bad", [["x"], {"a": 1}])
def test_a_malformed_candidate_stop_is_a_typed_rejection_beside_a_valid_launch(obs, a5x, bad):
    """A non-string local_id reaches validate_shape (schema_invalid) instead of escaping the
    standby-replay pre-check as a TypeError that would lose the decision's valid launch."""
    adapter, evidence = obs
    _, candidate = built(evidence)
    stop = action(evidence, None, verb="stop", kind="candidate", local="x")
    stop["subject_ref"]["local_id"] = bad
    stop["request_id"] = "bad-stop"
    result = ca.apply_actions(adapter, evidence.task_context, [action(evidence, candidate), stop], [candidate],
                              decision_id="tick:bad", selected_launches=[launch(candidate)])
    assert list(result) == [candidate.candidate_id]
    assert [(r.code, r.reason) for r in result.rejected] == [("schema_invalid", "Typed scientific subject required")]


@pytest.mark.parametrize("bad", [["x"], {"a": 1}])
def test_a_malformed_candidate_stop_is_a_typed_rejection_beside_a_valid_extend(obs, a5x, bad):
    import time
    adapter, evidence, first, extra, item = _standby(obs)
    review = _review(adapter, evidence, extra.candidate_id)
    stop = action(review, None, verb="stop", kind="candidate", local=extra.candidate_id)
    stop["subject_ref"]["local_id"] = bad
    stop["request_id"] = "bad-stop"
    extend = action(review, None, verb="extend", kind="batch", local=first.candidate_id)
    extend["resource_increment"]["lease_expires_at"] = time.time() + 6000
    result = ca.apply_actions(adapter, review.task_context, [extend, stop], [], decision_id="control:bad")
    assert result.responses[extend["request_id"]]["lease_revision"] == 2
    assert adapter.ledger.read()["batches"][first.candidate_id]["lease_revision"] == 2
    assert [(r.code, r.reason) for r in result.rejected] == [("schema_invalid", "Typed scientific subject required")]


def test_a_second_stop_from_a_context_built_before_the_first_is_subject_closed(obs, a5x):
    """A review whose context predates an earlier committed stop still lists the launch; a stop with
    another request_id is refused instead of overwriting the first record."""
    adapter, evidence, first, extra, item = _standby(obs)
    review_a = _review(adapter, evidence, extra.candidate_id)
    review_b = _review(adapter, evidence, extra.candidate_id)  # built before A's stop commits
    s1 = action(review_a, None, verb="stop", kind="candidate", local=extra.candidate_id)
    ca.apply_actions(adapter, review_a.task_context, [s1], [], decision_id="control:A")
    recorded = adapter.ledger.read()["standby_stops"]
    s2 = dict(action(review_b, None, verb="stop", kind="candidate", local=extra.candidate_id), request_id="stop-B2")
    with pytest.raises(ca.ActionRejected) as error:
        ca.apply_actions(adapter, review_b.task_context, [s2], [], decision_id="control:B")
    assert (error.value.code, error.value.reason) == ("subject_closed", "This standby launch was already stopped")
    assert adapter.ledger.read()["standby_stops"] == recorded


def test_a_standby_launch_that_started_since_the_snapshot_is_stale(obs, a5x):
    adapter, evidence, first, extra, item = _standby(obs)
    review = _review(adapter, evidence, extra.candidate_id)
    ca.apply_standby(adapter, item)  # a GPU freed while the review was being made
    stop = action(review, None, verb="stop", kind="candidate", local=extra.candidate_id)
    with pytest.raises(ca.ActionRejected) as error:
        ca.apply_actions(adapter, review.task_context, [stop], [], decision_id="control:late")
    assert error.value.code == "stale_subject"
    assert adapter.ledger.read()["batches"][extra.candidate_id]["dispatch_state"] == "reserved"


def test_core_view_and_reprojection_keep_the_standby_list(obs, a5x):
    from trex.decision_context import core_view, prompt_view
    adapter, evidence, first, extra, item = _standby(obs)
    review = _review(adapter, evidence, extra.candidate_id)
    core = core_view(prompt_view(review.task_context), supervisor=True)
    assert core["subjects"]["standby_launches"] == [extra.candidate_id]
    assert "route" not in core["subjects"]["form"] and "round" not in core["subjects"]["form"]
    assert "rounds" not in core["subjects"] and "routes" not in core["subjects"]
    refreshed = ca.refreshed_context(adapter, review)
    assert refreshed.task_context["subjects"]["standby_launches"] == review.task_context["subjects"]["standby_launches"]
    assert refreshed.task_context["subjects"]["standby_decision_id"] == "tick:t"


def test_a_control_review_tick_stops_the_standby_launch(obs, a5x, monkeypatch):
    from trex import live_tick
    from trex.schemas import SupervisorOutput
    adapter, evidence, first, extra, item = _standby(obs)
    seen = []

    def supervisor(evidence, hypotheses, candidates, **kwargs):
        seen.append(evidence.task_context["subjects"].get("standby_launches"))
        stop = action(evidence, None, verb="stop", kind="candidate", local=extra.candidate_id)
        return SupervisorOutput(True, False, None, {}, [], "control", "{}", {"resolved_model_status": "verified"}, [stop])
    monkeypatch.setattr(live_tick, "call_supervisor", supervisor)
    result = live_tick.run_live_tick(adapter.archive, adapter.target, tick_id="c1", tick_id_int=2, elapsed_wall_h=0.01,
                                     remaining_wall_h=1, available_slots_override=0, control_review_only=True,
                                     standby=(("tick:t", extra.candidate_id),))
    assert [r["local_id"] for r in seen[0]] == [extra.candidate_id]
    assert result["applied_action_count"] == 1 and not result["transaction_rejection"]
    with pytest.raises(ca.ActionRejected) as error:
        ca.apply_standby(adapter, item)
    assert error.value.code == "standby_stopped"


def test_the_controller_passes_its_standby_launches_to_a_review(monkeypatch):
    import time
    from trex import controller
    captured = {}
    monkeypatch.setattr(controller, "run_live_tick", lambda *args, **kwargs: captured.update(kwargs))
    loop = SimpleNamespace(round_id=0, planning_deadline=time.time() + 3600, pool=[], unsettled=[], pending=[],
                           archive=SimpleNamespace(iter_records=lambda *a, **k: [], latest_by=lambda *a, **k: {}),
                           cfg=None, target=None,
                           observe=lambda *a: None, runner=SimpleNamespace(start=lambda job, call: call()),
                           ready_pool=SimpleNamespace(subjects=lambda: (("tick:t", "b"),)),
                           _remember_repeat_evidence=lambda e: None)
    controller._TrancheLoop._start_review(loop, ["x"], 0.1, {})
    assert captured["standby"] == (("tick:t", "b"),) and captured["control_review_only"]
    loop.ready_pool = None
    captured.clear()
    controller._TrancheLoop._start_review(loop, ["x"], 0.1, {})
    assert "standby" not in captured and captured["control_review_only"]


# --------------------------------------------------------------------------- old ledgers

def test_old_ledger_with_paused_routes_still_loads_reads_and_projects(campaign):
    adapter, evidence = campaign
    adapter.ledger._mutate("fixture_old_ledger", {}, lambda state: state.update(paused_routes={"fake_generator": True}))
    state = adapter.ledger.read()
    assert state["paused_routes"] == {"fake_generator": True}
    adapter.ledger.summary()
    adapter.ledger.barrier()
    assert adapter.ledger.release_undispatchable() == {}
    context = runtime.project(adapter, replace(evidence, task_context={}))
    assert "routes" not in context["subjects"] and "rounds" not in context["subjects"]
    _, candidate = built(replace(evidence, task_context=context))
    current = replace(evidence, task_context=context)
    ca.apply_actions(adapter, context, [action(current, candidate)], [candidate], decision_id="after_old",
                     selected_launches=[launch(candidate)])
    assert adapter.ledger.read()["paused_routes"] == {"fake_generator": True}  # kept as recorded, never rewritten


def test_new_decisions_write_no_paused_routes(campaign):
    adapter, evidence = campaign
    _, candidate = built(evidence)
    ca.apply_actions(adapter, evidence.task_context, [action(evidence, candidate)], [candidate], decision_id="d",
                     selected_launches=[launch(candidate)])
    assert "paused_routes" not in adapter.ledger.read()


def test_old_decisions_with_removed_verbs_still_read(campaign):
    from trex.decision_memory import episodes
    adapter, evidence = campaign
    old = _removed(evidence, "pause_route")

    def record(state):
        state["paused_routes"] = {"proteinmpnn_redesign": True}
        state.setdefault("scientific_decisions", {})["old"] = {
            "payload_sha256": "0" * 64, "approved_candidate_ids": [], "launch_expectations": {}, "actions": [old],
            "snapshot_id": evidence.task_context["snapshot_id"],
            "responses": {old["request_id"]: {"route": "proteinmpnn_redesign", "paused": True, "released_unstarted": []}}}
    adapter.ledger._mutate("fixture_old_decision", {}, record)
    state = adapter.ledger.read()
    capsules, _ = episodes(adapter.origin, state, adapter.ledger.summary(), [], target_profile=adapter.target_profile,
                           evaluator=adapter.evaluator)
    capsule = next(c for c in capsules if c["decision_id"] == "old")
    assert capsule["actions"][0]["action"] == "pause_route"
    runtime.project(adapter, replace(evidence, task_context={}))  # the next decision's context still builds
