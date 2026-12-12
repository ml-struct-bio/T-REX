"""Persistence, priority and exact STOP targets for the funded candidate pool."""
from dataclasses import replace
import sqlite3

import pytest

from trex import decision_rule_profiles
from trex.execution import campaign_runtime as runtime
from trex.execution import control_actions as ca
from trex.execution import ledger_store
from trex.execution.ready_pool import ReadyPool
from trex.identity import digest
from trex.schemas import ActionCandidate, CandidateDecision, HypothesisCard
from trex.tests.fixtures.campaign_control import action, built, campaign  # noqa: F401
from trex.tests.fixtures.controller_standby_launches import _supervisor, _two_ranked
from trex.tests.fixtures.observations_request_lifecycle import obs  # noqa: F401
from trex.tests.fixtures.tranche_controller import bridge  # noqa: F401


def offer(origin, cid, rank, *, tier="continued"):
    context = {"snapshot_id": "snapshot-" + origin, "subject_watermark": {"ledger_revision": 12},
               "current_time_unix": 100.0}
    context["context_sha256"] = digest(context)
    grant = {"gpu_h": 0.1, "lease_expires_at": 160.0, "next_review_after_s": 30.0}
    candidate = ActionCandidate(cid, [], None, "fixture", {})
    decision = CandidateDecision(cid, "explore", ["evidence"], rank, "reviewed",
                                 **({"startup_grant": grant} if tier == "ranked" else {}))
    return ca.StandbyLaunch(tick_id=origin, decision_id="tick:" + origin, context=context,
                            action={"resource_increment": grant} if tier == "continued" else None,
                            candidate=candidate, decision=decision, tier=tier,
                            source_hypotheses=(HypothesisCard("h", 1, "original card", []),))


def publish(pool, offers):
    signature = pool.stage(offers)
    pool.recover({"scientific_decisions": {offers[0].decision_id: {"ready_pool_sha256": signature}}})


def test_mixed_decisions_prioritize_tier_recency_and_rank(tmp_path):
    old = [offer("older", "a", 2), offer("older", "b", 1, tier="ranked"), offer("older", "c", 3)]
    new = [offer("newer", "d", 3), offer("newer", "e", 2), offer("newer", "f", 1, tier="ranked"),
           offer("newer", "a", 4, tier="ranked")]
    pool = ReadyPool(tmp_path)
    assert not pool and not pool.path.exists()
    publish(pool, old)
    publish(ReadyPool(tmp_path), new)
    pool.refresh()
    expected = [new[1], new[0], old[0], old[2], new[2], old[1]]
    assert pool.subjects() == tuple((item.decision_id, item.candidate.candidate_id) for item in expected)
    with sqlite3.connect(pool.path) as db:
        assert db.execute("SELECT count(*) FROM origins WHERE shared IS NOT NULL").fetchone() == (2,)
    for item in expected:
        restored = ReadyPool(tmp_path)
        assert restored.first() == item
        restored.discard(item)
    publish(pool, old)
    publish(pool, new)
    assert not pool
    with sqlite3.connect(pool.path) as db:
        assert db.execute("SELECT count(*) FROM origins WHERE shared IS NOT NULL").fetchone() == (0,)


def test_reoffering_same_id_upgrades_ranked_grant_once(tmp_path):
    pool = ReadyPool(tmp_path)
    ranked = offer("early", "same", 1, tier="ranked")
    explicit = offer("late", "same", 3)
    publish(pool, [ranked])
    publish(pool, [explicit])
    pool.discard(ranked)  # a concurrent collector acknowledging an older offer
    assert len(pool) == 1 and pool.first() == explicit
    publish(pool, [ranked])  # replay cannot change the active choice
    assert pool.first() == explicit


def test_concurrent_publication_waits_until_controller_collects_and_refreshes(tmp_path):
    reader = ReadyPool(tmp_path)
    first, second = [offer("old", cid, rank) for rank, cid in enumerate(("a", "b"), 1)]
    publish(reader, [first, second])
    writer = ReadyPool(tmp_path)
    publish(writer, [offer("in-flight", "c", 1)])
    assert reader.first() == first
    reader.discard(first)
    assert reader.first() == second
    writer.discard(second)  # the last offer visible to this reader has disappeared
    assert reader.first() is None and not reader
    reader.refresh()
    assert reader.first().candidate.candidate_id == "c"


def test_old_allocation_is_pruned_and_new_authority_can_offer_again(tmp_path):
    pool = ReadyPool(tmp_path)
    old = offer("old", "a", 1)
    publish(pool, [old])
    state = {"allocation_accounting": {"status": "active", "authority_revision": 13}, "revision": 15}
    assert pool.prune(state) == 1
    publish(pool, [old])
    assert not pool
    fresh = offer("new", "a", 1)
    context = {**fresh.context, "subject_watermark": {"ledger_revision": 14}}
    context["context_sha256"] = digest({k: v for k, v in context.items() if k != "context_sha256"})
    publish(pool, [replace(fresh, context=context)])
    assert pool.prune(state, now=1000) == 0  # waiting does not consume the worker's lease
    assert pool.prune({**state, "allocation_deadline_epoch": 999}, now=1000) == 1


def test_recovery_after_commit_before_ack_uses_ledger_batch(obs, monkeypatch):
    monkeypatch.setattr(decision_rule_profiles, "a5x_decision_rules", lambda: True)
    adapter, evidence, first, extra, proposals, decisions, result = _two_ranked(obs)
    (item,) = ca.standby_launches(result, _supervisor(proposals, decisions), [first, extra],
                                  context=evidence.task_context, tick_id="t", decision_id="tick:t", limit=3)
    pool = ReadyPool(adapter.archive.root)
    publish(pool, [item])
    committed = ca.apply_standby(adapter, pool.first())  # crash before controller acknowledges
    state = adapter.ledger.read()
    assert state["batches"][extra.candidate_id]["approved_launch"]["launch_id"] == committed.launch_id
    after_crash = ReadyPool(adapter.archive.root)
    assert after_crash.prune(state) == 1
    publish(after_crash, [item])
    assert not after_crash


@pytest.mark.parametrize("control_only", [False, True])
def test_stop_and_reprojection_preserve_mixed_origins(obs, monkeypatch, control_only):
    monkeypatch.setattr(decision_rule_profiles, "a5x_decision_rules", lambda: True)
    adapter, evidence = obs
    pending = (("tick:new", "a"), ("tick:old:r1", "b"))
    context = runtime.project(adapter, replace(evidence, task_context={}), control_only=control_only, standby=pending)
    assert context["subjects"]["standby_decision_ids"] == {"a": "tick:new", "b": "tick:old:r1"}
    review = ca.refreshed_context(adapter, replace(evidence, task_context=context))
    assert review.task_context["subjects"]["standby_decision_ids"] == dict((cid, did) for did, cid in pending)
    stop = action(review, None, verb="stop", kind="candidate", local="b")
    ca.apply_actions(adapter, review.task_context, [stop], [], decision_id="control:mixed")
    state = adapter.ledger.read()
    assert list(state["standby_stops"]) == ["tick:old:r1:standby:b"]
    refreshed = ca.refreshed_context(adapter, review)
    assert ca.standby_view(refreshed.task_context)["decision_ids"] == {"a": "tick:new"}


@pytest.mark.parametrize(("code", "removed"), [("method_unavailable", 1), ("barrier_blocked", 0)])
def test_recovery_prunes_only_terminal_refusals(obs, monkeypatch, code, removed):
    monkeypatch.setattr(decision_rule_profiles, "a5x_decision_rules", lambda: True)
    adapter, evidence, first, extra, proposals, decisions, result = _two_ranked(obs)
    (item,) = ca.standby_launches(result, _supervisor(proposals, decisions), [first, extra],
                                  context=evidence.task_context, tick_id="t", decision_id="tick:t", limit=3)
    pool = ReadyPool(adapter.archive.root)
    publish(pool, [item])
    error = ca.ActionRejected(code, "Recorded standby refusal",
                              decision_id=ca.standby_commit_id(item.decision_id, extra.candidate_id))
    ca.record_rejections(adapter, ca.rejection_rows(adapter, item.context, error, role="supervisor",
                         stage="transaction", decision_id=error.decision_id, attempt=0))
    after_crash = ReadyPool(adapter.archive.root)
    assert after_crash.prune(adapter.ledger.read()) == removed
    assert bool(after_crash) == (removed == 0)


@pytest.mark.parametrize("ledger_write_fails", [True, False])
def test_interruption_between_offer_preparation_and_publication(obs, monkeypatch, ledger_write_fails):
    """Only the ledger decides whether a staged decision survived the interrupted handoff."""
    from trex.execution import tranches
    monkeypatch.setattr(decision_rule_profiles, "a5x_decision_rules", lambda: True)
    adapter, evidence = obs
    _, candidate = built(evidence)
    cid = candidate.candidate_id
    decision = CandidateDecision(cid, "explore", ["evidence"], 1, "ranked")
    sup = _supervisor([action(evidence, candidate)], [decision])
    source = "tick:interrupt"
    staged = []
    pool = ReadyPool(adapter.archive.root)

    def prepare(result):
        staged.extend(ca.standby_launches(result, sup, [candidate], context=evidence.task_context,
                                          tick_id="interrupt", decision_id=source, limit=1))
        return pool.stage(staged)

    def commit():
        return ca.apply_actions(adapter, evidence.task_context, sup.actions, [], decision_id=source,
                                ranked_candidate_ids=[cid], candidate_decisions=[decision], stage_ready=prepare)

    if ledger_write_fails:
        with monkeypatch.context() as scoped:
            def fail_write(*args):
                raise OSError("injected crash between preparing the offers and writing the ledger")
            scoped.setattr(ledger_store, "_append_journal", fail_write)
            with pytest.raises(OSError, match="injected crash"):
                commit()
    else:
        commit()  # Simulate process death before the collector promotes the staged offer.

    (item,) = staged
    with sqlite3.connect(pool.path) as db:
        assert db.execute("SELECT count(*) FROM origins WHERE staged IS NOT NULL").fetchone() == (1,)
    restarted = ReadyPool(adapter.archive.root)
    assert restarted.first() is None
    state = adapter.ledger.read()
    restarted.recover(state)
    if ledger_write_fails:
        assert not restarted and source not in state.get("scientific_decisions", {})
        with pytest.raises(ca.ActionRejected) as error:
            ca.apply_standby(adapter, item)
        assert error.value.code == "standby_source_mismatch"
        assert cid not in adapter.ledger.read()["batches"]
    else:
        assert state["scientific_decisions"][source]["ready_pool_sha256"]
        assert restarted.first() == item
        assert ca.apply_standby(adapter, restarted.first()).candidate_id == cid
        assert restarted.prune(adapter.ledger.read()) == 1
