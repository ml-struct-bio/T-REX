from trex.tests.fixtures.cutoff_deadline import bind_deadline
import json
import time
from types import SimpleNamespace
from dataclasses import replace

import pytest

from trex.execution import cutoff
from trex.execution.control_actions import apply_actions, ActionRejected
from trex.tests.fixtures.campaign_control import campaign, bridge, built, action, launch
from trex.tests.fixtures.tranche_loop_async import harness, _finish


from trex.tests.fixtures.decision_rule_profiles_shared_rules import structural_rules  # noqa: F401
from trex.tests.fixtures.simple_controller_cutoff import queued_evaluation  # noqa: F401


def test_clock_cannot_extend_across_restart_and_close_preserves_pending(campaign, bridge, monkeypatch):
    adapter, evidence = campaign
    queued_evaluation(bridge)
    deadline = time.time() + 3600
    assert bind_deadline(adapter.ledger, deadline) == deadline
    assert bind_deadline(adapter.ledger, deadline + 3600) == deadline
    adapter.config["completion_policy"] = cutoff.POLICY
    _, c = built(evidence)
    before = adapter.ledger.read()
    receipt = cutoff.close(adapter, deadline=deadline, reason="fixture_normal_end")
    assert receipt["status"] == "closed"
    assert receipt["canonical_statuses"].get("queued")
    after = adapter.ledger.read()
    assert {k: v["status"] for k, v in after["obligations"].items()} == {
        k: v["status"] for k, v in before["obligations"].items()}
    assert after["batches"]["pending-native"]["charged_gpu_h"] == before["batches"]["pending-native"]["charged_gpu_h"]
    assert cutoff.read(adapter.archive.root) == receipt
    with pytest.raises(ValueError, match="closed"):
        bind_deadline(adapter.ledger, deadline + 7200)
    with pytest.raises(ActionRejected, match="execution closed"):
        apply_actions(adapter, evidence.task_context, [action(evidence, c)], [c],
                      decision_id="late", selected_launches=[launch(c)])
    assert c.candidate_id not in adapter.ledger.read()["batches"]
    assert cutoff.read(adapter.archive.root) == receipt  # rejection cannot rewrite the fixed corpus
    (adapter.archive.root / "result_records.jsonl").write_text("changed\n")
    assert cutoff.read(adapter.archive.root)["status"] == "inputs_changed_after_cutoff"


def test_deadline_rechecked_inside_scientific_commit(campaign, monkeypatch):
    adapter, evidence = campaign
    _, c = built(evidence)
    monkeypatch.setenv("TREX_PLANNING_DEADLINE_EPOCH", str(time.time() - 1))
    before = adapter.ledger.read()
    with pytest.raises(ActionRejected, match="execution closed"):
        apply_actions(adapter, evidence.task_context, [action(evidence, c)], [c],
                      decision_id="too-late", selected_launches=[launch(c)])
    assert adapter.ledger.read() == before


def test_final_su_can_be_final_for_cutoff_with_pending_measurements(tmp_path, monkeypatch):
    from trex.tests.fixtures.final_su import _archive
    from trex import final_su
    cluster, _ = _archive(tmp_path, monkeypatch, su_tm=0.6)
    (tmp_path / "archive" / "tranche_controller_config.json").write_text(json.dumps({
        "completion_policy": cutoff.POLICY, "observation_profile": "canonical_af2_binder_aligned"}))
    monkeypatch.setattr(final_su, "_ledger_state", lambda run: ({"obligations": {"o": "queued"}}, True, {}))
    receipt = {"schema": cutoff.SCHEMA, "status": "closed", "canonical_statuses": {"queued": 1},
               "inputs": cutoff.inputs(tmp_path / "archive")}
    from trex.identity import digest
    receipt["sha256"] = digest(receipt)
    (tmp_path / "archive" / cutoff.FILE).write_text(json.dumps(receipt))
    out = final_su.compute(tmp_path, foldseek_binary="foldseek", cluster=cluster)
    assert out["status"] == "final_at_cutoff" and out["su"] == 2
    assert out["drain"]["admitted_L_outstanding"] is True
    assert out["allocation_cutoff"]["canonical_statuses"] == {"queued": 1}
    assert final_su.status_warning(out) is None
    (tmp_path / "archive" / "result_records.jsonl").write_text("new row\n")
    out = final_su.compute(tmp_path, foldseek_binary="foldseek", cluster=cluster)
    assert out["status"] == "provisional_cutoff"


def test_new_export_gate_accepts_cutoff_not_fake_drained(campaign, bridge, capsys):
    from trex.campaign_entry import drain_status
    adapter, _ = campaign
    queued_evaluation(bridge)
    run = adapter.archive.root.parent
    (run / "controller_config.json").write_text(json.dumps({"completion_policy": cutoff.POLICY}))
    assert drain_status(SimpleNamespace(run=run)) == 3
    receipt = cutoff.close(adapter, deadline=time.time(), reason="cutoff")
    assert drain_status(SimpleNamespace(run=run)) == 0
    assert receipt["canonical_statuses"].get("queued")
    assert not (run / "post").exists()


def test_claimed_work_cannot_be_called_closed(campaign, bridge):
    adapter, _ = campaign
    queued_evaluation(bridge)
    def make_running(state):
        obligation = next(iter(state["obligations"].values()))
        obligation["status"] = "running"
    adapter.ledger._mutate("fixture_running", {}, make_running)
    receipt = cutoff.close(adapter, deadline=time.time(), reason="fixture")
    assert receipt["status"] == "unresolved_workers"
    assert receipt["unresolved_workers"]["canonical"]
    assert cutoff.read(adapter.archive.root)["status"] == "unresolved_workers"


def test_async_decision_after_loop_exit_cannot_reserve(harness, campaign, bridge, monkeypatch):
    from trex import controller
    adapter, evidence = campaign
    queued_evaluation(bridge)
    _, candidate = built(evidence)
    errors = []
    def delayed_tick(*args, **kwargs):
        assert harness.release.wait(10)
        try:
            apply_actions(adapter, evidence.task_context, [action(evidence, candidate)], [candidate],
                          decision_id="late-async", selected_launches=[launch(candidate)])
        except ActionRejected as exc:
            errors.append(str(exc))
        return {"planner": {"valid": False}, "supervisor": {"valid": False}}
    monkeypatch.setattr(controller, "run_live_tick", delayed_tick)
    monkeypatch.setenv("TREX_PLANNING_DEADLINE_EPOCH", str(time.time() + 3600))
    loop = harness.make("async", iterations=1)
    loop.tranches.config["completion_policy"] = cutoff.POLICY
    try:
        loop.run()  # Leaves an in-flight decision; closes dispatch before cleanup.
    finally:
        harness.release.set()
        _finish(loop)
    assert errors and "execution closed" in errors[0]
    assert candidate.candidate_id not in adapter.ledger.read()["batches"]
    receipt = cutoff.close(adapter, deadline=time.time(), reason="fixture")
    assert receipt["status"] == "closed" and receipt["canonical_statuses"].get("queued")


@pytest.mark.parametrize("finishes", [True, False])
def test_cutoff_settles_candidate_writer_or_reports_unresolved(harness, campaign, monkeypatch, finishes):
    import threading
    adapter, evidence = campaign
    _, candidate = built(evidence)
    loop = harness.make("async")
    loop.archive, loop.target, loop.tranches = adapter.archive, adapter.target, adapter
    run = adapter.archive.root.parent
    (run / "controller_config.json").write_text(json.dumps({"completion_policy": cutoff.POLICY}))
    release = threading.Event()
    started = threading.Event()

    def decision():
        started.set()
        assert release.wait(5)
        adapter.archive.append(candidate)
        return {"candidate": candidate.candidate_id}

    job = {"tick_id": "late-planner", "result_count_at_start": 3}
    loop.runner.start(job, decision)
    assert started.wait(1)
    # The provider completes while cleanup waits, or exceeds the allocation.
    timer = threading.Timer(.05, release.set) if finishes else None
    if timer:
        timer.start()
    try:
        deadline = time.time() + (60 if finishes else 0)
        receipt = loop.close_allocation(deadline=deadline, reason="fixture")
        assert receipt["status"] == ("closed" if finishes else "unresolved_decision")
        assert (receipt["unresolved_decision"] is None) == finishes
        if finishes:
            assert any(c.candidate_id == candidate.candidate_id
                       for c in adapter.archive.iter_records(type(candidate)))
            assert cutoff.read(adapter.archive.root) == receipt
        else:
            from trex.campaign_entry import drain_status
            assert receipt["unresolved_decision"] == {"tick_id": "late-planner"}
            assert loop.runner.job == {"tick_id": "late-planner", "result_count_at_start": 3}
            assert cutoff.read(adapter.archive.root) == receipt
            assert drain_status(SimpleNamespace(run=run)) != 0
    finally:
        release.set()
        _finish(loop)
        if timer:
            timer.join()
    # A late unresolved writer can invalidate a provisional receipt, never a final one.
    assert (cutoff.read(adapter.archive.root)["status"] == "closed") == finishes


def test_decision_join_obeys_shortened_allocation_deadline(monkeypatch):
    import threading
    from trex.controller import _DecisionRunner
    runner = _DecisionRunner(asynchronous=True)
    release = threading.Event()
    runner.start({"tick_id": "unfinished"}, lambda: release.wait(5))
    monkeypatch.setenv("TREX_ALLOCATION_DEADLINE_EPOCH", str(time.time() - 1))
    try:
        start = time.monotonic()
        runner.join_until(time.time() + 60)
        assert time.monotonic() - start < 1
        assert runner.busy and runner.collect() is None
    finally:
        release.set()
        runner._thread.join(5)


def test_approved_candidate_at_deadline_is_never_started_or_charged(campaign, structural_rules, monkeypatch):
    adapter, evidence = campaign
    _, candidate = built(evidence)
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    apply_actions(adapter, evidence.task_context, [action(evidence, candidate)], [candidate],
                  decision_id="last-approval", selected_launches=[launch(candidate)])
    bid = candidate.candidate_id
    deadline = bind_deadline(adapter.ledger, now + 1)
    before = adapter.ledger.summary()
    now = deadline
    starts = []
    with pytest.raises(ValueError, match="No native worker time remains"):
        adapter.guarded_dispatch(candidate, lambda: starts.append(bid))
    assert not starts
    receipt = cutoff.finish(adapter, deadline=deadline, reason="budget_exhausted", budget_exhausted=True)
    assert receipt["status"] == "closed"
    after = adapter.ledger.summary()
    assert after["batches"][bid]["dispatch_state"] == "cancelled"
    assert adapter.ledger.read()["batches"][bid]["charged_gpu_h"] == 0
    assert after["spent_gpu_h"] == before["spent_gpu_h"]
    assert after["reserved_gpu_h"] < before["reserved_gpu_h"]
    assert cutoff.finish(adapter, deadline=deadline, reason="budget_exhausted", budget_exhausted=True) == receipt
    assert adapter.ledger.summary()["reserved_gpu_h"] == after["reserved_gpu_h"]
