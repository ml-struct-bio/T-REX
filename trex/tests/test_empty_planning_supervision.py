"""An empty planning turn can skip supervision only while no decision is due."""
import pytest

from trex import live_tick
from trex.execution.active_work import waiting_for_first_results
from trex.schemas import LLMCallRecord, PlannerOutput, SupervisorDecision
from trex.tests.fixtures.current_role_record_delivery import ready_current_campaign  # noqa: F401


def test_empty_planner_retry_skips_only_the_supervisor(ready_current_campaign, monkeypatch):
    adapter, _, _, _ = ready_current_campaign
    attempts = []

    def invalid(evidence, **kwargs):
        attempts.append(kwargs.get("attempt", 0))
        return PlannerOutput(False, False, "schema_fail:card[0]:action_families_empty",
                             [], "waiting", "{}", {"resolved_model_status": "verified"})

    monkeypatch.setattr(live_tick, "call_planner", invalid)
    monkeypatch.setattr(live_tick, "call_supervisor", lambda *a, **kw: pytest.fail("no decision to make"))
    summary = live_tick.run_live_tick(adapter.archive, adapter.target, tick_id="empty",
        tick_id_int=2, elapsed_wall_h=.01, remaining_wall_h=1, available_slots_override=1)
    assert attempts == [0, 1]
    record, = [r for r in adapter.archive.iter_records(LLMCallRecord) if r.role == "supervisor"]
    assert record.provider_usage["invoked"] is False and record.latency_s == 0
    assert record.provider_usage["call_outcome"] == "not_invoked" and not record.fallback_triggered
    decision, = adapter.archive.iter_records(SupervisorDecision)
    assert not decision.fallback_used and not decision.candidate_decisions
    assert summary["selector"]["source"] == "system"
    assert summary["selector"]["stop_reason"] == "no_decision_required"
    assert summary["selector"]["n_launched"] == 0


def test_review_or_evaluation_opportunities_keep_the_call():
    work = {"state": "claimed", "started_at": 100, "termination_starts_at": 500, "finals_so_far": 0}
    active = {"items": {"A": work}, "review_due_batch_ids": []}
    context = {"review_scope": "drained_tranche_planning", "input_rows": [],
               "subjects": {"batches": [{"local_id": "A"}]}, "leases": {"A": {"next_review_after_s": 200}},
               "active_work": active}
    assert waiting_for_first_results(context, now=150)
    assert not waiting_for_first_results(context, now=300)
    assert not waiting_for_first_results({**context, "input_rows": [{"ref": "R1"}]}, now=150)
    assert not waiting_for_first_results({**context, "leases": {}}, now=150)
    assert not waiting_for_first_results({**context, "active_work": {**active, "review_due_batch_ids": ["A"]}}, now=150)
    for change in ({"termination_starts_at": 250}, {"lease_alert": {"kind": "end_only_without_finals"}},
                   {"finals_so_far": 1}, {"native_progress": {"status": "observed"}}):
        assert not waiting_for_first_results(
            {**context, "active_work": {**active, "items": {"A": {**work, **change}}}}, now=150)
