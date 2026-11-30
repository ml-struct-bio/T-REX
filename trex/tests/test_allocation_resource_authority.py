"""Paused or replaced allocations cannot admit/dispatch resources; facts still settle."""
from trex.decision_rule_profiles import a5x_decision_rules
from dataclasses import replace
from types import SimpleNamespace
import time

import pytest

from trex.execution import allocation_accounting as aa
from trex.execution.control_actions import ActionRejected, apply_actions
from trex.execution.tranches import TrancheLedger, generation_block_reason
from trex.identity import digest, RecordRef, archive_uuid
from trex.observations import ledger as observations
from trex.tests.fixtures.sequence_tranches import make_ledger, reserve, row
from trex.tests.fixtures.campaign_control import campaign, bridge, built, action, launch
from trex.execution import campaign_runtime as runtime


def bind(ledger, *, clock=None, start=None):
    clock = time.time() if clock is None else clock
    start = clock - 1 if start is None else start
    return aa.begin(SimpleNamespace(ledger=ledger), max_wall_h=2.5,
        worker_gpu_count=4, allocated_gpu_count=4, deadline=clock + 600, now=clock,
        job_id="501", reader=lambda identity: {"job_id": identity, "start": start,
            "end": None, "allocated_gpu_count": 4, "state": "RUNNING"})


@pytest.fixture
def resources(tmp_path):
    ledger = make_ledger(tmp_path)
    ledger.configure_ph({"gpu_h": .5, "cpu_core_h": 8., "total_cpu_core_h": 16., "max_gpu_fraction": .05},
                        L_cpu_threads=4)
    reserve(ledger)
    frozen = row(ledger, 0)
    ledger.offer("g", rows=[frozen])
    oid = next(iter(ledger.read()["obligations"]))

    def add(state):
        return observations.add(state, request_key=digest("advisory"), kind="fixture",
            protocol_id="fixture", protocol_spec_sha256=digest("protocol"),
            molecule_key=frozen["molecule_key"], batch_id="g", input_ref=frozen["source_ref"],
            frozen=frozen["frozen_input"], request_identity={"fixture": True},
            execution_family="observation_af2", attempt_cap_gpu_h=.01, max_attempts=2,
            barrier_contract="advisory_non_blocking", alias="fixture", request={})[0]
    advisory = ledger._mutate("fixture_advisory", {}, add)
    value = bind(ledger)
    return ledger, oid, advisory, value


def invalidate(ledger, mode, value):
    if mode == "paused":
        aa.pause(SimpleNamespace(ledger=ledger), reason="interruption")
        return ledger
    reopened = TrancheLedger(ledger.root)
    bind(reopened, start=ledger.read()["allocation_accounting"]["allocations"][value["current"]]["start"])
    return reopened


@pytest.mark.parametrize("mode", ["paused", "replaced"])
@pytest.mark.parametrize("operation", ["reserve", "native", "canonical", "advisory", "tail", "idle", "auxiliary", "canary"])
def test_invalid_owner_refuses_resource_transitions_without_mutation(resources, mode, operation):
    ledger, oid, advisory, value = resources
    invalidate(ledger, mode, value)
    before = ledger.read()
    calls = {
        "reserve": lambda: reserve(ledger, "next"),
        "native": lambda: ledger.dispatch_generation("g", token="native"),
        "canonical": lambda: ledger.claim_evaluation(oid, token="canonical"),
        "advisory": lambda: observations.claim(ledger, advisory, token="advisory"),
        "tail": lambda: ledger.evaluate_more("g", request_id="tail"),
        "idle": lambda: ledger.idle_backfill(strict_receipts=set()),
        "auxiliary": lambda: ledger.reserve_ph_auxiliary(charge_id="prep", kind="center_preparation",
            job_id="prep", gpu_h=0, cpu_core_h=.1, receipt_sha256=digest("prep"), basis="fixture"),
        "canary": lambda: ledger.claim_canary("future", token="canary"),
    }
    with pytest.raises(ValueError, match="Allocation authority"):
        calls[operation]()
    assert ledger.read() == before


def test_new_owner_dispatches_original_queues_once_and_preserves_approval(resources):
    ledger, oid, advisory, value = resources
    before = ledger.read()
    aa.pause(SimpleNamespace(ledger=ledger), reason="interruption")
    reopened = TrancheLedger(ledger.root)
    bind(reopened, start=before["allocation_accounting"]["allocations"][value["current"]]["start"])
    assert reopened.read()["batches"] == before["batches"]
    assert reopened.read()["obligations"] == before["obligations"]
    reopened.dispatch_generation("g", token="native")
    assert reopened.claim_evaluation(oid, token="canonical") == 1
    assert observations.claim(reopened, advisory, token="advisory") == 1
    with pytest.raises(ValueError, match="already claimed"):
        reopened.dispatch_generation("g", token="native-again")
    with pytest.raises(ValueError, match="not claimable"):
        reopened.claim_evaluation(oid, token="canonical-again")
    with pytest.raises(ValueError, match="not claimable"):
        observations.claim(reopened, advisory, token="advisory-again")
    after = reopened.read()
    assert len(after["obligations"][oid]["attempts"]) == 1
    assert len(after["advisory_observations"][advisory]["attempts"]) == 1
    batch_before, batch_after = before["batches"]["g"], after["batches"]["g"]
    assert batch_after["cap_gpu_h"] == batch_before["cap_gpu_h"]
    assert batch_after["lease_expires_at"] == pytest.approx(
        batch_before["lease_expires_at"] + batch_after["lease_queue_shift_s"])


@pytest.mark.parametrize("mode", ["paused", "replaced"])
def test_old_owner_can_settle_real_costs_and_explicit_operator_stop(resources, mode):
    ledger, oid, advisory, value = resources
    ledger.claim_evaluation(oid, token="measured")
    ledger.reserve_ph_auxiliary(charge_id="prep", kind="center_preparation", job_id="prep", gpu_h=0,
        cpu_core_h=.1, receipt_sha256=digest("reserved"), basis="fixture")
    invalidate(ledger, mode, value)
    ledger.charge_generation("g", cumulative_gpu_h=.01, final=True, full_launch_evaluation=a5x_decision_rules())
    ledger.finish_evaluation(oid, token="measured", cumulative_gpu_h=.005,
        receipt_ref=RecordRef(archive_uuid(ledger.root), "receipt", "measured", digest("measured")).to_dict(),
        evaluation_key=digest("features"))
    ledger.settle_ph_auxiliary("prep", gpu_h=0, cpu_core_h=.05,
        receipt_sha256=digest("measured"), basis="measured")
    ledger.stop_generation(request_id="operator", evidence_sha256=digest("operator stop"))
    state = ledger.read()
    assert state["scientific_stop_requested"]
    assert state["obligations"][oid]["status"] == "complete"
    assert state["ph_auxiliary_costs"]["prep"]["status"] == "charged"
    assert state["spent_gpu_h"] == pytest.approx(.015)


def test_summary_appends_only_derived_allocation_facts_and_keeps_historical_shape(tmp_path):
    ledger = make_ledger(tmp_path)
    historical = ledger.summary()
    assert "allocation_accounting" not in historical
    bind(ledger)
    value = ledger.summary()
    assert {key: value[key] for key in historical} == historical | {"revision": value["revision"]}
    facts = value["allocation_accounting"]
    assert set(facts) == {"status", "budget_gpu_h", "allocated_gpu_h", "remaining_gpu_h", "elapsed_wall_h",
        "allocated_gpu_count", "worker_gpu_count", "deadline", "provisional"}
    assert facts["budget_gpu_h"] == 10
    assert "allocations" not in facts and "current" not in facts
    aa.pause(SimpleNamespace(ledger=ledger), reason="interruption")
    assert generation_block_reason(ledger.read()) == "allocation_paused"


def test_context_from_before_begin_or_resume_cannot_approve_or_replay(campaign):
    adapter, evidence = campaign
    _, candidate = built(evidence)
    bind(adapter.ledger)
    before = adapter.ledger.read()
    with pytest.raises(ActionRejected, match="allocation authority"):
        apply_actions(adapter, evidence.task_context, [action(evidence, candidate)], [candidate],
            decision_id="before-begin", selected_launches=[launch(candidate)])
    assert adapter.ledger.read() == before
    evidence = replace(evidence, task_context=runtime.project(adapter, evidence, slots=2))
    _, candidate = built(evidence)
    args = (adapter, evidence.task_context, [action(evidence, candidate)], [candidate])
    first = apply_actions(*args, decision_id="approved", selected_launches=[launch(candidate)])
    assert list(first) == [candidate.candidate_id]
    aa.pause(adapter, reason="interruption")
    before = adapter.ledger.read()
    with pytest.raises(ActionRejected, match="paused"):
        apply_actions(*args, decision_id="approved", selected_launches=[launch(candidate)])
    assert adapter.ledger.read() == before
    current = before["allocation_accounting"]
    bind(adapter.ledger, start=current["allocations"][current["current"]]["start"])
    before = adapter.ledger.read()
    with pytest.raises(ActionRejected, match="allocation authority"):
        apply_actions(*args, decision_id="approved", selected_launches=[launch(candidate)])
    assert adapter.ledger.read() == before


def test_calibration_admission_cannot_use_a_paused_owner(resources, monkeypatch):
    from trex.proton import tau_calibration
    ledger, oid, _, _ = resources
    aa.pause(SimpleNamespace(ledger=ledger), reason="interruption")
    monkeypatch.setattr(tau_calibration, "_request", lambda *args: ({}, digest("repeat"), {}))
    before = ledger.read()
    with pytest.raises(ValueError, match="paused"):
        tau_calibration._admit_member(SimpleNamespace(ledger=ledger),
            {"obligation_id": oid, "member_id": "member"}, [1])
    assert ledger.read() == before


def test_paused_canary_cannot_reserve_or_claim_then_resumes_once(tmp_path):
    ledger = make_ledger(tmp_path)
    value = bind(ledger)
    ledger._mutate("fixture_outage", {}, lambda state: state.update(
        evaluator_health="degraded", evaluator_degraded={"since": time.time()}))
    inputs = {key: "fixture" for key in ("path", "file_sha256", "reference_path", "reference_sha256")}
    aa.pause(SimpleNamespace(ledger=ledger), reason="interruption")
    before = ledger.read()
    with pytest.raises(ValueError, match="paused"):
        ledger.request_evaluator_canary(canary_input=inputs, min_interval_s=0, max_per_outage=None)
    assert ledger.read() == before
    reopened = TrancheLedger(ledger.root)
    bind(reopened, start=before["allocation_accounting"]["allocations"][value["current"]]["start"])
    canary = reopened.request_evaluator_canary(canary_input=inputs, min_interval_s=0, max_per_outage=None)
    assert canary["status"] == "queued"
    aa.pause(SimpleNamespace(ledger=reopened), reason="second interruption")
    with pytest.raises(ValueError, match="paused"):
        reopened.claim_canary(canary["canary_id"], token="canary")
    current = TrancheLedger(ledger.root)
    bind(current, start=before["allocation_accounting"]["allocations"][value["current"]]["start"])
    assert current.claim_canary(canary["canary_id"], token="canary") == 1
    assert len(current.read()["evaluator_canaries"][canary["canary_id"]]["attempts"]) == 1


def test_deferred_tail_remains_pending_while_paused_and_admits_once_on_resume(tmp_path, monkeypatch):
    # An explicit deferred tail only; the ``a5x_decision_rules`` profile adds an automatic full-launch
    # tail (test_tranches_full_launch_evaluation), so this runs under target_frame_campaign.
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    from trex.tests.fixtures.sequence_tranches import drain
    ledger = make_ledger(tmp_path)
    value = bind(ledger)
    reserve(ledger, native_max_outputs=1)
    ledger.offer("g", rows=[row(ledger, 0), row(ledger, 1)])
    ledger.charge_generation("g", cumulative_gpu_h=0, final=True, full_launch_evaluation=a5x_decision_rules())
    drain(ledger)
    request = {"kind": "count", "request_id": "deferred", "requested": 1}
    ledger._mutate("fixture_deferred", {}, lambda state: TrancheLedger._defer_tail(state, "g", request))
    aa.pause(SimpleNamespace(ledger=ledger), reason="interruption")
    before = ledger.read()
    with pytest.raises(ValueError, match="paused"):
        ledger.admit_deferred_tails()
    assert ledger.read() == before
    reopened = TrancheLedger(ledger.root)
    bind(reopened, start=before["allocation_accounting"]["allocations"][value["current"]]["start"])
    outcome = reopened.admit_deferred_tails()["deferred"]
    assert outcome["status"] == "admitted" and outcome["admitted"] == 1
    assert reopened.admit_deferred_tails() == {}
    assert len(reopened.read()["obligations"]) == 2
