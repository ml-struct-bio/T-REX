"""Pause/final decisions preserve pending work and share one allocation authority."""
import time

import pytest

from trex.execution import cutoff
from trex.identity import digest
from trex.tests.fixtures.tranche_controller import bridge
from trex.tests.fixtures.simple_controller_cutoff import queued_evaluation


def tracked_pause(bridge, monkeypatch):
    """Isolate lifecycle policy; allocation module's own tests own its accounting."""
    from trex.execution import allocation_accounting
    adapter, _, _ = bridge
    clock = time.time()
    allocation_accounting.begin(adapter, max_wall_h=2.5, worker_gpu_count=4, allocated_gpu_count=4,
        deadline=clock + 600, now=clock, job_id="501", reader=lambda identity: {
            "job_id": identity, "start": clock - 1, "end": None,
            "allocated_gpu_count": 4, "state": "RUNNING"})
    calls = []

    def pause_owner(adapter_, *, reason):
        assert adapter_ is adapter
        calls.append(reason)
        adapter.ledger._mutate("fixture_pause", {"reason": reason},
            lambda state: state["allocation_accounting"].update(status="paused", reason=reason))
        return allocation_accounting.summary(adapter.ledger.read())

    monkeypatch.setattr(allocation_accounting, "pause", pause_owner)
    return adapter, calls


def work_state(state):
    return {key: value for key, value in state.items()
            if key not in {"revision", "allocation_accounting"}}


def settled_state(bridge):
    adapter, _, _ = bridge
    adapter.ledger.stop_generation(request_id="fixture_stop", evidence_sha256=digest("stop"))
    state = adapter.ledger.read()
    assert cutoff.drained(adapter, state)
    return adapter, state


def test_pause_uses_allocation_owner_and_preserves_reserved_work_and_evaluations(bridge, monkeypatch):
    adapter, calls = tracked_pause(bridge, monkeypatch)
    queued_evaluation(bridge)
    before = adapter.ledger.read()
    receipt = cutoff.finish(adapter, deadline=time.time() + 600, reason="operator_signal",
                            unresolved_decision={"tick_id": "still-settling"})
    after = adapter.ledger.read()
    assert calls == ["operator_signal"]
    assert receipt["status"] == "paused"
    assert receipt["unresolved_decision"] == {"tick_id": "still-settling"}
    assert receipt["allocation_accounting"]["status"] == "paused"
    assert work_state(after) == work_state(before)
    assert after.get("allocation_closed_at") is None
    assert not after.get("scientific_stop_requested")
    assert not (adapter.archive.root / cutoff.FILE).exists()
    assert "allocation_paused_at" not in after  # No second pause-state owner.


def test_terminal_budget_authority_keeps_cutoff_with_pending_measurements(bridge, monkeypatch):
    adapter, calls = tracked_pause(bridge, monkeypatch)
    queued_evaluation(bridge)
    before = adapter.ledger.read()
    receipt = cutoff.finish(adapter, deadline=time.time(), reason="budget_exhausted", budget_exhausted=True)
    after = adapter.ledger.read()
    assert calls == []
    assert receipt["status"] == "closed"
    assert after["allocation_closed_at"] is not None
    assert after["scientific_stop_requested"]
    assert after["obligations"] == before["obligations"]
    assert after["spent_gpu_h"] == before["spent_gpu_h"]
    assert (adapter.archive.root / cutoff.FILE).is_file()


def test_stop_generation_is_final_only_after_admitted_work_drains(bridge, monkeypatch):
    adapter, calls = tracked_pause(bridge, monkeypatch)
    adapter.ledger.stop_generation(request_id="fixture_stop", evidence_sha256=digest("stop"))
    assert cutoff.drained(adapter)
    receipt = cutoff.finish(adapter, deadline=time.time(), reason="generation_stopped_and_drained")
    assert calls == []
    assert receipt["status"] == "closed"
    assert adapter.ledger.read()["allocation_closed_at"] is not None


def test_interrupted_explicit_generation_stop_keeps_unfinished_drain_resumable(bridge, monkeypatch):
    adapter, calls = tracked_pause(bridge, monkeypatch)
    queued_evaluation(bridge)
    adapter.ledger.stop_generation(request_id="fixture_stop", evidence_sha256=digest("stop"))
    before = adapter.ledger.read()
    assert not cutoff.drained(adapter)
    receipt = cutoff.finish(adapter, deadline=time.time(), reason="signal_mid_drain")
    after = adapter.ledger.read()
    assert receipt["status"] == "paused" and calls == ["signal_mid_drain"]
    assert after["scientific_stop_requested"]  # Explicit generation-stop intent remains.
    assert after["obligations"] == before["obligations"]
    assert after.get("allocation_closed_at") is None


def test_historical_untracked_finish_retains_existing_single_allocation_behavior(bridge):
    adapter, _, _ = bridge
    assert "allocation_accounting" not in adapter.ledger.read()
    receipt = cutoff.finish(adapter, deadline=time.time(), reason="historical_completion")
    assert receipt["status"] == "closed"
    assert adapter.ledger.read()["scientific_stop_requested"]


def test_finish_never_rewrites_an_existing_terminal_cutoff(bridge):
    adapter, _, _ = bridge
    original = cutoff.close(adapter, deadline=time.time(), reason="real_final")
    path = adapter.archive.root / cutoff.FILE
    before = path.read_bytes()
    ledger = adapter.ledger.path.read_bytes()
    restored = cutoff.finish(adapter, deadline=time.time() + 3600, reason="later_signal")
    assert restored == original
    assert path.read_bytes() == before
    assert adapter.ledger.path.read_bytes() == ledger


@pytest.mark.parametrize("status", ["queued", "running", "held", "pending_cpu_receipt", "unknown"])
def test_nonblocking_or_unresolved_advisory_work_is_not_drained(bridge, status):
    adapter, state = settled_state(bridge)
    state["advisory_observations"] = {
        "observation": {"status": status, "barrier_contract": "advisory_non_blocking"}}
    assert not cutoff.drained(adapter, state)


@pytest.mark.parametrize("status", ["complete", "incomplete"])
def test_terminal_nonblocking_advisory_outcomes_are_settled(bridge, status):
    adapter, state = settled_state(bridge)
    state["advisory_observations"] = {
        "observation": {"status": status, "barrier_contract": "advisory_non_blocking"}}
    assert cutoff.drained(adapter, state)


@pytest.mark.parametrize("status,expected", [
    ("reserved", False), ("charged", True), (None, True), ("unknown", False)])
def test_auxiliary_reservations_and_historical_measured_charges_are_distinguished(bridge, status, expected):
    adapter, state = settled_state(bridge)
    record = {"gpu_h": .01, "cpu_core_h": .01, "receipt_sha256": digest("measured")}
    if status is not None:
        record["status"] = status
    state["ph_auxiliary_costs"] = {"aux": record}
    assert cutoff.drained(adapter, state) is expected


@pytest.mark.parametrize("status,expected", [
    ("queued", False), ("running", False), ("held", False),
    ("succeeded", True), ("failed", True), ("unknown", False)])
def test_canary_outcomes_are_part_of_drain_state(bridge, status, expected):
    adapter, state = settled_state(bridge)
    state["evaluator_canaries"] = {"canary": {"status": status}}
    assert cutoff.drained(adapter, state) is expected


def test_unresolved_decision_prevents_stop_drained_finalization(bridge):
    adapter, state = settled_state(bridge)
    assert not cutoff.drained(adapter, state, {"tick_id": "provider-still-running"})


def test_outstanding_calibration_prevents_stop_drained_finalization(bridge, monkeypatch):
    adapter, state = settled_state(bridge)
    monkeypatch.setattr(adapter, "calibration_outstanding", lambda state_: ["calibration"])
    assert not cutoff.drained(adapter, state)


def test_calibration_read_failure_is_not_silently_treated_as_drained(bridge, monkeypatch):
    adapter, state = settled_state(bridge)

    def unavailable(state_):
        raise ValueError("fixture calibration state unavailable")

    monkeypatch.setattr(adapter, "calibration_outstanding", unavailable)
    with pytest.raises(ValueError, match="calibration state unavailable"):
        cutoff.drained(adapter, state)


def test_reserved_native_work_prevents_drained_completion(bridge):
    adapter, _, _ = bridge
    assert not cutoff.drained(adapter)


def test_completed_finite_qualification_is_terminal_without_campaign_stop(bridge, monkeypatch):
    adapter, calls = tracked_pause(bridge, monkeypatch)
    _, candidate, _ = bridge
    adapter.observe_generation(candidate, cumulative_gpu_h=0, final=True)
    assert not adapter.ledger.read().get("scientific_stop_requested")
    assert cutoff.drained(adapter)
    assert cutoff.finish(adapter, deadline=time.time(), reason="finite_qualification_complete")["status"] == "closed"
    assert calls == []


def test_finite_qualification_startup_failure_before_wave_is_resumable(tmp_path):
    from types import SimpleNamespace
    from trex.execution import allocation_accounting
    from trex.tests.fixtures.sequence_tranches import make_ledger
    ledger = make_ledger(tmp_path)
    adapter = SimpleNamespace(ledger=ledger, config={"mode": "fixed_qualification"},
        archive=SimpleNamespace(root=tmp_path), origin=ledger.read()["archive_id"],
        calibration_outstanding=lambda state: [])
    clock = time.time()
    allocation_accounting.begin(adapter, max_wall_h=2.5, worker_gpu_count=4, allocated_gpu_count=4,
        deadline=clock + 600, now=clock, job_id="501", reader=lambda identity: {
            "job_id": identity, "start": clock - 1, "end": None,
            "allocated_gpu_count": 4, "state": "RUNNING"})
    assert cutoff.finish(adapter, deadline=clock + 600, reason="startup_error")["status"] == "paused"
    assert ledger.read().get("allocation_closed_at") is None
