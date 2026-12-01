"""``task_context.capacity_until_next_decision`` and the standby cap of twice the GPU workers."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from trex import decision_rule_profiles
from trex.execution import campaign_runtime as runtime
from trex.execution.capacity import capacity_until_next_decision, decision_interval_s
from trex.tests.fixtures.campaign_control import bridge, campaign  # noqa: F401
from trex.tests.fixtures.tranche_loop_async import harness  # noqa: F401

NOW = 10_000.


def test_expected_time_is_the_median_of_the_last_ten_decision_intervals():
    assert decision_interval_s([]) is None
    assert decision_interval_s([0., 100., 250.]) is None  # two intervals: not enough history
    assert decision_interval_s([0., 100., 250., 370.]) == 120.
    starts = [0., 1000.] + [1000. + 60. * n for n in range(1, 11)]  # an old 1000 s interval drops out
    assert decision_interval_s(starts) == 60.
    assert decision_interval_s([0., 100., 50., 200.]) is None  # out-of-order clock


def _slot(cid, *, launched_at=None, **config):
    return SimpleNamespace(busy=launched_at is not None, launched_at=launched_at or 0.,
                           cand=SimpleNamespace(candidate_id=cid, config_delta=config) if launched_at else None)


STATE = {"L_cap_gpu_h": .05,  # 180 s per attempt
         "batches": {"running-gen": {"cap_gpu_h": .5, "lease_expires_at": NOW + 600},
                     "queued-gen": {"cap_gpu_h": .1, "lease_expires_at": NOW + 50}},
         "advisory_observations": {"obs-1": {"attempt_cap_gpu_h": .01}}}
CANDIDATES = {"queued-gen": SimpleNamespace(candidate_id="queued-gen", config_delta={}),
              "tranche_obs_1": SimpleNamespace(candidate_id="tranche_obs_1", config_delta={"observation_id": "obs-1"})}


def test_values_come_from_leases_attempt_caps_and_the_pool():
    pool = [_slot("running-gen", launched_at=NOW - 60),                              # lease 600 s left
            _slot("tranche_L_x_a1", launched_at=NOW - 100, tranche_obligation_id="x"),  # 80 s of its cap left
            _slot("idle")]
    capacity = capacity_until_next_decision(expected_s=120., gpu_pool=pool, pending=["queued-gen", "tranche_obs_1"],
                                            candidates=CANDIDATES, state=STATE, now=NOW)
    # Covered: min(600, 120) + 80 + min(50, 120) + 36 = 286 s = 4.77 GPU-min of 3 x 120 s = 6 GPU-min.
    assert {k: v for k, v in capacity.items() if k != "meaning"} == {
        "expected_s": 120., "worker_gpus": 3, "idle_worker_gpus": 1, "covered_gpu_min": 4.8, "free_gpu_min": 1.2}
    assert capacity["meaning"]


def test_unknown_values_are_null():
    pool = [_slot("running-gen", launched_at=NOW - 60), _slot("idle")]
    early = capacity_until_next_decision(expected_s=None, gpu_pool=pool, pending=[], candidates={}, state=None, now=NOW)
    assert (early["expected_s"], early["covered_gpu_min"], early["free_gpu_min"]) == (None, None, None)
    assert (early["worker_gpus"], early["idle_worker_gpus"]) == (2, 1)
    # A queued item the ledger names no bound for leaves the GPU-minutes unknown.
    unknown = capacity_until_next_decision(expected_s=120., gpu_pool=pool, pending=["unrecorded"],
                                           candidates={}, state=STATE, now=NOW)
    assert unknown["expected_s"] == 120. and unknown["covered_gpu_min"] is None and unknown["free_gpu_min"] is None


def test_free_capacity_is_never_negative():
    pool = [_slot("running-gen", launched_at=NOW - 60)]
    capacity = capacity_until_next_decision(expected_s=120., gpu_pool=pool, pending=["queued-gen"],
                                            candidates=CANDIDATES, state=STATE, now=NOW)
    assert capacity["covered_gpu_min"] == pytest.approx(170 / 60, abs=.05) and capacity["free_gpu_min"] == 0.


def test_standby_slots_are_twice_the_gpu_workers(monkeypatch):
    from trex.controller import _standby_slots
    pool = [SimpleNamespace(gpu_id=g) for g in (0, 1, 2)] + [SimpleNamespace(gpu_id="cpu")]
    monkeypatch.setattr(decision_rule_profiles, "a5x_decision_rules", lambda: True)
    assert _standby_slots(pool) == 6 and _standby_slots(pool[:1]) == 2
    assert _standby_slots(pool, asynchronous=False) == 0


def test_the_controller_passes_its_own_measured_capacity_to_the_decision(harness, monkeypatch):
    from trex import controller
    from trex.tests.fixtures.tranche_loop_async import _finish, _occupy
    monkeypatch.setattr(decision_rule_profiles, "a5x_decision_rules", lambda: True)
    monkeypatch.setattr(controller, "_should_pause_initial_no_evidence_prefetch", lambda **kw: False)
    seen = []
    monkeypatch.setattr(controller, "run_live_tick", lambda *a, **kw: seen.append(kw) or {})
    for starts in ([1000., 1100., 1250.], [1000., 1100., 1250., 1370.]):
        loop = harness.make()
        _occupy(loop.pool[0], "running:0")
        loop.decision_starts.extend(starts)
        assert loop._start_planning(0.1, {})
        _finish(loop)
        assert len(loop.decision_starts) == len(starts) + 1  # this decision's start is recorded
    early, measured = (kw["capacity"] for kw in seen)
    assert seen[-1]["standby_slots"] == 4
    # Two intervals are too few; three give the median (100, 150, 120 -> 120 s).
    assert early["expected_s"] is None and early["covered_gpu_min"] is None
    assert measured["expected_s"] == 120. and (measured["worker_gpus"], measured["idle_worker_gpus"]) == (2, 1)
    # The running fixture job has no ledger lease, so its GPU-minutes are unknown, not invented.
    assert measured["covered_gpu_min"] is None and measured["free_gpu_min"] is None


def test_capacity_is_shown_beside_standby_requested_only(campaign, monkeypatch):
    monkeypatch.setattr(decision_rule_profiles, "a5x_decision_rules", lambda: True)
    adapter, evidence = campaign
    capacity = {"expected_s": 120., "worker_gpus": 3, "idle_worker_gpus": 1, "covered_gpu_min": 4.8,
                "free_gpu_min": 1.2, "meaning": "fixture"}
    blank = replace(evidence, task_context={})
    shown = runtime.project(adapter, blank, standby_slots=6, standby_requested=1, capacity=capacity)
    assert shown["capacity_until_next_decision"] == capacity and shown["standby_requested"] == 1
    assert "capacity_until_next_decision" in shown["decision_instruction"]
    assert "capacity_until_next_decision" not in runtime.project(adapter, blank, capacity=capacity)
    assert "capacity_until_next_decision" not in runtime.project(adapter, blank, standby_slots=6, capacity=capacity,
                                                                 control_only=True)
    from trex.llm import retention_policy
    assert retention_policy.classify("task_context.capacity_until_next_decision").disposition == retention_policy.KEEP


def test_the_planner_instruction_names_the_capacity_object(monkeypatch):
    monkeypatch.setattr(decision_rule_profiles, "a5x_decision_rules", lambda: True)
    supervisor = runtime.decision_instruction(8)
    planner = runtime.planner_decision_instruction(supervisor)
    assert runtime.standby_slots_offered(supervisor) == 8
    for text in (supervisor, planner):
        assert "task_context.capacity_until_next_decision" in text and "leaves GPUs idle" in text
    assert supervisor.endswith("You may approve none.")
