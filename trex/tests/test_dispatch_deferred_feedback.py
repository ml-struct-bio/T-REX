"""Deferral is unstarted work, not failed work, in shared execution feedback."""

from copy import deepcopy
from dataclasses import replace
import json

import pytest

from trex.live_tick import _execution_realization_summary
from trex.schemas import ActionCandidate, DispatchRecord, LaunchDecision, ResultRecord, to_jsonable
from trex.tick.archive_snapshot import build_work_records


DEFER_CASES = [
    pytest.param("dispatch_deferred", "D-new", "tranche:evaluator_unavailable_new_generation_blocked",
                 id="explicit-health"),
    pytest.param("dispatch_deferred", "D-new", "observation:af2_evaluator_unavailable",
                 id="explicit-observation"),
    pytest.param("dispatch_deferred", "D-new", "", id="explicit-no-reason"),

]


def _candidate(candidate_id="C1", *, family="rfd4_proteina", parent=None):
    return ActionCandidate(candidate_id, [], parent, family, {"num_samples": 8})


def _launch(candidate_id="C1", *, mode="explore"):
    return LaunchDecision("L1", "T-selected", candidate_id, "selected", mode, None)


def _dispatch(status, dispatch_id, why, *, candidate_id="C1", family="rfd4_proteina"):
    return DispatchRecord(dispatch_id, "T-dispatch", candidate_id, status, launch_id="L1",
                          method_family=family, system_reason=why)


@pytest.mark.parametrize("status,dispatch_id,why", DEFER_CASES)
def test_waiting_job_is_deferred_without_an_observed_start(status, dispatch_id, why):
    action, launch = _candidate(), _launch()
    deferred = _dispatch(status, dispatch_id, why)
    before = deepcopy(to_jsonable([action, launch, deferred]))

    summary = _execution_realization_summary([action], [launch], [deferred], [], recent_started_window_k=5)["mode_summary"]
    assert summary["selected_by_family"] == {action.method_family: 1}
    assert summary["started_by_family"] == {}
    assert summary["dispatch_deferred_by_family"] == {action.method_family: 1}
    assert summary["dispatch_deferred_by_mode"]["explore"] == 1
    assert summary["stale_dropped_by_family"] == {}

    execution = _execution_realization_summary([action], [launch], [deferred], [])
    row = execution["by_family"][action.method_family]
    assert row["selected"] == row["selected_not_started"] == row["dispatch_deferred"] == 1
    assert row["started"] == 0
    history = build_work_records([action], [deferred], [launch], now=1000)
    assert history["entries"][0]["state"] == "dispatch_deferred"
    assert history["entries"][0]["requested_config"] == action.config_delta
    assert to_jsonable([action, launch, deferred]) == before


@pytest.mark.parametrize("status,dispatch_id,why", DEFER_CASES)
def test_later_start_retains_defer_history_but_clears_unstarted_gap(status, dispatch_id, why):
    action, launch = _candidate(), _launch()
    deferred = _dispatch(status, dispatch_id, why)
    started = _dispatch("started", "D-start", "")
    before = deepcopy(to_jsonable([deferred, started]))

    row = _execution_realization_summary([action], [launch], [deferred, started], [])[
        "by_family"][action.method_family]
    assert row["dispatch_deferred"] == 1  # Historical event, not current queue occupancy.
    assert row["selected"] == row["started"] == 1
    assert row["selected_not_started"] == row["selection_to_start_gap"] == 0
    history = build_work_records([action], [deferred, started], [launch], now=1000)
    assert history["entries"][0]["state"] == "started_completion_unknown"
    assert to_jsonable([deferred, started]) == before






@pytest.mark.parametrize("status,why", [
    ("dispatch_failed", "OSError: executable missing"),
    ("dispatch_failed", "tranche:unrecognized failure"),
    ("parse_failed", "high_cost_inflight_cap: text does not change the actual event"),
])
def test_terminal_and_unrecognized_failures_are_not_reclassified(status, why):
    action = _candidate(family="structure_refilter")
    launch = _launch()
    failed = _dispatch(status, "D-failed", why, family=action.method_family)
    before = deepcopy(to_jsonable(failed))
    history = build_work_records([action], [failed], [launch])
    assert history["entries"][0]["state"] == "failed"
    row = _execution_realization_summary([action], [launch], [failed], [])[
        "by_family"][action.method_family]
    assert row["dispatch_deferred"] == row["started"] == 0
    assert to_jsonable(failed) == before


@pytest.mark.parametrize("status,dispatch_id,why", DEFER_CASES)
def test_deferred_event_cannot_borrow_a_worker_completion_receipt(
    tmp_path, status, dispatch_id, why
):
    action, launch = _candidate(), _launch()
    deferred = replace(_dispatch(status, dispatch_id, why),
                       output_dir=str(tmp_path), worker_started_at=100.0)
    # Deliberately contradictory receipt: even matching incidental fields cannot
    # turn a recorded non-start into an observed worker completion.
    (tmp_path / "trex_worker_state.json").write_text(json.dumps({
        "candidate_id": action.candidate_id,
        "dispatch_record": {"dispatch_id": deferred.dispatch_id},
        "started_at": 100.0, "observed_at": 200.0, "return_code": 0,
    }))
    history = build_work_records([action], [deferred], [launch], now=210.0)
    assert history["entries"][0]["state"] == "dispatch_deferred"
    assert "observed_at" not in history["entries"][0]


@pytest.mark.parametrize("return_code,now,expected", [
    (None, 210.0, "running_at_last_observation"),
    (None, 400.0, "started_completion_unknown"),
    (0, 210.0, "completed"),
    (1, 210.0, "failed"),
])
def test_started_worker_receipt_interpretation_is_unchanged(tmp_path, return_code, now, expected):
    action, launch = _candidate(), _launch()
    started = replace(_dispatch("started", "D-start", ""), output_dir=str(tmp_path),
                      worker_started_at=100.0, worker_slot="0", gpu_id="0")
    from trex.execution.worker_accounting import dispatch_launch_key
    key = dispatch_launch_key(started)
    assert key is not None
    (tmp_path / "trex_worker_state.json").write_text(json.dumps({
        "candidate_id": action.candidate_id,
        "dispatch_record": {"dispatch_id": started.dispatch_id},
        "started_at": 100.0, "observed_at": 200.0, "return_code": return_code,
    }))
    (tmp_path / "launch_configuration.json").write_text(json.dumps({
        "candidate_id": action.candidate_id, "worker_launch_key": key,
        "effective_config": {"num_samples": 8},
    }))
    history = build_work_records([action], [started], [launch], now=now)
    row = history["entries"][0]
    assert row["state"] == expected
    assert row["effective_config"] == {"num_samples": 8}
