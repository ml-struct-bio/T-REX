"""Lease alert: the control-review view marks an end-only launch with no finals after half of its
lease. Information only; the view never changes the batch. No model or GPU."""
import copy

import pytest

from trex.execution.active_work import LEASE_ALERT_FRACTION, project


def view(family="pxdesign", *, elapsed_s, cap=1., finals=0, **batch):
    state = {"p": dict(dispatch_state="claimed", cap_gpu_h=cap, lease_expires_at=9e9,
                       final_rows=[{"n": i} for i in range(finals)], **batch)}
    before = copy.deepcopy(state)
    dispatch = dict(candidate_id="p", status="started", worker_started_at=1000., method_family=family,
                    output_dir=None)
    row = project(state, [dispatch], now=1000. + elapsed_s)["items"]["p"]
    assert state == before
    return row


def test_end_only_launch_without_finals_past_half_its_lease_is_marked():
    row = view(elapsed_s=0.7 * 3600)  # 0.7 of a 1 GPU-h lease
    alert = row["lease_alert"]
    assert row["finals_so_far"] == 0
    assert alert["kind"] == "end_only_without_finals"
    assert alert["lease_used_fraction"] == pytest.approx(.7)
    assert alert["reference_runtime"].startswith("End-only")
    assert "extend" in alert["meaning"] and "stop" in alert["meaning"]


@pytest.mark.parametrize("kwargs", [
    {"elapsed_s": (LEASE_ALERT_FRACTION - .1) * 3600},                      # before half the lease
    {"elapsed_s": 0.9 * 3600, "finals": 2},                                  # finals already offered
    {"elapsed_s": 0.9 * 3600, "family": "bindcraft2"},                       # incremental method
    {"elapsed_s": 0.9 * 3600, "family": "complexa_mcts"},                    # no reference timing
    {"elapsed_s": 0.9 * 3600, "stop_requested": True},                       # already stopping
])
def test_no_alert(kwargs):
    row = view(**kwargs)
    assert "lease_alert" not in row
    assert row["finals_so_far"] == kwargs.get("finals", 0)


def test_no_alert_outside_shared_rules(monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    assert "lease_alert" not in view(elapsed_s=0.9 * 3600)
