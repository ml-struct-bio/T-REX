"""An operator stop ends a provider call in flight, so the cutoff can close truthfully.

The Claude CLI runs in its own session and can outlive the controller's stop; a decision
thread left inside the call gives an ``unresolved_decision`` cutoff, so the readout stays
provisional and export is refused. The registered call is therefore ended before the cutoff
waits; it fails with unknown cost and authorizes nothing.
"""
import json
import os
import subprocess
import sys
import threading
import time

import pytest

from trex.execution import cutoff
from trex.llm import claude_cli_client as cli
from trex.llm import provider_calls
from trex.tests.fixtures.claude_cli_client import client, metadata  # noqa: F401
from trex.tests.fixtures.campaign_control import bridge, campaign  # noqa: F401
from trex.tests.fixtures.tranche_loop_async import _finish, harness  # noqa: F401

SLOW = [sys.executable, "-c", "import time; time.sleep(30)"]


def _in_thread(tmp_path):
    out = {}

    def call():
        try:
            out["result"] = cli.ClaudeCLIClient._run(SLOW, "", str(tmp_path), dict(os.environ), 60)
        except BaseException as exc:  # noqa: BLE001 - inspected by the test
            out["error"] = exc
    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    until = time.monotonic() + 10
    while not provider_calls._RUNNING and time.monotonic() < until:
        time.sleep(.02)
    assert provider_calls._RUNNING, "the call registered its process group"
    return thread, out


def test_stop_all_ends_the_call_as_stopped(tmp_path):
    thread, out = _in_thread(tmp_path)
    started = time.monotonic()
    assert provider_calls.stop_all() == 1
    thread.join(10)
    assert not thread.is_alive() and time.monotonic() - started < 10
    assert isinstance(out.get("error"), cli.ClaudeCLIStopped)
    assert provider_calls._RUNNING == {}


def test_a_call_behind_the_planning_deadline_is_stopped_at_once(tmp_path, monkeypatch):
    monkeypatch.setenv("TREX_PLANNING_DEADLINE_EPOCH", str(time.time() - 1))
    started = time.monotonic()
    with pytest.raises(cli.ClaudeCLIStopped):
        cli.ClaudeCLIClient._run(SLOW, "", str(tmp_path), dict(os.environ), 60)
    assert time.monotonic() - started < 10


def test_stopped_call_is_a_failed_attempt_with_unknown_cost(client, monkeypatch):
    def stopped(*args):
        raise cli.ClaudeCLIStopped("stopped")
    client.max_retries = 2
    monkeypatch.setattr(client, "_run", stopped)
    with pytest.raises(cli.ClaudeCLIError) as error:
        client.chat([{"role": "user", "content": "x"}])
    usage = error.value.usage
    assert usage["failure_kind"] == "stopped" and usage["attempt_count"] == 1, "never retried"
    assert usage.get("cost_usd") is None and not error.value.retryable


@pytest.mark.parametrize("operator_stop", [True, False])
def test_operator_stop_lets_the_cutoff_close(harness, campaign, tmp_path, operator_stop):
    adapter, _ = campaign
    loop = harness.make("async")
    loop.archive, loop.target, loop.tranches = adapter.archive, adapter.target, adapter
    (adapter.archive.root.parent / "controller_config.json").write_text(json.dumps({"completion_policy": cutoff.POLICY}))

    def decision():
        try:
            cli.ClaudeCLIClient._run(SLOW, "", str(tmp_path), dict(os.environ), 60)
        except cli.ClaudeCLIError as exc:  # the role records a failed call (call_error)
            return {"planner": {"valid": False, "fail_reason": f"call_error:{type(exc).__name__}:{exc}"}}
    loop.runner.start({"tick_id": "in-flight"}, decision)
    until = time.monotonic() + 10
    while not provider_calls._RUNNING and time.monotonic() < until:
        time.sleep(.02)
    try:
        # Without the stop, a 1 s cleanup window cannot outlast the 30 s call.
        deadline = time.time() + 20.0 * len(loop.pool) + (15 if operator_stop else 1)
        receipt = loop.close_allocation(deadline=deadline, reason="fixture", stop_provider_calls=operator_stop)
        assert receipt["status"] == ("closed" if operator_stop else "unresolved_decision")
        assert (receipt["unresolved_decision"] is None) == operator_stop
    finally:
        provider_calls.stop_all()
        _finish(loop)
