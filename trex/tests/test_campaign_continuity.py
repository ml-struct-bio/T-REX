"""A campaign keeps its GPUs working through LLM health stops, transient snapshot read errors and
crashes hours apart (controller._check_llm_health, resolve_context_refs, the launch restart loop)."""
import errno
import os
import subprocess
import time
from types import SimpleNamespace

import pytest

from trex.execution import campaign_runtime as runtime
from trex.controller import _check_llm_health
from trex.identity import ContextIntegrityError, SnapshotReadError, digest


def _loop(guards, tmp_path):
    from trex.controller import _TrancheLoop
    loop = object.__new__(_TrancheLoop)
    loop.guards, loop.archive, loop.llm_stop = guards, SimpleNamespace(root=tmp_path), None
    loop.planning_fault, loop.health_faults, loop.retry_planning_at = None, 0, 0.0
    return loop


def test_an_llm_health_stop_pauses_planning_and_backs_off_without_stopping_dispatch(tmp_path, capsys):
    from trex.controller import DECISION_RETRY_S, PLANNING_FAULT_MAX_RETRY_S
    from trex.llm.auth_health import AuthenticationHealthStop

    class Failing:
        def check(self, archive):
            raise AuthenticationHealthStop("Claude authentication failed 3 times")

    loop, tranches = _loop([Failing()], tmp_path), SimpleNamespace(adaptive=True)
    before = time.time()
    _check_llm_health(loop, tranches)
    assert loop.llm_stop is None and loop.planning_fault.startswith("llm_health: Claude authentication")
    assert (tmp_path / "planning_fault.json").exists()
    assert loop.retry_planning_at == pytest.approx(before + DECISION_RETRY_S, abs=5)
    _check_llm_health(loop, tranches)
    assert loop.retry_planning_at == pytest.approx(before + 2 * DECISION_RETRY_S, abs=5)
    loop.health_faults = 50
    _check_llm_health(loop, tranches)
    assert loop.retry_planning_at <= time.time() + PLANNING_FAULT_MAX_RETRY_S + 1
    assert "dispatch continues" in capsys.readouterr().out


def test_outside_adaptive_mode_the_health_stop_still_propagates(tmp_path):
    from trex.llm.context_health import ContextHealthStop

    class Failing:
        def check(self, archive):
            raise ContextHealthStop("Qwen planner context exceeded 3 times")

    with pytest.raises(ContextHealthStop):
        _check_llm_health(_loop([Failing()], tmp_path), SimpleNamespace(adaptive=False))


def _context():
    context = {"archive_id": "archive-a", "snapshot_id": "0" * 64, "x": 1}
    context["context_sha256"] = digest({k: v for k, v in context.items() if k != "context_sha256"})
    return context


def test_a_storage_read_error_on_the_bound_snapshot_is_retried_not_an_integrity_stop(monkeypatch):
    def unreadable(adapter, snapshot_id):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(runtime, "load_snapshot", unreadable)
    adapter = SimpleNamespace(origin="archive-a")
    ref = {"archive_id": "archive-a", "kind": "result", "local_id": "r", "row_sha256": "1" * 64}
    with pytest.raises(OSError) as raised:
        runtime.resolve_context_refs(adapter, _context(), [ref])
    assert not isinstance(raised.value, ContextIntegrityError) and isinstance(raised.value, SnapshotReadError)
    monkeypatch.setattr(runtime, "load_snapshot", lambda adapter, snapshot_id: (_ for _ in ()).throw(ValueError("bad JSON")))
    with pytest.raises(ContextIntegrityError, match="snapshot unreadable"):
        runtime.resolve_context_refs(adapter, _context(), [ref])


def _restart(tmp_path, exits, **env_extra):
    from trex import campaign_entry as ce
    from trex.tests.fixtures.campaign_entry_lifecycle import FAKE_CONTROLLER
    run = tmp_path / "run"
    (run / "logs").mkdir(parents=True)
    (run / "archive").mkdir()
    fake = run / "fake_python"
    fake.write_text(FAKE_CONTROLLER)
    fake.chmod(0o755)
    script = run / "loop.sh"
    script.write_text("\n".join(["#!/bin/bash", "set -euo pipefail", f"RUN={run}", f"PY={fake}",
                                 *ce.controller_restart_lines(48.0)]) + "\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TREX_", "SLURM_", "CONTROLLER_"))}
    env.update(FAKE_EXITS=exits, FAKE_RUN=str(run), CONTROLLER_RESTART_BACKOFF_S="0", SLURM_JOB_ID="42", **env_extra)
    done = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=60)
    calls = (run / "calls.log").read_text().splitlines()
    return done, calls, (run / "logs" / "controller_restarts.log").read_text()


def test_a_controller_that_ran_long_enough_before_crashing_gets_a_fresh_restart_count(tmp_path):
    # Seven crashes, each after a "long" run (reset threshold 0 s), then a normal end: never limited.
    done, calls, log = _restart(tmp_path, "1 1 1 1 1 1 1 0", CONTROLLER_RESTART_RESET_S="0")
    assert done.returncode == 0, done.stderr
    assert sum("trex.cli design" in c for c in calls) == 8
    assert "restart count reset" in log and "restart limit" not in log


def test_quick_repeated_crashes_still_hit_the_limit(tmp_path):
    done, calls, log = _restart(tmp_path, "1", CONTROLLER_RESTART_RESET_S="3600")
    assert done.returncode == 1 and sum("trex.cli design" in c for c in calls) == 6
    assert "restart limit 5 reached" in log and "restart count reset" not in log
