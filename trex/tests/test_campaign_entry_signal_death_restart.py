"""Controller signal deaths are restarted unless the run owns a local LLM server.

A controller killed by SIGKILL (137, e.g. the kernel OOM killer) or SIGSEGV (139) runs no
cleanup. Restart recovery fences its surviving workers, so a run without an owned server
resumes like an exit-1/2 crash. A run that owns a local LLM server (llm.server) keeps the
orphaned server on its port, so every restart would fail at the port check; such a run ends.
"""
import os
import subprocess

import pytest

from trex import campaign_entry as ce
from trex.tests.fixtures.campaign_entry_lifecycle import FAKE_CONTROLLER, _launch
from trex.tests.fixtures.campaign_entry_prepare_and_approve import definition, prepared_fixture  # noqa: F401 (fixtures)


def _loop(tmp_path, exits, *, owned_local_server):
    run = tmp_path / f"run_{owned_local_server}_{exits.replace(' ', '_')}"
    (run / "logs").mkdir(parents=True)
    (run / "archive").mkdir()
    fake = run / "fake_python"
    fake.write_text(FAKE_CONTROLLER)
    fake.chmod(0o755)
    body = ["#!/bin/bash", "set -euo pipefail", f"RUN={run}", f"PY={fake}",
            *ce.controller_restart_lines(48.0, owned_local_server=owned_local_server)]
    (run / "loop.sh").write_text("\n".join(body) + "\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TREX_", "SLURM_", "CONTROLLER_"))}
    env.update(FAKE_EXITS=exits, FAKE_RUN=str(run), CONTROLLER_RESTART_BACKOFF_S="0", SLURM_JOB_ID="42")
    done = subprocess.run(["bash", str(run / "loop.sh")], env=env, capture_output=True, text=True, timeout=60)
    designs = sum("trex.cli design" in c for c in (run / "calls.log").read_text().splitlines())
    return done.returncode, designs, (run / "logs" / "controller_restarts.log").read_text()


@pytest.mark.parametrize("code", ["137", "139"])
def test_signal_death_is_restarted_without_an_owned_server(tmp_path, code):
    rc, designs, log = _loop(tmp_path, f"{code} 0", owned_local_server=False)
    assert rc == 0 and designs == 2
    assert f"controller crash exit {code}; restart 1/5" in log and "intentional end" in log


@pytest.mark.parametrize("code", [137, 139])
def test_signal_death_ends_the_job_with_an_owned_server(tmp_path, code):
    rc, designs, log = _loop(tmp_path, str(code), owned_local_server=True)
    assert rc == code and designs == 1
    assert f"controller signal death exit {code} with an owned local LLM server; not restarted" in log


def test_owned_server_keeps_crash_restarts_and_other_codes(tmp_path):
    rc, designs, log = _loop(tmp_path, "2 0", owned_local_server=True)
    assert rc == 0 and designs == 2 and "controller crash exit 2; restart 1/5" in log
    rc, designs, log = _loop(tmp_path, "134", owned_local_server=False)
    assert rc == 134 and designs == 1 and "not a crash code" in log


@pytest.mark.parametrize("owned", [False, True])
def test_launch_script_states_the_choice(tmp_path, owned):
    run = tmp_path / "run"
    run.mkdir()
    ce.write_launch_scripts(run, _launch(), python="/opt/py", foldseek=None, dry_run=True, owned_local_server=owned)
    launch = (run / "launch.sbatch").read_text()
    assert ("with an owned local LLM server; not restarted" in launch) is owned
    assert ('"$rc" != 137' in launch) is not owned
    assert subprocess.run(["bash", "-n", str(run / "launch.sbatch")]).returncode == 0


def test_prepare_derives_the_choice_from_llm_server(prepared_fixture, definition):
    run_prepare, _, _ = prepared_fixture
    _, run = run_prepare("signal_restart")
    launch = (run / "launch.sbatch").read_text()
    assert not definition.campaign.llm.server  # the checked-in fixture uses the Claude CLI
    assert '"$rc" != 137' in launch and "owned local LLM server" not in launch
