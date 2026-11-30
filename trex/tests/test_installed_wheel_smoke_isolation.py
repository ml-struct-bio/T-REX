"""The built-in wheel gate ignores host plugin metadata.

The controller venv carries editable plugin metadata (e.g. trex_bindcraft2_plugin);
the installed-wheel smoke must test the built-in distribution only.
"""
import importlib.util
from pathlib import Path
import subprocess

import pytest


def _module():
    script = Path(__file__).resolve().parents[2] / "scripts/installed_wheel_smoke.py"
    spec = importlib.util.spec_from_file_location("wheel_fixture_rfixport", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_wheel_command_environment_is_isolated(monkeypatch, tmp_path):
    module = _module()
    captured = {}

    def run(command, **kwargs):
        captured.update(kwargs)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setenv("TREX_BACKEND_PLUGINS", "host_only_plugin:create_adapter")
    monkeypatch.setenv("PYTHONPATH", "/host/source")
    monkeypatch.setattr(module.subprocess, "run", run)
    module._run(tmp_path, tmp_path, "trex-controller", "--help")
    env = captured["env"]
    assert env["PYTHONPATH"] == ""
    assert env["TREX_DISABLE_ENTRYPOINT_BACKENDS"] == "1"
    assert "TREX_BACKEND_PLUGINS" not in env


def test_failure_detail_keeps_the_traceback_tail(monkeypatch, tmp_path):
    module = _module()
    stderr = "x" * 10_000 + "\nModuleNotFoundError: root cause"
    monkeypatch.setattr(module.subprocess, "run",
                        lambda command, **_: subprocess.CompletedProcess(command, 1, "", stderr))
    with pytest.raises(RuntimeError, match="root cause"):
        module._run(tmp_path, tmp_path, "trex-controller", "--help")
