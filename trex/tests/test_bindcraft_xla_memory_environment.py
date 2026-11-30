"""BindCraft2 workers do not inherit a conflicting or cluster-default XLA cap.

A cluster login environment can export ``XLA_PYTHON_CLIENT_MEM_FRACTION=.50``, and
campaigns are submitted with ``--export=ALL``. BindCraft2 can run out of memory at .50
where a higher fraction does not. The allocation helpers live in
``trex.backends.worker_memory``.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from trex.backends.worker_memory import (
    apply_worker_memory_environment,
    bindcraft_memory_environment,
)


def test_apply_drops_inherited_current_alias_and_records_receipt():
    worker = {"XLA_CLIENT_MEM_FRACTION": ".4", "XLA_PYTHON_CLIENT_MEM_FRACTION": ".50", "OTHER": "x"}
    receipt = apply_worker_memory_environment(
        worker, {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"})
    assert "XLA_CLIENT_MEM_FRACTION" not in worker  # jaxlib refuses both aliases together
    assert worker["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.9"
    assert worker["OTHER"] == "x"
    assert receipt["inherited"]["XLA_PYTHON_CLIENT_MEM_FRACTION"] == ".50"
    assert receipt["inherited"]["XLA_CLIENT_MEM_FRACTION"] == ".4"
    assert receipt["worker"] == {"XLA_CLIENT_MEM_FRACTION": None,
                                 "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9",
                                 "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    assert set(receipt["inherited"]) == set(receipt["worker"])  # XLA memory keys only


def test_apply_without_allocation_changes_nothing():
    worker = {"XLA_CLIENT_MEM_FRACTION": ".4", "XLA_PYTHON_CLIENT_MEM_FRACTION": ".50"}
    assert apply_worker_memory_environment(worker, {}) == {}
    assert worker == {"XLA_CLIENT_MEM_FRACTION": ".4", "XLA_PYTHON_CLIENT_MEM_FRACTION": ".50"}


def test_allocation_values_unchanged_by_refactor(monkeypatch):
    monkeypatch.delenv("TREX_BINDCRAFT_MEMORY_FRACTION", raising=False)
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    assert bindcraft_memory_environment() == {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9",
                                              "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    monkeypatch.setenv("TREX_BINDCRAFT_MEMORY_FRACTION", "0.95")
    assert bindcraft_memory_environment()["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.95"
    monkeypatch.setenv("TREX_BINDCRAFT_MEMORY_FRACTION", "0.99")
    with pytest.raises(ValueError):
        bindcraft_memory_environment()


def _dispatch_extension(monkeypatch, tmp_path: Path, family: str) -> dict:
    """Run the real extension dispatch branch with a fake adapter; return the worker env."""
    import trex.controller as controller
    from trex.archive import Archive
    from trex.backend_extensions import BackendCommand
    from trex.tests.fixtures.event_driven_controller import _cand, _target

    monkeypatch.setenv("XLA_PYTHON_CLIENT_MEM_FRACTION", ".50")  # a cluster login default
    monkeypatch.setenv("XLA_CLIENT_MEM_FRACTION", ".4")

    class _Adapter:
        capability = SimpleNamespace(requires_parent_pdb=False)

        def build_command(self, context):
            out = context.output_root / "results"
            return BackendCommand(argv=("python", "worker.py"), output_dir=out, cwd=None,
                                  env={"XLA_PYTHON_CLIENT_PREALLOCATE": "false"})

    monkeypatch.setattr(controller, "get_backend_adapter", lambda family: _Adapter())
    import trex.length_policy as length_policy
    monkeypatch.setattr(length_policy, "dispatch_request", lambda *a, **k: None)
    monkeypatch.setattr(length_policy, "launch_config_delta", lambda delta, request: dict(delta or {}))
    import trex.native.launch as native_launch
    monkeypatch.setattr(native_launch, "validate_backend_command", lambda command, out: command)
    captured = {}

    def fake_popen(command, env, **_):
        captured["env"] = env
        return MagicMock()

    monkeypatch.setattr(controller.subprocess, "Popen", fake_popen)
    out = controller._dispatch_candidate_to_gpu(
        _cand(family=family), gpu_id="1", archive=Archive(tmp_path), target=_target(),
        target_pdb=str(tmp_path / "target.pdb"), round_id=1, archive_root=tmp_path)
    assert out is not None
    captured["worker_dirs"] = sorted(p for p in tmp_path.rglob("memory_environment.json"))
    return captured


def test_modern_bindcraft2_worker_gets_campaign_allocation_not_shell_cap(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.setenv("TREX_BINDCRAFT_MEMORY_FRACTION", "0.9")
    captured = _dispatch_extension(monkeypatch, tmp_path, "bindcraft2")
    env = captured["env"]
    assert env["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.9"
    assert env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert "XLA_CLIENT_MEM_FRACTION" not in env
    [receipt_path] = captured["worker_dirs"]
    receipt = json.loads(receipt_path.read_text())
    assert receipt["inherited"]["XLA_PYTHON_CLIENT_MEM_FRACTION"] == ".50"
    assert receipt["worker"]["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.9"


@pytest.mark.parametrize("profile,family", [("structural_campaign", "rfdiffusion3"),
                                            ("target_frame_campaign", "bindcraft2")])
def test_other_families_and_profiles_keep_the_inherited_environment(monkeypatch, tmp_path: Path,
                                                                   profile, family):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", profile)
    monkeypatch.setenv("TREX_BINDCRAFT_MEMORY_FRACTION", "0.9")
    captured = _dispatch_extension(monkeypatch, tmp_path, family)
    env = captured["env"]
    assert env["XLA_PYTHON_CLIENT_MEM_FRACTION"] == ".50"
    assert env["XLA_CLIENT_MEM_FRACTION"] == ".4"
    assert captured["worker_dirs"] == []

