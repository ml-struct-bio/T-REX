"""Complexa campaign launches run with XLA_PYTHON_CLIENT_PREALLOCATE=false (recorded runtime setting).

Memory tests at the official Beam settings on a three-chain target: preallocation off peaked at
44.8/55.1/60.0 GiB (L50/120/150); JAX's default preallocation ran out of memory at L150. The
setting is non-scientific (no sampled/search parameter changes), is the value the Complexa process
actually runs with (exported after env.sh, overriding an inherited value), is recorded in the launch
receipt and the resolved methods, and is absent for other method families.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from trex.backends.complexa import build_complexa_shell_command
from trex.methods import runtime_settings

FAMILIES = ("complexa_beam", "complexa_best_of_n", "complexa_fk_steering", "complexa_mcts")


@pytest.fixture
def legacy(monkeypatch):
    for name in ("TREX_AF2_PROTOCOL", "TREX_CAMPAIGN_GOAL_PROFILE", "XLA_PYTHON_CLIENT_PREALLOCATE"):
        monkeypatch.delenv(name, raising=False)


def _fake_complexa(tmp_path, env_sh_value):
    """A Complexa checkout whose env.sh sets the allocator itself and a python that records it."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "env.sh").write_text(f"export XLA_PYTHON_CLIENT_PREALLOCATE={env_sh_value}\n")
    python = tmp_path / "python"
    python.write_text('#!/bin/bash\nif [ "$1" = "-m" ]; then printf "%s" "${XLA_PYTHON_CLIENT_PREALLOCATE-unset}" '
                      '> "$TREX_TEST_OBSERVED"; fi\nexit 0\n')
    python.chmod(0o755)
    return repo, python


def _observed(tmp_path, repo, python, inherited):
    observed = tmp_path / f"observed_{len(list(tmp_path.glob('observed_*')))}"
    env = {**os.environ, "TREX_TEST_OBSERVED": str(observed)}
    if inherited is None:
        env.pop("XLA_PYTHON_CLIENT_PREALLOCATE", None)
    else:
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = inherited
    command = build_complexa_shell_command(repo=repo, python=python, overrides=[])
    subprocess.run(["bash", "-c", command], env=env, check=True)
    return observed.read_text()


def test_campaign_complexa_process_runs_without_preallocation(tmp_path, legacy, monkeypatch):
    repo, python = _fake_complexa(tmp_path, "true")
    assert _observed(tmp_path, repo, python, inherited="true") == "false"
    for name, value in (("TREX_AF2_PROTOCOL", "af2_refold"), ("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign"),
                        ("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")):
        monkeypatch.delenv("TREX_AF2_PROTOCOL", raising=False)
        monkeypatch.delenv("TREX_CAMPAIGN_GOAL_PROFILE", raising=False)
        monkeypatch.setenv(name, value)
        # Exported after env.sh: neither the inherited value nor env.sh can re-enable preallocation.
        assert _observed(tmp_path, repo, python, inherited="true") == "false"
        command = build_complexa_shell_command(repo=repo, python=python, overrides=["++seed=1"])
        assert command.index("source env.sh") < command.index("export XLA_PYTHON_CLIENT_PREALLOCATE=false &&")\
            < command.index("-m proteinfoundation.generate")


def test_runtime_setting_is_recorded_in_every_variant_launch_receipt(tmp_path, monkeypatch, legacy):
    from trex.tests.fixtures.official_default_parity import _launch_receipt
    from trex import controller
    commands = []

    class _Proc:
        pid = 0

    def popen(argv, **kwargs):
        commands.append(argv[-1])
        return _Proc()
    monkeypatch.delenv("TREX_BINDER_LENGTH_LIMITS", raising=False)
    monkeypatch.setenv("TREX_COMPLEXA_REWARD_CONTRACT", "confidence_reward")
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.setenv("TREX_AF2_PROTOCOL", "af2_refold")
    for family in FAMILIES:
        receipt = _launch_receipt(tmp_path, monkeypatch, family, {})
        record = receipt["runtime_settings"]
        assert record["environment"] == {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
        assert record["decision"] == "jax_preallocation_off" and record["kind"] == "non_scientific_runtime_setting"
        # No scientific setting changes: the native overrides and effective config are unchanged.
        assert not any("XLA" in value or "batch_size" in value for value in receipt["native_overrides"])
    monkeypatch.setattr(controller.subprocess, "Popen", popen)
    from trex.campaign.runtime.paths import RuntimePaths
    from trex.tests.fixtures.evidence_methods import candidate
    paths = RuntimePaths(*(tmp_path / name for name in (
        "repo", "external", "complexa", "legacy", "complexa/bin/python", "bg", "bgbin", "bgcache")))
    controller._exec_complexa_async(candidate("complexa_mcts", config_delta={}), tmp_path / "out_cmd", "T", "r", "0",
                                    runtime_paths=paths)
    assert "export XLA_PYTHON_CLIENT_PREALLOCATE=false &&" in commands[-1]


def test_runtime_setting_is_in_resolved_methods_only_on_the_campaign_path(monkeypatch, legacy):
    from trex.methods.registry import MethodRegistry
    from trex.methods.resolve import CampaignMethods, resolve
    monkeypatch.setenv("TREX_DISABLE_ENTRYPOINT_BACKENDS", "1")
    monkeypatch.setenv("TREX_BACKEND_PLUGINS", "")
    binding = {"qualification_receipt": "/fixture/receipt.json", "qualification_sha256": "0" * 64}

    def document():
        campaign = CampaignMethods.from_tranche_config(
            {"mode": "adaptive_qualification", "campaign": {"capabilities": {f: binding for f in FAMILIES}}},
            goal_profile="structural_campaign")
        return resolve(MethodRegistry.discover(), campaign).document()["methods"]
    monkeypatch.setenv("TREX_AF2_PROTOCOL", "af2_refold")
    methods = document()
    for family in FAMILIES:
        assert methods[family]["effective"]["runtime_settings"]["environment"] == {
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    assert "runtime_settings" not in methods["structure_refilter"].get("effective", {})
    assert runtime_settings.runtime_environment("rfdiffusion3") == {}
    assert json.loads(json.dumps(methods["complexa_mcts"]["effective"]["runtime_settings"]))["decision"] == "jax_preallocation_off"
