"""Single-engine rejection precedes resources; recorded archives remain readable.

Valid dispatch and same-engine replay use the real-loop/CPU-child acceptance in
test_tranche_controller and test_pause_resume_integration.
"""
from __future__ import annotations

import errno
import hashlib
import json
from pathlib import Path

import pytest

from trex import controller, public_cli
from trex.archive import Archive
from trex.campaign import cli as campaign_cli
from trex.campaign.config import ConfigError, load_campaign
from trex.cli import main
from trex.schemas import DispatchRecord, LaunchDecision, ResultRecord, to_jsonable
from trex.tests.fixtures.campaign_interface import _campaign_file
from trex.tests.fixtures.launch_selection_status import _mixed_archive


@pytest.fixture(autouse=True)
def _isolated_entry_environment(monkeypatch):
    for name in ("TREX_EVALUATION_POLICY", "TREX_TRANCHE_CONFIG", "TREX_POLICY_MODE"):
        monkeypatch.delenv(name, raising=False)


def _unexpected_resource(*args, **kwargs):
    pytest.fail("Rejected entry reached preflight, provider, archive or launch operations")


def _controller_argv(tmp_path):
    # Deliberately absent target files prove engine rejection owns the first error.
    return ["--archive-root", str(tmp_path / "new-archive"),
            "--target-constraint", str(tmp_path / "not-read-target.json"),
            "--target-pdb", str(tmp_path / "not-read-target.pdb"),
            "--worker-gpus", "0", "--llm-model", "claude-cli/claude-opus-5"]


def _forbid_controller_resources(monkeypatch):
    monkeypatch.setattr(controller.RuntimePaths, "from_environment", _unexpected_resource)
    for name in ("Archive", "_acquire_controller_lock", "_require_foldseek_available",
                 "_require_p2_runtime_available", "run_live_tick", "_dispatch_candidate_unchecked"):
        monkeypatch.setattr(controller, name, _unexpected_resource)


@pytest.mark.parametrize("policy,config,task_mode,diagnostic", [
    (None, "configured.json", None, "sequence_evaluation_batches"),
    ("", "configured.json", None, "sequence_evaluation_batches"),
    ("legacy", "configured.json", None, "sequence_evaluation_batches"),
    ("unknown_engine", "configured.json", None, "sequence_evaluation_batches"),
    ("sequence_evaluation_batches", None, None, "TREX_TRANCHE_CONFIG"),
    ("sequence_evaluation_batches", "", None, "TREX_TRANCHE_CONFIG"),
    ("sequence_evaluation_batches", "   ", None, "TREX_TRANCHE_CONFIG"),
    ("sequence_evaluation_batches", "configured.json", "task_portfolio", "task_portfolio"),
])
def test_controller_rejects_other_or_unconfigured_engine_before_resources(
        tmp_path, monkeypatch, policy, config, task_mode, diagnostic):
    for name, value in (("TREX_EVALUATION_POLICY", policy),
                        ("TREX_TRANCHE_CONFIG", config), ("TREX_POLICY_MODE", task_mode)):
        if value is not None:
            monkeypatch.setenv(name, value)
    _forbid_controller_resources(monkeypatch)
    with pytest.raises(controller.ControllerStartupError, match=diagnostic):
        controller.main(_controller_argv(tmp_path))
    assert not (tmp_path / "new-archive").exists()


@pytest.mark.parametrize("problem", ["missing", "directory", "malformed_json"])
def test_controller_config_file_failure_precedes_archive_and_runtime_preflight(
        tmp_path, monkeypatch, problem):
    config_path = tmp_path / "controller.json"
    if problem == "directory":
        config_path.mkdir()
    elif problem == "malformed_json":
        config_path.write_text('{"mode":')
    monkeypatch.setenv("TREX_EVALUATION_POLICY", "sequence_evaluation_batches")
    monkeypatch.setenv("TREX_TRANCHE_CONFIG", str(config_path))
    _forbid_controller_resources(monkeypatch)
    with pytest.raises(controller.ControllerStartupError) as raised:
        controller.main(_controller_argv(tmp_path))
    assert str(config_path) in str(raised.value)
    assert not (tmp_path / "new-archive").exists()


def test_controller_config_storage_failure_keeps_original_error(tmp_path, monkeypatch):
    config_path = tmp_path / "controller.json"
    error = OSError(errno.EIO, "fixture transient storage failure", str(config_path))
    read_text = Path.read_text

    def fail_config_read(path, *args, **kwargs):
        if path == config_path:
            raise error
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_config_read)
    monkeypatch.setenv("TREX_EVALUATION_POLICY", "sequence_evaluation_batches")
    monkeypatch.setenv("TREX_TRANCHE_CONFIG", str(config_path))
    _forbid_controller_resources(monkeypatch)
    with pytest.raises(OSError) as raised:
        controller.main(_controller_argv(tmp_path))
    assert raised.value is error
    assert not (tmp_path / "new-archive").exists()


def _unsupported_engine_file(tmp_path):
    """Author a campaign file naming the unsupported ``legacy`` goal profile and engine.

    Omitted execution fields mean the common campaign; this file is rejected at
    campaign-config load. Target, run, LLM and scientific/numeric inputs remain the
    fixture's originals.
    """
    return _campaign_file(tmp_path, extra={"execution": {
        "campaign_goal_profile": "legacy", "information_profile": "legacy",
        "planner_card_profile": "legacy_structural_v1", "controller_policy": "legacy",
        "evaluation_policy": "legacy", "canonical_observation_profile": "native_af2",
        "af2_protocol": "af2_legacy_refold", "structural_diversity_profile": "legacy"}})


def _forbid_launch_resources(monkeypatch):
    from trex.campaign import submission

    for name in ("preflight_campaign", "campaign_run_lock", "write_campaign_artifacts",
                 "write_campaign_provenance", "_local_server"):
        monkeypatch.setattr(campaign_cli, name, _unexpected_resource)
    monkeypatch.setattr(controller, "main", _unexpected_resource)
    monkeypatch.setattr(public_cli.subprocess, "run", _unexpected_resource)
    monkeypatch.setattr(submission, "reserve_submission", _unexpected_resource)
    monkeypatch.setattr(public_cli, "_profile_environment", lambda *args, **kwargs: {})


LEGACY_REMOVED = "campaign_goal_profile legacy is not supported; use structural_campaign"


def _tree(root):
    return sorted(str(path.relative_to(root)) for path in root.rglob("*"))


@pytest.mark.parametrize("command", [["design"]])
@pytest.mark.parametrize("dry_run", [False, True])
def test_campaign_execution_rejects_legacy_goal_profile_at_load_before_preflight_or_writes(
        tmp_path, monkeypatch, capsys, command, dry_run):
    # Campaign files naming the unsupported ``legacy`` goal profile are rejected at
    # campaign-config load, before the engine check, preflight or any write.
    source = _unsupported_engine_file(tmp_path)
    with pytest.raises(ConfigError, match=r"campaign_goal_profile legacy is not supported"):
        load_campaign(source)
    _forbid_launch_resources(monkeypatch)
    before = _tree(tmp_path)
    argv = [*command, str(source), *(["--dry-run"] if dry_run else [])]
    assert main(argv) == 4
    assert LEGACY_REMOVED in capsys.readouterr().err
    assert _tree(tmp_path) == before


def _file_hashes(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


def test_legacy_show_status_and_archive_readers_preserve_raw_history(
        tmp_path, monkeypatch, capsys):
    source = _unsupported_engine_file(tmp_path)
    archive, launches = _mixed_archive(tmp_path / "historical-archive")
    archive.append(DispatchRecord("D-old", "dispatch-tick", "historical", "started",
                                  launch_id="L-historical"))
    result = ResultRecord("R-old", ["historical"], "custom_001", "complexa_beam", 
                          {"pLDDT": 95.},   .01, "ok")
    archive.append(result)
    before = _file_hashes(tmp_path)
    monkeypatch.setenv("TREX_EVALUATION_POLICY", "unknown_engine")
    monkeypatch.setenv("TREX_POLICY_MODE", "task_portfolio")
    _forbid_launch_resources(monkeypatch)

    # Such a campaign file is not shown (rejected at load); recorded archives stay readable.
    assert main(["campaign", "show", str(source), "--json"]) == 2
    assert LEGACY_REMOVED in capsys.readouterr().err
    assert main(["status", str(archive.root), "--json"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["execution"]["launch_status"] == {"selected": 2, "rejected": 1}
    assert status["execution"]["dispatch_status"] == {"started": 1}
    assert status["execution"]["result_exit_status"] == {"ok": 1}
    reader = Archive(archive.root)
    assert [to_jsonable(row) for row in reader.iter_records(LaunchDecision)] == [
        to_jsonable(row) for row in launches]
    assert [to_jsonable(row) for row in reader.iter_records(ResultRecord)] == [to_jsonable(result)]
    assert _file_hashes(tmp_path) == before
