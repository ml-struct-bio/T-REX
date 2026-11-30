"""Configuration, deadline and scoring identity contracts for the shared runtime."""
import hashlib
import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from trex.af2_protocol import annotate_native_result, refilter_protocol, protocol_hash
from trex.campaign.config import parse_campaign, ConfigError
from trex.campaign.models import RunConfig
from trex.execution.adaptive_progress import AdaptiveTimeoutConfig, read_progress
from trex.execution.deadline import allocation_deadline, remaining_call_seconds
from trex.llm.local_server import physical_gpu, managed_local_server
from trex.tests.fixtures.controller_integration_failure_reproductions import slot_at, record
from trex.tests.fixtures.target_frame_adaptive_progress import event
from trex.tests.fixtures.binder_aligned_report import report  # noqa: F401  synthetic audited AF2 report fixture


def campaign_file(tmp_path, llm, workers=None):
    path = tmp_path / "campaign.yaml"
    path.write_text(yaml.safe_dump({'schema': 'trex.campaign', "target": {"name": "fixture"},
        "run": {"archive_root": "archive", "worker_gpus": workers or ["0", "1", "2", "3"],
                "llm_gpu": (llm.get("server") or {}).get("gpu"),
                "max_wall_hours": RunConfig.max_wall_hours},
        "execution": {"tranche_config_path": str(Path(__file__).parents[2] / "config/campaigns/structural.template.json")},
        "llm": llm}))
    return path


def test_qwen_config_is_explicit_and_does_not_require_claude(tmp_path, monkeypatch):
    import trex.llm.registry as registry
    def forbidden(*a, **k):
        raise AssertionError("Claude must not be created")
    monkeypatch.setattr(registry, "ClaudeCLIClient", forbidden)
    llm = {"profile": "qwen_v1", "model": registry.LOCAL_QWEN_MODEL, "base_url": "http://127.0.0.1:12999/v1",
           "server": {"python": "serving/bin/python", "model_path": "weights", "model_manifest": "manifest.json", "gpu": "0"}}
    config = parse_campaign(campaign_file(tmp_path, llm, ["1", "2", "3"]))
    assert config.llm.effort is None
    assert config.llm.server["gpu"] == "0"
    assert config.run.worker_gpus == ("1", "2", "3")


@pytest.mark.parametrize("gpu", ["0", "00"], ids=["qwen_server_cannot_share_a_worker_gpu",
                                                    "gpu_index_alias_cannot_bypass_overlap_check"])
def test_qwen_server_cannot_share_a_worker_gpu(tmp_path, gpu):
    llm = {"profile": "qwen_v1", "model": "vllm/Qwen/Qwen3.6-27B-FP8", "base_url": "http://127.0.0.1:12999/v1",
           "server": {"python": "p", "model_path": "m", "model_manifest": "h", "gpu": gpu}}
    with pytest.raises(ConfigError, match="must not be a worker GPU"):
        parse_campaign(campaign_file(tmp_path, llm))


def test_claude_config_rejects_server_and_endpoint(tmp_path):
    with pytest.raises(ConfigError):
        parse_campaign(campaign_file(tmp_path, {"model": "claude-cli/claude-opus-5", "base_url": "http://127.0.0.1:8000/v1"}))


def test_worker_and_server_masks_respect_slurm_uuid_mapping(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-first,GPU-second,GPU-third,GPU-fourth")
    assert physical_gpu("0") == "GPU-first"
    assert physical_gpu("3") == "GPU-fourth"
    with pytest.raises(ValueError):
        physical_gpu("4")


def test_no_server_config_never_starts_or_stops_an_external_server(tmp_path, monkeypatch):
    monkeypatch.setenv("TREX_LOCAL_SERVER_CONFIG", "{}")
    monkeypatch.setattr("trex.llm.local_server.subprocess.Popen", Mock(side_effect=AssertionError("must not launch")))
    with managed_local_server(tmp_path):
        pass


def test_deadline_caps_calls_and_includes_allocation_startup(monkeypatch):
    monkeypatch.setenv("TREX_ALLOCATION_DEADLINE_EPOCH", "200")
    assert allocation_deadline(1, now=100) == 200
    monkeypatch.setenv("TREX_PLANNING_DEADLINE_EPOCH", "150")
    monkeypatch.setattr("trex.execution.deadline.time.time", lambda: 140)
    assert remaining_call_seconds(300) == 10
    monkeypatch.setattr("trex.execution.deadline.time.time", lambda: 150)
    with pytest.raises(TimeoutError):
        remaining_call_seconds(300)


def test_progress_from_wrong_protocol_cannot_extend_launch(tmp_path):
    path = tmp_path / "trex_progress.jsonl"
    path.write_text(json.dumps(event(protocol="wrong")) + "\n")
    evidence = read_progress(path, family="complexa_beam", candidate_id="c", launched_at=0, now=5500,
        config=AdaptiveTimeoutConfig(enabled=True), expected_protocol_id="expected")
    assert evidence.valid_observations == 0


def test_native_protocol_name_is_kept_and_the_expected_launch_identity_checked(tmp_path):
    path = tmp_path / "trex_progress.jsonl"
    row = event(protocol="native_model_1")
    row["launch_protocol_id"] = "expected"
    path.write_text(json.dumps(row) + "\n")
    evidence = read_progress(path, family="complexa_beam", candidate_id="c", launched_at=0, now=5500,
        config=AdaptiveTimeoutConfig(enabled=True), expected_protocol_id="expected")
    assert evidence.valid_observations == 1


def test_campaign_protocol_does_not_change_legacy_numerical_defaults():
    args = dict(model_names=["model_1_multimer_v3"], num_recycles=3, use_initial_guess=True)
    legacy = refilter_protocol("af2_legacy_refold", **args)
    refold = refilter_protocol("af2_refold", **args)
    for key in ("use_bfloat16", "use_remat", "rm_binder_seq"):
        assert legacy[key] is False and refold[key] is True
    assert protocol_hash(legacy) != protocol_hash(refold)


@pytest.mark.native_library  # annotate_native_result's receipt verification of native final scores (native_af2 only)
def test_native_final_result_requires_matching_protocol_and_structure_receipt(tmp_path, monkeypatch):
    monkeypatch.setenv("TREX_AF2_PROTOCOL", "af2_refold")
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", "native_af2")
    slot = slot_at(tmp_path)
    slot.proc = SimpleNamespace(_trex_progress_path=tmp_path / "trex_progress.jsonl", _trex_progress_protocol_id="launch")
    pdb = tmp_path / "fixture.pdb"
    pdb.write_text("test artifact")
    result = replace(record(slot), metrics={"pLDDT": 95, "iPAE": .1, "binder_scRMSD": 1}, artifacts={"pdb_path": str(pdb)})
    missing = annotate_native_result(slot, result)
    assert "pLDDT" not in missing.metrics
    directory = tmp_path / "af2_protocol_receipts"
    directory.mkdir()
    path = directory / (hashlib.sha256(str(pdb.resolve()).encode()).hexdigest() + ".json")
    actual = refilter_protocol("af2_refold", model_names=["model_1_multimer_v3"], num_recycles=3, use_initial_guess=True)
    receipt = {"candidate_id": slot.cand.candidate_id, "launch_protocol_id": "launch", "timestamp": 110,
               "actual": actual, "backprop": False, "use_initial_atom_pos": False,
               "pdb_sha256": hashlib.sha256(pdb.read_bytes()).hexdigest()}
    path.write_text(json.dumps(receipt))
    verified = annotate_native_result(slot, result)
    assert verified.metrics["pLDDT"] == 95
    assert verified.bins["scoring_protocol_status"] == "verified"
    pdb.write_text("changed after score")
    assert "pLDDT" not in annotate_native_result(slot, result).metrics


def test_packaged_native_producer_records_actual_settings_before_cleanup(tmp_path, monkeypatch):
    source = Path(__file__).parents[1] / "data/external/helpers/evaluation_events.py"
    spec = importlib.util.spec_from_file_location("native_protocol_fixture", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("TREX_AF2_PROGRESS_JSONL", str(tmp_path / "events.jsonl"))
    monkeypatch.setenv("TREX_CANDIDATE_ID", "c")
    monkeypatch.setenv("TREX_AF2_PROGRESS_PROTOCOL_ID", "launch")
    pdb = tmp_path / "fixture.pdb"
    pdb.write_text("fixture")
    evaluator = SimpleNamespace(model_nums=0, num_recycles=3, use_initial_guess=True, use_multimer=True,
        use_initial_atom_pos=False, model=SimpleNamespace(_model_names=["model_1_multimer_v3"],
        _lengths=[1, 2], _inputs={"rm_template_seq": np.array([False, True, True])},
        _args={"use_bfloat16": True, "use_remat": True}, opt={"dropout": False}))
    module.emit_protocol_receipt(pdb, evaluator, requires_grad=False, sequence=None)
    receipt = json.loads(next((tmp_path / "af2_protocol_receipts").glob("*.json")).read_text())
    assert receipt["actual"] == refilter_protocol("af2_refold", model_names=["model_1_multimer_v3"], num_recycles=3, use_initial_guess=True)


def test_packaged_overlay_bytes_and_helpers_match_manifest():
    from trex.runtime_overlays import manifest
    root = Path(__file__).parents[2]
    for spec in manifest()["overlays"].values():
        patch = (root / "external/patches" / spec["patch"]).read_bytes()
        assert hashlib.sha256(patch).hexdigest() == spec["patch_sha256"]
        assert patch == (root / "trex/data/external/patches" / spec["patch"]).read_bytes()
        for relative, hashes in spec["files"].items():
            if hashes["before_sha256"] is None:
                helper = root / "trex/data/external/helpers" / Path(relative).name
                assert hashlib.sha256(helper.read_bytes()).hexdigest() == hashes["after_sha256"]


def test_owned_qwen_server_is_stopped_when_controller_fails(tmp_path, monkeypatch):
    from trex.llm import local_server
    probe = Mock()
    probe.__enter__ = Mock(return_value=probe)
    probe.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(local_server.socket, 'socket', Mock(return_value=probe))
    process = SimpleNamespace(poll=lambda: None)
    start = Mock(return_value=process)
    stop = Mock()
    monkeypatch.setattr(local_server.subprocess, 'Popen', start)
    monkeypatch.setattr(local_server, 'check_endpoint', Mock())
    monkeypatch.setattr('trex.backends.process_management.terminate_process_group', stop)
    import os
    import sys
    import shutil
    serving_bin = tmp_path / 'serving' / 'bin'
    serving_bin.mkdir(parents=True)
    serving_python = serving_bin / 'python'
    serving_python.symlink_to(sys.executable)
    ninja = serving_bin / 'ninja'
    ninja.write_text('#!/bin/sh\nexit 0\n')
    ninja.chmod(0o700)
    inherited_path = '/usr/bin:/bin'
    monkeypatch.setenv('PATH', inherited_path)
    monkeypatch.setenv('TREX_LOCAL_SERVER_CONFIG', json.dumps({'python': str(serving_python),
        'model_path': str(tmp_path), 'gpu': '0', 'startup_timeout_s': 20, 'max_model_len': 65536,  # exists
        'gpu_memory_utilization': .9}))
    monkeypatch.setenv('TREX_VLLM_BASE_URL', 'http://127.0.0.1:12999/v1')
    monkeypatch.delenv('TREX_ALLOCATION_DEADLINE_EPOCH', raising=False)
    monkeypatch.delenv('SLURM_JOB_END_TIME', raising=False)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-llm,GPU-worker')
    with pytest.raises(RuntimeError, match='controller fixture'):
        with managed_local_server(tmp_path):
            raise RuntimeError('controller fixture')
    child_env = start.call_args.kwargs['env']
    assert child_env['CUDA_VISIBLE_DEVICES'] == 'GPU-llm'
    assert child_env['PATH'] == str(serving_bin) + os.pathsep + inherited_path
    assert shutil.which('ninja', path=child_env['PATH']) == str(ninja)
    assert start.call_args.args[0][0] == str(serving_python)
    assert os.environ['PATH'] == inherited_path
    stop.assert_called_once_with(process)


def test_refilter_stale_input_or_prediction_cannot_mint_canonical_metrics(tmp_path, report, structural_campaign_profile):
    # The campaign parser branch: an audited AF2 report (structural_campaign <-> canonical_af2_binder_aligned) whose
    # recorded execution input does not match the launch's expected input.
    from trex.tests.fixtures.af2_refilter_strict_basis import _parse_audited
    from trex.refilter_roles import CANONICAL_SCORE_CONVERSION
    assert 'pLDDT' in _parse_audited(tmp_path, report, CANONICAL_SCORE_CONVERSION).metrics
    report['execution_input']['seed'] = 41
    result = _parse_audited(tmp_path, report, CANONICAL_SCORE_CONVERSION)
    assert 'pLDDT' not in result.metrics and result.bins['scoring_protocol_status'] == 'missing_or_mismatched'


def test_fresh_slurm_job_cannot_rely_on_login_node_loopback(tmp_path):
    # The current config parser rejects the missing per-job server before submission.
    with pytest.raises(ConfigError, match='requires llm.server'):
        parse_campaign(campaign_file(tmp_path, {'profile': 'qwen_v1',
            'model': 'vllm/Qwen/Qwen3.6-27B-FP8',
            'base_url': 'http://127.0.0.1:12999/v1'}, ['1', '2', '3']))
