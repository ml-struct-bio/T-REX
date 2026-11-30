"""CPU contracts for worker-local native output; no model or GPU is imported."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest

from trex.backends.complexa import (
    build_complexa_overrides,
    build_complexa_shell_command,
    progress_protocol_id,
)
from trex.campaign.runtime.paths import RuntimePaths
from trex.native.launch import _exec_complexa_async


FAMILIES = ("complexa_beam", "complexa_best_of_n", "complexa_fk_steering", "complexa_mcts")


@pytest.fixture(autouse=True)
def native_defaults(monkeypatch):
    for name in ("TREX_COMPLEXA_CONFIG_DIR", "TREX_BINDER_LENGTH_LIMITS",
                 "TREX_COMPLEXA_MCTS_DEFAULT", "TREX_COMPLEXA_REWARD_CONTRACT",
                 "TREX_COMPLEXA_MAX_BATCH_SIZE", "TREX_AF2_PROTOCOL",
                 "TREX_CAMPAIGN_GOAL_PROFILE"):
        monkeypatch.delenv(name, raising=False)


def _checkout(tmp_path):
    repo = tmp_path / "backend checkout"
    for name in ("src/proteinfoundation", "community_models/colabdesign", "configs", "ckpts"):
        (repo / name).mkdir(parents=True)
    for name in ("src/proteinfoundation/__init__.py", "community_models/colabdesign/__init__.py"):
        (repo / name).write_text("")
    (repo / "configs/search_binder_local_pipeline.yaml").write_text("fixture: true\n")
    (repo / "ckpts/complexa.ckpt").write_text("fixture checkpoint\n")
    (repo / "ckpts/complexa_ae.ckpt").write_text("fixture autoencoder\n")
    (repo / "environment-value").write_text("loaded-in-checkout\n")
    (repo / "env.sh").write_text(
        'export TREX_TEST_ENV="$(cat environment-value)"\n'
        'export TREX_TEST_SOURCE_DIRECTORY="$PWD"\n'
        'export XLA_PYTHON_CLIENT_PREALLOCATE=true\n'
        'printf "env:%s\\n" "$PWD" >> "$TREX_TEST_PHASES"\n')
    executable = tmp_path / "runtime/bin/real-python"
    executable.parent.mkdir(parents=True)
    executable.write_text(
        '#!/bin/bash\n'
        'if [ "$1" = "-c" ]; then printf "import:%s\\n" "$PWD" >> "$TREX_TEST_PHASES"; fi\n'
        f'exec {shlex.quote(sys.executable)} "$@"\n')
    executable.chmod(0o755)
    python = executable.with_name("python")
    python.symlink_to(executable.name)
    (repo / "src/proteinfoundation/generate.py").write_text('''import json, os, pathlib, sys, tempfile
root = pathlib.Path.cwd()
with open(os.environ["TREX_TEST_PHASES"], "a") as phases:
    phases.write("generation:" + str(root) + "\\n")
values = dict(arg[2:].split("=", 1) for arg in sys.argv if arg.startswith("++"))
assert "root_path" not in values, "Native setup must remain responsible for seed initialization"
config = pathlib.Path(sys.argv[sys.argv.index("--config-path") + 1])
assert config.is_absolute() and (config / "search_binder_local_pipeline.yaml").is_file()
for key in ("ckpt_path", "autoencoder_ckpt_path"):
    assert pathlib.Path(values[key]).is_absolute() and pathlib.Path(values[key]).exists()
# Reproduce only upstream setup's path/seed boundary, without importing its models.
seed = int(values["seed"]) + int(values["job_id"])
output = root / "inference" / (values["base_config_name"] + "_" + values["generation.task_name"] + "_" + values["run_name"])
output.mkdir(parents=True)
(root / "logs/hydra_outputs").mkdir(parents=True)
observation = dict(cwd=str(root), source_directory=os.environ["TREX_TEST_SOURCE_DIRECTORY"],
    environment=os.environ["TREX_TEST_ENV"], cuda=os.environ.get("CUDA_VISIBLE_DEVICES"),
    tmpdir=os.environ.get("TMPDIR"), tempfile_directory=tempfile.gettempdir(),
    allocator=os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"),
    config=str(config), values=values, seed=seed, output=str(output),
    progress=os.environ.get("TREX_AF2_PROGRESS_JSONL"),
    candidate=os.environ.get("TREX_CANDIDATE_ID"),
    protocol=os.environ.get("TREX_AF2_PROGRESS_PROTOCOL_ID"))
registry = config / "targets/targets_dict.yaml"
if registry.is_file():
    target = json.loads(registry.read_text())["target_dict_cfg"][values["generation.task_name"]]
    override = values.get("generation.target_dict_cfg." + values["generation.task_name"] + ".target_path")
    target_path = pathlib.Path(json.loads(override) if override else target["target_path"])
    observation["target_path"] = str(target_path)
    observation["target_content"] = target_path.read_text()
(output / "observed.json").write_text(json.dumps(observation))
''')
    return repo, python


def _hashes(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


def _overrides(repo, family, *, run_name="physical", seed_run_name="logical"):
    return build_complexa_overrides(
        family=family, candidate_id="candidate", config_delta={"nsteps": 40},
        target_id="fixture", run_name=run_name, repo=repo, campaign_seed=17,
        seed_run_name=seed_run_name)


def _child(repo, python, worker, tmpdir, family):
    worker.mkdir(parents=True)
    phases = (worker / "phases.txt").resolve()
    overrides = _overrides(repo, family)
    command = build_complexa_shell_command(
        repo=repo, python=python, overrides=overrides, worker_out=worker,
        progress_path=worker / "progress.jsonl", candidate_id="candidate")
    env = dict(os.environ, TMPDIR=str(tmpdir), CUDA_VISIBLE_DEVICES="GPU-fixture-2",
               TREX_TEST_PHASES=str(phases))
    result = subprocess.run(["bash", "-c", command], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    output = worker / "inference/search_binder_local_pipeline_fixture_physical"
    return json.loads((output / "observed.json").read_text()), phases.read_text().splitlines(), command


@pytest.mark.parametrize("family", FAMILIES)
def test_actual_child_sources_and_checks_checkout_then_generates_in_worker(tmp_path, monkeypatch, family):
    repo, python = _checkout(tmp_path)
    worker = tmp_path / ("deep_" * 25) / family
    tmpdir = tmp_path / "short-temp"
    tmpdir.mkdir()
    monkeypatch.setenv("TREX_AF2_PROTOCOL", "af2_refold")
    before, parent_cwd = _hashes(repo), Path.cwd()
    observed, phases, command = _child(repo, python, worker, tmpdir, family)
    assert phases == [f"env:{repo.resolve()}", f"import:{repo.resolve()}", f"generation:{worker.resolve()}"]
    assert observed["environment"] == "loaded-in-checkout"
    assert observed["source_directory"] == str(repo.resolve())
    assert observed["cwd"] == str(worker.resolve())
    assert observed["config"] == str((repo / "configs").resolve())
    assert observed["cuda"] == "GPU-fixture-2"
    assert observed["tmpdir"] == observed["tempfile_directory"] == str(tmpdir)
    assert observed["allocator"] == "false"
    assert observed["progress"] == str((worker / "progress.jsonl").resolve())
    assert observed["candidate"] == "candidate"
    assert observed["protocol"] == progress_protocol_id(_overrides(repo, family))
    expected_seed = int(hashlib.sha256(b"candidate|logical|s17").hexdigest()[:8], 16) % 1_000_000
    assert observed["seed"] == expected_seed
    assert observed["values"]["job_id"] == "0"
    assert observed["values"]["run_name"] == "physical"
    assert not any("trajectory" in key or "save_intermediate" in key for key in observed["values"])
    assert str(python) in command and str(python.resolve()) not in command
    assert _hashes(repo) == before
    assert Path.cwd() == parent_cwd
    assert not (worker / "tmp").exists()


def test_concurrent_workers_do_not_share_native_output_or_change_parent_cwd(tmp_path):
    repo, python = _checkout(tmp_path)
    tmpdir = tmp_path / "short-temp"
    tmpdir.mkdir()
    workers = [tmp_path / "campaign A/worker", tmp_path / "campaign B/worker"]
    before, parent_cwd = _hashes(repo), Path.cwd()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_child, repo, python, worker, tmpdir, "complexa_beam") for worker in workers]
        results = [future.result() for future in futures]
    assert {result[0]["output"] for result in results} == {
        str(worker.resolve() / "inference/search_binder_local_pipeline_fixture_physical") for worker in workers}
    assert all((worker / "logs/hydra_outputs").is_dir() for worker in workers)
    assert _hashes(repo) == before and Path.cwd() == parent_cwd


def test_relative_paths_are_bound_before_child_directory_changes(tmp_path, monkeypatch):
    repo, python = _checkout(tmp_path)
    worker, tmpdir = tmp_path / "worker", tmp_path / "short-temp"
    tmpdir.mkdir()
    monkeypatch.chdir(tmp_path)
    observed, _, _ = _child(repo.relative_to(tmp_path), python.relative_to(tmp_path),
                            worker.relative_to(tmp_path), tmpdir, "complexa_beam")
    assert observed["cwd"] == str(worker.resolve())
    assert observed["values"]["ckpt_path"] == str(repo.resolve() / "ckpts")
    assert observed["values"]["autoencoder_ckpt_path"] == str(repo.resolve() / "ckpts/complexa_ae.ckpt")


def test_import_origin_failure_stops_before_generation(tmp_path):
    repo, python = _checkout(tmp_path)
    (repo / "community_models/colabdesign/__init__.py").unlink()
    (repo / "community_models/colabdesign").rmdir()
    worker = tmp_path / "worker"
    worker.mkdir()
    phases = worker / "phases.txt"
    command = build_complexa_shell_command(repo=repo, python=python, overrides=_overrides(repo, "complexa_beam"),
                                           worker_out=worker)
    result = subprocess.run(["bash", "-c", command], env=dict(os.environ, TREX_TEST_PHASES=str(phases)),
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "Complexa/ColabDesign import escaped private checkout" in result.stderr
    assert phases.read_text().splitlines() == [f"env:{repo.resolve()}", f"import:{repo.resolve()}"]
    assert not (worker / "inference").exists() and not (repo / "inference").exists()


def _paths(tmp_path, repo, python):
    paths = RuntimePaths(*(tmp_path / name for name in (
        "repo", "external", "complexa", "legacy", "python", "bg", "bgbin", "bgcache")))
    return replace(paths, complexa_repo=repo, complexa_python=python)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("namespace", [None, "retry2"])
def test_launcher_returns_actual_native_directory_and_preserves_launch_settings(tmp_path, monkeypatch, family, namespace):
    repo, python = _checkout(tmp_path)
    worker, tmpdir = tmp_path / "worker", tmp_path / "short-temp"
    tmpdir.mkdir()
    monkeypatch.setenv("TMPDIR", str(tmpdir))
    monkeypatch.setenv("TREX_TEST_PHASES", str(worker / "phases.txt"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-zero,GPU-one")
    candidate = SimpleNamespace(method_family=family, candidate_id="candidate", config_delta={"nsteps": 40})
    before, parent_cwd = _hashes(repo), Path.cwd()
    proc, output = _exec_complexa_async(candidate, worker, "fixture", "logical", "1",
        runtime_paths=_paths(tmp_path, repo, python), campaign_seed=17, output_namespace=namespace)
    assert proc is not None
    assert proc.wait(timeout=30) == 0, (worker / "worker.log").read_text()
    physical = "logical_aretry2" if namespace else "logical"
    expected = worker.resolve() / "inference" / f"search_binder_local_pipeline_fixture_{physical}"
    assert output == expected and (output / "observed.json").is_file()
    observed = json.loads((output / "observed.json").read_text())
    receipt = json.loads((worker / "launch_configuration.json").read_text())
    assert observed["cuda"] == "GPU-one"
    assert observed["tmpdir"] == str(tmpdir)
    assert receipt["native_overrides"] == _overrides(repo, family, run_name=physical)
    assert receipt["effective_config"] == candidate.config_delta
    assert receipt["requested_config"] == candidate.config_delta
    assert receipt["storage"] == dict(working_directory=str(worker.resolve()), output_directory=str(expected),
                                      inherited_tmpdir=str(tmpdir))
    assert proc._trex_progress_path == worker.resolve() / "trex_progress.jsonl"
    assert proc._trex_progress_protocol_id == receipt["progress_protocol_id"] == observed["protocol"]
    assert _hashes(repo) == before and Path.cwd() == parent_cwd


def test_prepared_config_stays_absolute_after_child_move(tmp_path, monkeypatch):
    repo, python = _checkout(tmp_path)
    prepared = tmp_path / "prepared/configs"
    prepared.mkdir(parents=True)
    (prepared / "search_binder_local_pipeline.yaml").write_text("fixture: prepared\n")
    binding = {"schema": "trex.complexa-target-binding.v1",
               "generation_repo": str(repo.resolve()), "config_directory": str(prepared.resolve())}
    for name in ("target_pdb", "constraint"):
        path = tmp_path / name
        path.write_text("fixture input\n")
        binding[name + "_path"] = str(path)
        binding[name + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (prepared.parent / "binding.json").write_text(json.dumps(binding))
    monkeypatch.setenv("TREX_COMPLEXA_CONFIG_DIR", str(prepared))
    tmpdir = tmp_path / "short-temp"
    tmpdir.mkdir()
    before = _hashes(prepared.parent)
    observed, _, _ = _child(repo, python, tmp_path / "worker", tmpdir, "complexa_mcts")
    assert observed["config"] == str(prepared.resolve())
    assert _hashes(prepared.parent) == before


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("absolute", [False, True])
def test_selected_native_and_preserved_target_path_keeps_same_file(tmp_path, monkeypatch, prepared, absolute):
    repo, python = _checkout(tmp_path)
    target = repo / "assets/target's [quoted] (a,b)=1; $literal.pdb"
    target.parent.mkdir()
    target.write_text("unchanged fixture target\n")
    native_path = str(target.resolve()) if absolute else "./" + str(target.relative_to(repo))
    config = repo / "configs"
    if prepared:
        config = tmp_path / "prepared/configs"
        config.mkdir(parents=True)
        (config / "search_binder_local_pipeline.yaml").write_text("fixture: prepared\n")
        constraint = tmp_path / "constraint.json"
        constraint.write_text("{}\n")
        binding = {"schema": "trex.complexa-target-binding.v1", "generation_repo": str(repo.resolve()),
                   "config_directory": str(config.resolve()), "target_entry": "preserved"}
        for name, path in (("target_pdb", target), ("constraint", constraint)):
            binding[name + "_path"] = str(path)
            binding[name + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        (config.parent / "binding.json").write_text(json.dumps(binding))
        monkeypatch.setenv("TREX_COMPLEXA_CONFIG_DIR", str(config))
    registry = config / "targets/targets_dict.yaml"
    registry.parent.mkdir()
    registry.write_text(json.dumps({"target_dict_cfg": {
        "fixture": {"target_path": native_path}, "unused": {"target_path": "./missing.pdb"}}}))
    before = _hashes(repo), registry.read_bytes()
    tmpdir = tmp_path / "short-temp"
    tmpdir.mkdir()
    observed, _, command = _child(repo, python, tmp_path / "worker", tmpdir, "complexa_best_of_n")
    assert observed["target_path"] == str(target.resolve())
    assert observed["target_content"] == "unchanged fixture target\n"
    path_overrides = [value for value in _overrides(repo, "complexa_best_of_n") if ".target_path=" in value]
    assert len(path_overrides) == (0 if absolute else 1)
    if path_overrides:
        assert json.loads(path_overrides[0].split("=", 1)[1]) == str(target.resolve())
        assert path_overrides[0] in shlex.split(command)
    assert observed["protocol"] == progress_protocol_id(_overrides(repo, "complexa_best_of_n"))
    assert (_hashes(repo), registry.read_bytes()) == before
