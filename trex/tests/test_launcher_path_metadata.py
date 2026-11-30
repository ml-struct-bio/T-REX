"""Launcher metadata must identify the actual child log without flattening outputs."""
from types import SimpleNamespace

import pytest

from trex.backend_extensions import BackendCommand
from trex.backends import complexa
from trex.methods import runtime_settings
from trex.native import launch


@pytest.mark.parametrize("family", [
    "af2_refilter", "proteinmpnn", "complexa_beam", "pxdesign",
])
def test_launch_metadata_matches_open_log_and_preserves_native_output(tmp_path, monkeypatch, family):
    worker = tmp_path / "worker"
    parent = tmp_path / "parent.pdb"
    parent.write_text("fixture input")
    executable = tmp_path / "python"
    executable.touch()
    runtime = SimpleNamespace(
        complexa_python=executable, af2_data_dir=tmp_path,
        community_models_root=tmp_path, repo_root=tmp_path,
        proteinmpnn_dir=tmp_path, proteinmpnn_weights=tmp_path,
        complexa_repo=tmp_path,
    )
    candidate = SimpleNamespace(candidate_id="candidate", method_family=family, config_delta={})
    seen = {}

    def popen(argv, **kwargs):
        seen["argv"], seen["popen"] = argv, kwargs
        # Exercise the same handle the child inherits, not another path formula.
        kwargs["stdout"].write("child log fixture\n")
        kwargs["stdout"].flush()
        return SimpleNamespace(pid=123)

    monkeypatch.setattr(launch.subprocess, "Popen", popen)
    monkeypatch.setattr(launch, "_physical_gpu", lambda gpu: "physical-" + gpu)
    monkeypatch.setattr(launch, "_credential_free_environment", lambda extra=None: dict(extra or {}))
    monkeypatch.setattr(launch, "_apply_worker_memory_environment", lambda env, values: {})
    monkeypatch.setattr(launch, "_extension_memory_environment", lambda name: {})
    native_output = worker

    def prepare(**kwargs):
        seen["prepare"] = kwargs
        worker.mkdir(parents=True, exist_ok=True)
        return SimpleNamespace(
            argv=("native-worker",), environment={"TREX_AF2_PROGRESS_PROTOCOL_ID": "protocol"},
            cwd=None, output_dir=native_output,
        )

    for name in ("prepare_af2_refilter_launch",
                 "prepare_proteinmpnn_launch"):
        monkeypatch.setattr(launch, name, prepare)

    if family == "af2_refilter":
        # This test inspects the one-shot Popen launch; the resident mode has its own tests.
        monkeypatch.setenv("TREX_AF2_EVALUATOR_MODE", "per_process")
        process, output = launch._exec_af2_refilter_async(
            candidate, worker, parent, "A,C", "B", "1", runtime_paths=runtime, campaign_seed=17)
        assert seen["prepare"]["target_chain"] == "A,C"
        assert seen["prepare"]["binder_chain"] == "B"
    elif family == "proteinmpnn":
        process, output = launch._exec_proteinmpnn_async(
            candidate, worker, parent, "1", runtime_paths=runtime, campaign_seed=17)
    elif family == "complexa_beam":
        monkeypatch.setattr(launch, "build_complexa_overrides", lambda **kwargs: ["fixture=true"])
        monkeypatch.setattr(complexa, "effective_complexa_config", lambda *args: {})
        monkeypatch.setattr(complexa, "initial_default_record", lambda *args: None)
        monkeypatch.setattr(complexa, "phase_workload", lambda *args: {})
        monkeypatch.setattr(complexa, "progress_protocol_id", lambda *args: "protocol")
        monkeypatch.setattr(runtime_settings, "runtime_record", lambda *args: None)

        def shell(**kwargs):
            seen["shell"] = kwargs
            return "exec native-worker"

        monkeypatch.setattr(launch, "build_complexa_shell_command", shell)
        process, output = launch._exec_complexa_async(
            candidate, worker, "T", "logical", "1", runtime_paths=runtime,
            campaign_seed=17, output_namespace="retry")
        native_output = worker.resolve() / "inference" / "search_binder_local_pipeline_T_logical_aretry"
        assert process._trex_progress_path == seen["shell"]["progress_path"]
        assert process._trex_progress_path == worker.resolve() / "trex_progress.jsonl"
        assert seen["argv"] == ["bash", "-c", "exec native-worker"]
    else:
        native_output = worker.resolve() / "nested" / "results"
        command = BackendCommand(argv=("native-worker",), output_dir=native_output)
        adapter = SimpleNamespace(build_command=lambda context: command)
        process, output = launch._exec_extension_async(
            adapter, SimpleNamespace(candidate=candidate), worker, gpu_id="1")

    assert output == native_output
    actual_log = seen["popen"]["stdout"]
    assert actual_log.closed
    assert str(process._trex_worker_log_path) == actual_log.name
    assert process._trex_worker_log_path.read_text() == "child log fixture\n"
    assert process._trex_worker_log_path.parent == (worker.resolve() if family == "complexa_beam" else worker)
    assert seen["popen"]["stderr"] == launch.subprocess.STDOUT
    assert seen["popen"]["start_new_session"] is True
    if family in {"af2_refilter", "proteinmpnn", "pxdesign"}:
        assert not hasattr(process, "_trex_progress_path")
    if family in {"complexa_beam", "pxdesign"}:
        assert output != process._trex_worker_log_path.parent
