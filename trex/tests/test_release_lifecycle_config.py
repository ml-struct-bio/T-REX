"""Run lifecycle, configuration, credential isolation and portability contracts.

One test (or a small group) per contract, grouped by topic.
"""
from __future__ import annotations

import hashlib
import json

import pytest

from trex import campaign_entry as ce
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa: F401
from trex.tests.fixtures.tranche_controller import bridge  # noqa: F401
from trex.tests.fixtures.tranche_loop_async import harness  # noqa: F401
from trex.tests.fixtures.campaign_entry_prepare_and_approve import definition  # noqa: F401


def _synthetic_prepare(target_campaign, tmp_path, monkeypatch, *, registry_extra=None, config=None):
    """Real prepare on a synthetic target (no cluster data; evaluator and verification
    mocked), like test_target_neutral_prepare; returns (exit code, run directory)."""
    from trex.identity import digest
    from trex.tests.fixtures.campaign_entry_prepare_and_approve import EVALUATOR, _prepare_args, method_receipt
    config = config or target_campaign("SYNTHETIC_NEW_PROTEIN")
    receipt = method_receipt(tmp_path, "complexa_beam", target_sha=digest("previously tested target"))
    report = tmp_path / "evaluator.json"
    report.write_text("{}")
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps(dict(
        schema=ce.REGISTRY_SCHEMA, campaign="previous_qualified_campaign",
        target_structure_sha256=digest("previous target structure"), methods={"complexa_beam": receipt},
        evaluator={"preflight_report": ce._ref(report)}, **(registry_extra or {}))))
    native = tmp_path / "native_generator"
    (native / "configs/targets").mkdir(parents=True)
    (native / "configs/targets/targets_dict.yaml").write_text("target_dict_cfg: {}\n")
    installation = tmp_path / "installation.env"
    installation.write_text(f"TMPDIR=/tmp/trex_neutral_test\nTREX_CLAUDE_BINARY=/opt/claude\nTREX_COMPLEXA_REPO={native}\n")
    monkeypatch.setattr(ce, "check_evaluator", lambda ref, defn, **kw: dict(report=ref, profile=EVALUATOR,
                                                                            runtime_wall_seconds=40.))

    def fake_verification(run, **kw):
        (run / ce.FILES["resolved_methods"]).write_text("{}")
        return {"status": "passed", "summary": {"fixture": "native/provider not run"}}
    monkeypatch.setattr(ce, "run_verification", fake_verification)
    run = tmp_path / "prepared_run"
    return ce.prepare(_prepare_args(run, registry, installation, **{"--config": str(config)})), run


# --------------------------------------------------------------------------- evaluator aliases at prepare

def test_unloaded_evaluator_alias_needs_methods_runtime_not_a_crash(monkeypatch):
    from trex.methods.registry import MethodRegistry
    monkeypatch.delenv("TREX_BACKEND_PLUGINS", raising=False)  # trex_esmfold2.adapter:full is not loaded
    monkeypatch.setenv("TREX_DISABLE_ENTRYPOINT_BACKENDS", "1")
    registry = MethodRegistry.discover()
    assert registry.observations["esmfold2_complex_prediction"].evaluation.evaluator_family == "esmfold2_full"
    assert registry.get("esmfold2_full") is None and "esmfold2_full" in registry.legacy_aliases
    configured = {"kind": "complex_prediction"}
    # registry.require raised UnknownMethodError here (prepare failed); the alias needs methods_runtime.
    assert ce.observations_need_methods_runtime(registry, {"esmfold2_complex_prediction": configured}) is True
    assert ce.observations_need_methods_runtime(registry, {"esmfold2_complex_prediction": configured}) is True
    # Built-in evaluators and first-party observation workers need none (unchanged).
    for protocol in ("canonical_af2_binder_aligned", "boltz2_complex_prediction", "protenix_complex_prediction", "mouse_af2_refold"):
        assert ce.observations_need_methods_runtime(registry, {protocol: configured}) is False


def test_prepare_requires_methods_runtime_through_the_helper():
    import inspect
    source = inspect.getsource(ce.prepare)
    assert "observations_need_methods_runtime(MethodRegistry.discover(), observations)" in source
    assert ".require(" not in source.split("plugin_observation =")[1].split("\n")[0]


def test_prepare_registers_the_snapshot_plugin_declaring_an_unloaded_evaluator(target_campaign, tmp_path,
                                                                                      monkeypatch):
    """A target-neutral campaign whose esmfold2_complex_prediction observation names the
    unloaded esmfold2_full alias prepares; the declaring snapshot plugin is in the run profile."""
    import shlex
    import yaml
    from trex.identity import digest
    from trex.observations import protocols
    monkeypatch.delenv("TREX_BACKEND_PLUGINS", raising=False)  # trex_esmfold2.adapter:full is not loaded
    monkeypatch.setenv("TREX_DISABLE_ENTRYPOINT_BACKENDS", "1")
    pid = "esmfold2_complex_prediction"
    config = target_campaign("SYNTHETIC_NEW_PROTEIN")
    template = json.loads((ce.REPO_ROOT / "config/campaigns/structural.template.json").read_text())
    template["optional"] = {"observations": {pid: {"kind": "complex_prediction", "lane": "optional"}}}
    (config.parent / "observed.template.json").write_text(json.dumps(template))
    raw = yaml.safe_load(config.read_text())
    raw["execution"]["tranche_config_path"] = "observed.template.json"
    config.write_text(yaml.safe_dump(raw))
    receipt = tmp_path / "observation_receipt.json"
    receipt.write_text(json.dumps({"target_profile_sha256": digest(ce.build_target_profile(ce.load_definition(config)))}))
    runtime = tmp_path / "methods_runtime.json"
    runtime.write_text("{}")
    # Receipt contents are the observation tests' subject; this one exercises registration only.
    monkeypatch.setattr(protocols, "verify_qualification", lambda adapter, protocol_id, entry: {"status": "qualified"})
    monkeypatch.setattr(protocols, "attempt_cap_s", lambda adapter, protocol_id, entry: 300.)
    monkeypatch.setattr(protocols, "package_files", lambda protocol_id, entry: {})
    code, run = _synthetic_prepare(target_campaign, tmp_path, monkeypatch, config=config, registry_extra={
        "observations": {pid: ce._ref(receipt)}, "methods_runtime": ce._ref(runtime)})
    assert code == 3  # mock receipts cannot supply provider/acceptance gates
    assert json.loads((run / ce.FILES["observation_protocols"]).read_text())["status"][pid]["status"] == "configured"
    env = dict(line.split("=", 1) for line in (run / ce.FILES["runtime_profile"]).read_text().splitlines()
               if line.startswith(("TREX_BACKEND_PLUGINS=", "PYTHONPATH=")))
    assert "trex_esmfold2.adapter:full" in shlex.split(env["TREX_BACKEND_PLUGINS"])[0].split(",")
    assert str(run / "source/plugins/trex-esmfold2/src") in shlex.split(env["PYTHONPATH"])[0].split(":")
    assert (run / ce.FILES["methods_runtime"]).is_file()  # observations_need_methods_runtime agrees


def test_evaluator_plugin_comes_from_the_snapshot_declaration(tmp_path, monkeypatch):
    """The plugin's own trex.backends entry point decides; no declaring plugin is a PrepareError."""
    from types import SimpleNamespace
    monkeypatch.delenv("TREX_BACKEND_PLUGINS", raising=False)
    monkeypatch.setenv("TREX_DISABLE_ENTRYPOINT_BACKENDS", "1")
    pid = "esmfold2_complex_prediction"
    definition = SimpleNamespace(methods={}, template={"resolved_parts": {}, "observations": {pid: {"kind": "complex_prediction"}}})
    configured = {pid: {"status": "configured"}}

    def plugin(name, points):
        (tmp_path / "plugins" / name / "src").mkdir(parents=True)
        (tmp_path / "plugins" / name / "pyproject.toml").write_text(
            f'[project]\nname = "{name}"\n[project.entry-points."trex.backends"]\n{points}\n')
    plugin("trex-other", 'other = "trex_other.adapter:create_adapter"')
    with pytest.raises(ce.PrepareError, match=r"'esmfold2_full'.*no plugin.*declares it.*trex.backends"):
        ce.plugin_environment(definition, {}, configured, tmp_path)
    plugin("trex-renamed", 'esmfold2_full = "trex_renamed.adapter:full"')
    env = ce.plugin_environment(definition, {}, configured, tmp_path)
    assert env["TREX_BACKEND_PLUGINS"] == "trex_renamed.adapter:full"
    assert env["PYTHONPATH"].split(":")[1:] == [str(tmp_path / "plugins/trex-renamed/src")]
    plugin("trex-twin", 'esmfold2_full = "trex_twin.adapter:full"')
    with pytest.raises(ce.PrepareError, match="several snapshot plugins"):
        ce.plugin_environment(definition, {}, configured, tmp_path)


# --------------------------------------------------------------------------- campaign memory path

def test_null_memory_clears_an_inherited_memory_path(tmp_path, monkeypatch):
    from trex.campaign.config import load_campaign
    from trex.campaign.environment import applied_environment
    from trex.cross_campaign_memory import _memory_path_from_env
    from trex.tests.fixtures.campaign_interface import _campaign_file
    monkeypatch.setenv("TREX_CROSS_CAMPAIGN_MEMORY", str(tmp_path / "another_campaign_memory.json"))
    campaign = load_campaign(_campaign_file(tmp_path))
    assert campaign.config.memory.cross_campaign_path is None
    env = campaign.environment()
    assert env["TREX_CROSS_CAMPAIGN_MEMORY"] == ""  # memory.cross_campaign_path: null wins
    with applied_environment(env):
        assert _memory_path_from_env() is None


def test_installation_profile_cannot_set_campaign_memory():
    assert "TREX_CROSS_CAMPAIGN_MEMORY" in ce.PREPARED_ENV


# --------------------------------------------------------------------------- run and export locations

def test_prepare_has_no_built_in_run_location(tmp_path):
    from types import SimpleNamespace
    assert not hasattr(ce, "DEFAULT_RUNS_ROOT")
    with pytest.raises(ce.PrepareError, match="--runs-root or --run-root"):
        ce._run_directory("run-id", runs_root=None, run_root=None, dry_run=True)
    from trex.tests.fixtures.cd45_example import copy_example
    config = copy_example(tmp_path / "cd45")
    with pytest.raises(ce.PrepareError, match="--runs-root or --run-root"):
        ce.prepare(SimpleNamespace(config=config,
                                   run_root=None, runs_root=None, run_id="run-id", dry_run=True))
    from trex.cli import main
    with pytest.raises(SystemExit) as exit_info:  # argparse: one of the two is required
        main(["prepare", "--config", "c.yaml", "--receipts", "r.json",
              "--installation-profile", "i.env", "--run-id", "run-id"])
    assert exit_info.value.code == 2


# --------------------------------------------------------------------------- provider receipt client

def test_provider_receipt_client_sha256_must_be_this_sources_client(tmp_path, definition):
    from trex.af2_observation import file_sha256
    from trex.llm.profiles import get_profile
    from trex.tests.fixtures.campaign_entry_prepare_and_approve import _write, scoped_acceptance, scoped_config
    # The CD45 template is campaign-authored, so acceptance is checked against a resolved controller config.
    config = scoped_config()
    passed = scoped_acceptance(tmp_path, config)
    profile = get_profile("opus5_32k_medium")
    body = {"schema": ce.PROVIDER_RECEIPT_SCHEMA, "status": "complete", "requested_model": "claude-opus-5",
            "resolved_model": "claude-opus-5", "requested_effort": profile.effort, "llm_profile": profile.name,
            "llm_profile_sha256": profile.as_record()["profile_sha256"]}
    client = file_sha256(ce.REPO_ROOT / "trex/llm/claude_cli_client.py")
    # A receipt without the field (older receipts, hand-built fixtures) passes; a wrong client hash fails.
    for extra, ok in [({}, True), ({"client_sha256": client}, True), ({"client_sha256": "0" * 64}, False)]:
        provider = _write(tmp_path / "provider.json", {**body, **extra})
        _, blockers = ce.check_provider_and_acceptance(definition, {"acceptance": passed, "llm_provider": provider},
                                                       config=config)
        assert (blockers == []) is ok, blockers
        assert ok or any("client_sha256" in b for b in blockers)


# --------------------------------------------------------------------------- credential isolation

CREDENTIALS = {"CLAUDE_CODE_OAUTH_TOKEN": "oauth-secret", "CLAUDE_CONFIG_DIR": "/home/u/.claude",
               "ANTHROPIC_API_KEY": "sk-ant-secret", "ANTHROPIC_AUTH_TOKEN": "auth-secret",
               "HF_TOKEN": "hf-secret", "WANDB_API_KEY": "wandb-secret"}


@pytest.fixture
def credentials(monkeypatch):
    for name, value in CREDENTIALS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("TREX_CLAUDE_TOKEN_FILE", "/private/token-file")  # a path, not a credential


def _assert_credential_free(env):
    leaked = sorted(name for name, value in env.items()
                    if name in CREDENTIALS or value in CREDENTIALS.values())
    assert not leaked, leaked


def test_the_one_worker_environment_builder_drops_credentials(credentials, tmp_path):
    import os
    from trex.backends.process_management import isolated_subprocess_environment, worker_environment
    env = worker_environment({"ADAPTER_SETTING": "1", "PLUGIN_SECRET_KEY": "adapter-secret"})
    _assert_credential_free(env)
    assert "PLUGIN_SECRET_KEY" not in env and env["ADAPTER_SETTING"] == "1"
    assert env["PATH"] == os.environ["PATH"] and env["TREX_CLAUDE_TOKEN_FILE"] == "/private/token-file"
    _assert_credential_free(isolated_subprocess_environment(tmp_path))  # AF2, MPNN, Proton, ArcRefine


def test_complexa_and_extension_workers_never_see_credentials(credentials, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from trex.backend_extensions import BackendCommand
    from trex.campaign.runtime.paths import RuntimePaths
    from trex.native import launch
    from trex.tests.fixtures.evidence_methods import candidate
    seen = []

    def popen(argv, **kwargs):
        seen.append(kwargs["env"])
        return SimpleNamespace(pid=1)
    monkeypatch.setattr(launch.subprocess, "Popen", popen)
    paths = RuntimePaths(*(tmp_path / name for name in (
        "repo", "external", "complexa", "legacy", "complexa/bin/python", "bg", "bgbin", "bgcache")))
    paths.complexa_python.parent.mkdir(parents=True)
    paths.complexa_python.write_text("#!/bin/sh\n")
    launch._exec_complexa_async(candidate("complexa_beam", config_delta={}), tmp_path / "complexa_out", "T", "r",
                                "0", runtime_paths=paths, campaign_seed=0)
    adapter = SimpleNamespace(build_command=lambda context: BackendCommand(
        argv=("true",), output_dir=tmp_path / "ext" / "out", env={"ADAPTER_SETTING": "1", "LEAKY_TOKEN": "x"}))
    context = SimpleNamespace(candidate=candidate("pxdesign", config_delta={}))
    launch._exec_extension_async(adapter, context, tmp_path / "ext", gpu_id="0")
    assert len(seen) == 2
    for env in seen:
        _assert_credential_free(env)
    assert seen[1]["ADAPTER_SETTING"] == "1" and "LEAKY_TOKEN" not in seen[1]


@pytest.mark.parametrize("mtp", [None, False, True])
def test_owned_server_command_and_environment(credentials, tmp_path, monkeypatch, mtp):
    import socket
    from types import SimpleNamespace
    from trex.backends import process_management
    from trex.llm import local_server
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    (tmp_path / "python").touch()  # the serving Python and model path must exist
    (tmp_path / "model").mkdir()
    config = {"python": str(tmp_path / "python"), "model_path": str(tmp_path / "model"),
              "model_manifest": str(tmp_path / "manifest.json"), "gpu": "0", "startup_timeout_s": 60.,
              "max_model_len": 65536, "gpu_memory_utilization": .9}
    if mtp is not None:
        config["mtp"] = mtp
    config = local_server.validate_server_config(config, base_dir=tmp_path, worker_gpus=["1"])
    monkeypatch.setenv("TREX_LOCAL_SERVER_CONFIG", json.dumps(config))
    monkeypatch.setenv("TREX_VLLM_BASE_URL", f"http://127.0.0.1:{port}/v1")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    seen = []

    def popen(command, **kwargs):
        seen.append((command, kwargs["env"]))
        return SimpleNamespace(poll=lambda: None, pid=1)
    monkeypatch.setattr(local_server.subprocess, "Popen", popen)
    monkeypatch.setattr(local_server, "check_endpoint", lambda *a, **k: None)
    monkeypatch.setattr(process_management, "terminate_process_group", lambda proc: None)
    with local_server.managed_local_server(tmp_path / "archive"):
        pass
    ((command, env),) = seen
    if mtp:
        assert json.loads(command[command.index("--speculative-config") + 1]) == {
            "method": "mtp", "num_speculative_tokens": 3}
    else:
        assert "--speculative-config" not in command
    assert env["CUDA_VISIBLE_DEVICES"] == "0"
    _assert_credential_free(env)


def test_shell_loader_never_exports_the_token(tmp_path):
    import os
    import subprocess
    token_file = tmp_path / "token"
    token_file.write_text("oauth-secret\n")
    token_file.chmod(0o600)
    script = (f'source {ce.REPO_ROOT}/scripts/claude_token_file.sh; '
              f'unset CLAUDE_CODE_OAUTH_TOKEN TREX_CLAUDE_TOKEN_FILE; '
              f'trex_load_claude_token_file {token_file}; env -0')
    result = subprocess.run(["bash", "-c", script], capture_output=True, check=True,
                            env={k: v for k, v in os.environ.items() if k != "CLAUDE_CODE_OAUTH_TOKEN"})
    exported = dict(row.split(b"=", 1) for row in result.stdout.split(b"\0") if b"=" in row)
    assert b"CLAUDE_CODE_OAUTH_TOKEN" not in exported
    assert b"oauth-secret" not in result.stdout
    assert exported[b"TREX_CLAUDE_TOKEN_FILE"] == str(token_file).encode()  # Python re-reads it per call
    token_file.chmod(0o644)  # validation still fails closed
    bad = subprocess.run(["bash", "-c", f"source {ce.REPO_ROOT}/scripts/claude_token_file.sh; "
                          f"trex_load_claude_token_file {token_file}"], capture_output=True)
    assert bad.returncode != 0 and b"inaccessible to group/others" in bad.stderr


# --------------------------------------------------------------------------- Claude proxy module

def _run_prelude(tmp_path, *, claude_proxy, runtime_env):
    import os
    import subprocess
    run = tmp_path / "run"
    run.mkdir()
    (run / "runtime.env").write_text(runtime_env)
    lines = ce._run_environment_lines(run, "/bin/true", claude_proxy=claude_proxy)
    lines = lines[:next(i for i, line in enumerate(lines) if "TREX_CLAUDE_TOKEN_FILE:-" in line)]
    calls = tmp_path / "module_calls.log"
    script = ["set -euo pipefail", f'module() {{ echo "$*" >> {calls}; }}', *lines]
    env = {k: v for k, v in os.environ.items() if not k.startswith("TREX_")}
    done = subprocess.run(["bash", "-c", "\n".join(script)], env=env, capture_output=True, text=True)
    return done, calls.read_text().splitlines() if calls.exists() else [], lines


def test_claude_launch_loads_the_installation_profiles_proxy_module(tmp_path):
    done, calls, lines = _run_prelude(tmp_path, claude_proxy=True,
                                      runtime_env="TMPDIR=/tmp\nTREX_CLAUDE_PROXY_MODULE=site/proxy\n")
    assert done.returncode == 0, done.stderr
    assert calls == ["load site/proxy"]
    assert not any("proxy/default" in line or line == "source /etc/profile.d/modules.sh" for line in lines)


def test_no_proxy_module_unless_named_and_never_for_non_claude_launches(tmp_path):
    done, calls, _ = _run_prelude(tmp_path, claude_proxy=True, runtime_env="TMPDIR=/tmp\n")
    assert done.returncode == 0, done.stderr
    assert not calls  # portable: nothing to load, no module command required

    def proxy_lines(text):
        return [line for line in text.splitlines() if "module load" in line or "modules.sh" in line]
    assert not proxy_lines("\n".join(ce._run_environment_lines(tmp_path, "/bin/true")))
    from trex.tests.fixtures.campaign_entry_lifecycle import _launch
    run = tmp_path / "qwen_run"
    run.mkdir()
    ce.write_launch_scripts(run, _launch(), python="/opt/py", foldseek=None, dry_run=True)
    for name in ("launch", "post_drain"):
        assert not proxy_lines((run / ce.FILES[name]).read_text())
    run = tmp_path / "claude_run"
    run.mkdir()
    ce.write_launch_scripts(run, _launch(), python="/opt/py", foldseek=None, dry_run=True, claude_proxy=True)
    assert 'module load "$TREX_CLAUDE_PROXY_MODULE"' in (run / ce.FILES["launch"]).read_text()
    assert not proxy_lines((run / ce.FILES["post_drain"]).read_text())  # the POST drain makes no LLM call


def test_prepare_records_a_hint_when_a_claude_run_names_no_proxy_module(target_campaign, tmp_path,
                                                                             monkeypatch):
    code, run = _synthetic_prepare(target_campaign, tmp_path, monkeypatch)  # Claude CLI (opus5) campaign
    assert code == 3
    hints = json.loads((run / "run_manifest.json").read_text())["installation_hints"]
    assert any("TREX_CLAUDE_PROXY_MODULE" in hint for hint in hints)
    launch = (run / ce.FILES["launch"]).read_text()
    assert 'module load "$TREX_CLAUDE_PROXY_MODULE"' in launch and "proxy/default" not in launch


# --------------------------------------------------------------------------- launch verification

LOOP_PYTHON = r"""#!/bin/bash
echo "$*" >> "$FAKE_RUN/calls.log"
case "$*" in
  *"verify-run"*) touch "$FAKE_RUN/verifying"; sleep "${FAKE_VERIFY_SLEEP:-0}"; exit "${FAKE_VERIFY_RC:-0}";;
  *"trex.cli design"*) echo design-started >> "$FAKE_RUN/calls.log"; exit 0;;
esac
exit 0
"""


def _loop(tmp_path, *, verify_rc="0", verify_sleep="0", stop=False):
    import os
    import signal
    import subprocess
    import time
    run = tmp_path / "run"
    (run / "logs").mkdir(parents=True)
    (run / "archive").mkdir()
    fake = run / "fake_python"
    fake.write_text(LOOP_PYTHON)
    fake.chmod(0o755)
    (run / "loop.sh").write_text("\n".join(["#!/bin/bash", "set -euo pipefail", f"RUN={run}", f"PY={fake}",
                                            *ce.controller_restart_lines(48.)]) + "\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TREX_", "SLURM_", "CONTROLLER_"))}
    env.update(FAKE_RUN=str(run), CONTROLLER_RESTART_BACKOFF_S="0", FAKE_VERIFY_RC=verify_rc,
               FAKE_VERIFY_SLEEP=verify_sleep)
    proc = subprocess.Popen(["bash", str(run / "loop.sh")], env=env)
    if stop:
        deadline = time.monotonic() + 30
        while not (run / "verifying").exists() and time.monotonic() < deadline:
            time.sleep(.05)
        proc.send_signal(signal.SIGTERM)  # delivered while verify-run runs in the foreground
    code = proc.wait(timeout=60)
    log = run / "logs" / "controller_restarts.log"
    return code, (run / "calls.log").read_text(), log.read_text() if log.exists() else ""


def test_stop_during_launch_verification_starts_no_controller(tmp_path):
    code, calls, log = _loop(tmp_path, verify_sleep="2", stop=True)
    assert code == 0 and "design-started" not in calls and "trex.cli design" not in calls
    assert "SIGTERM during launch verification; controller not started" in log


def test_failed_launch_verification_is_logged_and_ends_with_exit_2(tmp_path):
    code, calls, log = _loop(tmp_path, verify_rc="2")
    assert code == 2 and "trex.cli design" not in calls
    assert "launch verification failed (exit 2); controller not started" in log


def test_post_drain_verifies_without_the_claude_binary(tmp_path, monkeypatch):
    from trex.tests.fixtures.campaign_entry_lifecycle import _launch
    run = tmp_path / "run"
    run.mkdir()
    ce.write_launch_scripts(run, _launch(), python="/opt/py", foldseek=None, dry_run=True, claude_proxy=True)
    assert "verify-run --run \"$RUN\" --stage drain" in (run / ce.FILES["post_drain"]).read_text()
    assert "--stage launch" in (run / ce.FILES["launch"]).read_text()
    (run / ce.FILES["executables"]).write_text(json.dumps({"executables": {
        name: {"status": "bound"} for name in ("foldseek_binary", "mmseqs_binary", "claude_binary")}}))
    checked = {}

    def check(run_, *, required, names=None):
        checked.update(required=required, names=names)
        raise RuntimeError("stop after the executable check")
    monkeypatch.setattr(ce, "check_runtime_executables", check)
    monkeypatch.setattr(ce, "_campaign_env", lambda run_: (None, {}))
    for stage, expected in (("drain", {"foldseek_binary", "mmseqs_binary"}), ("launch", None)):
        with pytest.raises(RuntimeError, match="stop after"):
            ce._verify_configuration(run, {"files": {"executables": {}}}, stage=stage)
        assert checked == {"required": True, "names": expected}


def test_launch_stage_verification_result_comes_from_its_exit_status(tmp_path):
    run = tmp_path / "run"
    (run / "source").mkdir(parents=True)
    (run / ce.FILES["runtime_profile"]).write_text("")
    for code, status in ((0, "passed"), (2, "failed")):
        python = tmp_path / f"python_{code}"
        python.write_text(f"#!/bin/bash\necho verify-run-output\nexit {code}\n")
        python.chmod(0o755)
        result = ce.run_verification(run, stage="launch", python=str(python))
        assert result["status"] == status and result["returncode"] == code


def _approvable_run(tmp_path):
    """A minimal prepared run directory: what `approve` reads, nothing native."""
    from trex.identity import atomic_json, digest
    run = tmp_path / "run"
    run.mkdir()
    body = {"schema": 'trex.tranche-controller', "mode": "campaign_production"}
    atomic_json(run / ce.FILES["activation_draft"], {"status": "draft", "config_sha256": digest(body)})
    atomic_json(run / ce.FILES["controller_config_draft"], {**body, "production_activation": {}})
    for key in ("campaign", "runtime_profile", "launch", "post_drain", "resolved_methods"):
        (run / ce.FILES[key]).write_text(f"{key} fixture\n")
    atomic_json(run / ce.FILES["manifest"], {"status": "prepared", "files": {}, "python": "/opt/py"})
    return run


@pytest.mark.parametrize("launch_status", ["passed", "failed"])
def test_approve_dry_runs_the_launch_check_and_withdraws_on_failure(tmp_path, monkeypatch, launch_status):
    from types import SimpleNamespace
    run, stages = _approvable_run(tmp_path), []

    def verification(run_, *, stage, python):
        stages.append(stage)
        return {"status": "passed" if stage == "approved" else launch_status, "errors": ["fixture"]}
    monkeypatch.setattr(ce, "run_verification", verification)
    args = SimpleNamespace(run=run, reviewer="fixture-reviewer", note=None)
    if launch_status == "passed":
        assert ce.approve(args) == 0 and (run / ce.FILES["approval"]).is_file()
    else:
        with pytest.raises(ce.PrepareError, match="launch verification dry-run failed"):
            ce.approve(args)
        for name in ("approval", "activation", "controller_config"):
            assert not (run / ce.FILES[name]).exists()  # nothing approved; kept under approval/rejected_*
        assert list((run / "approval").glob("rejected_*/verification_launch.json"))
    assert stages == ["approved", "launch"]  # the launch-stage check runs once on CPU before submission


# --------------------------------------------------------------------------- POST drain

from trex.tests.fixtures.release_lifecycle_config import _FakeAdapter, _drain_fixture, _receipt  # noqa: F401


def test_stop_signal_settles_running_work_and_finalizes_the_receipt(tmp_path, monkeypatch):
    import os
    import signal
    from types import SimpleNamespace
    from trex import controller

    def stop(n):
        if n == 2:  # an L attempt is running
            os.kill(os.getpid(), signal.SIGTERM)
    import time
    run, calls = _drain_fixture(tmp_path, monkeypatch, on_supervise=stop)
    monkeypatch.delenv("TREX_ALLOCATION_DEADLINE_EPOCH", raising=False)
    before = signal.getsignal(signal.SIGTERM)
    assert ce.drain(SimpleNamespace(run=run, worker_gpus="0", max_wall_h=1.)) == 3
    receipt = _receipt(run)
    assert receipt["status"] == "failed" and receipt["error"] == "interrupted: POST drain received signal 15"
    assert receipt["finished_at"] >= receipt["started_at"] and receipt["terminated_at_exit"] == ["0"]
    (drained,) = calls["drained"]
    assert drained["busy"] == ["0"] and drained["operator_shutdown_reason"] == "POST drain received signal 15"
    # Termination waits are bounded to ~30 s (inside the scheduler's kill wait), only for the cleanup.
    assert 0 < float(drained["allocation"]) - time.time() <= 30
    assert "TREX_ALLOCATION_DEADLINE_EPOCH" not in os.environ
    assert signal.getsignal(signal.SIGTERM) == before
    os.close(controller._acquire_controller_lock(run / "archive"))  # the drain released the archive lock


def test_deadline_is_the_allocation_end_and_running_work_is_settled(tmp_path, monkeypatch):
    import time
    from types import SimpleNamespace
    run, calls = _drain_fixture(tmp_path, monkeypatch)
    monkeypatch.setenv("SLURM_JOB_END_TIME", str(time.time() + 60))  # 1 h requested, 1 min allocated
    with pytest.raises(TimeoutError, match="allocation deadline"):
        ce.drain(SimpleNamespace(run=run, worker_gpus="0", max_wall_h=1.))
    receipt = _receipt(run)
    assert receipt["status"] == "failed" and receipt["deadline"] < time.time()
    (drained,) = calls["drained"]
    assert drained["busy"] == ["0"] and drained["operator_shutdown_reason"] == ""  # campaign_drain_deadline


def test_drain_refuses_an_archive_with_a_live_controller(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace
    from trex import controller
    run, _ = _drain_fixture(tmp_path, monkeypatch)
    fd = controller._acquire_controller_lock(run / "archive")
    try:
        with pytest.raises(SystemExit, match="active controller"):
            ce.drain(SimpleNamespace(run=run, worker_gpus="0", max_wall_h=1.))
    finally:
        os.close(fd)
    assert _receipt(run)["status"] == "failed"


@pytest.mark.parametrize("barrier, status", [({}, "drained"), ({"outstanding_L": 1}, "incomplete")])
def test_drain_writes_final_su_once_drained_with_the_pinned_foldseek(tmp_path, monkeypatch, barrier, status):
    from types import SimpleNamespace
    from trex import controller, final_su
    run, _ = _drain_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(_FakeAdapter, "barrier", lambda self: barrier)
    monkeypatch.setattr(controller, "supervise_worker_slots",
                        lambda pool, **kwargs: [slot.free() for slot in pool])  # the admitted L completes
    foldseek = tmp_path / "pinned" / "foldseek"
    foldseek.parent.mkdir()
    foldseek.write_text("#!/bin/sh\n")
    foldseek.chmod(0o755)
    (run / ce.FILES["executables"]).write_text(json.dumps({"schema": "trex.runtime-executables.v1", "executables": {
        "foldseek_binary": {**ce._ref(foldseek), "status": "bound", "declared": "foldseek"}}}))
    seen = []

    def compute(run_dir, *, foldseek_binary, **kwargs):  # the standalone command's function
        seen.append((foldseek_binary, ce.latest_drain_receipt(run_dir)[1]["status"]))
        return {"schema": final_su.SCHEMA, "status": "final", "su": 7}
    monkeypatch.setattr(final_su, "compute", compute)
    code = ce.drain(SimpleNamespace(run=run, worker_gpus="0", max_wall_h=1.))
    assert _receipt(run)["status"] == status and code == (0 if status == "drained" else 3)
    if status == "drained":
        assert seen == [(str(foldseek), "drained")]  # computed after the receipt was finalized
        assert json.loads((run / ce.FILES["final_su"]).read_text())["su"] == 7
    else:
        assert seen == [] and not (run / ce.FILES["final_su"]).exists()


def test_post_drain_allocates_only_worker_gpus(tmp_path):
    from trex.tests.fixtures.campaign_entry_prepare_and_approve import LAUNCH
    launch = ce.parse_launch(**{**LAUNCH, "worker_gpus": "1,2,3", "llm_gpu": "0", "worker_budget_gpu_h": 144.})
    run = tmp_path / "run"
    run.mkdir()
    ce.write_launch_scripts(run, launch, python="/opt/py", foldseek=None, dry_run=True)
    assert "#SBATCH --gres=gpu:h100:4" in (run / ce.FILES["launch"]).read_text()  # workers + serving GPU
    post = (run / ce.FILES["post_drain"]).read_text()
    assert "#SBATCH --gres=gpu:h100:3" in post and "--worker-gpus 0,1,2 " in post


# --------------------------------------------------------------------------- lease watcher stop reason

@pytest.mark.parametrize("existing, recorded", [
    ("controller received signal 15", "controller received signal 15"),    # scancel: operator reason kept
    ("campaign_drain_deadline", "campaign_drain_deadline"),                # natural end: drain reason kept
    ("", "allocation_deadline:resource_watch"),                            # only the watcher stopped it
])
def test_the_lease_watcher_never_overwrites_a_recorded_stop_reason(tmp_path, monkeypatch, existing, recorded):
    from types import SimpleNamespace
    from trex import controller
    from trex.archive import Archive
    from trex.execution import resource_watch
    archive = Archive(tmp_path / "archive")
    archive._sequence_tranche_controller = SimpleNamespace(adaptive=True, settle=lambda *a, **k: None)
    monkeypatch.setattr(resource_watch, "completed_observation", lambda tranches, slot: {
        "started_at": 0.0, "ended_at": 36.0, "termination_reason": "allocation_deadline"})
    seen = []
    monkeypatch.setattr(controller, "_parse_and_archive_worker_output_unchecked",
                        lambda slot, **kwargs: seen.append(slot.interruption_reason) or 0)
    slot = SimpleNamespace(proc=SimpleNamespace(poll=lambda: -15), cand=None, interruption_reason=existing,
                           archived_elapsed_gpu_h=0.0)
    controller._parse_and_archive_worker_output(slot, return_code=-15, archive=archive,
                                                target=SimpleNamespace(target_id="T"), auto_chain_sequence=[0])
    assert seen == [recorded]


# --------------------------------------------------------------------------- owned local server exit

def test_owned_local_server_exit_is_detected_while_the_server_is_owned(tmp_path, monkeypatch):
    import socket
    from types import SimpleNamespace
    from trex.backends import process_management
    from trex.llm import local_server
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    (tmp_path / "python").touch()  # the serving Python and model path must exist
    (tmp_path / "model").mkdir()
    config = {"python": str(tmp_path / "python"), "model_path": str(tmp_path / "model"),
              "model_manifest": str(tmp_path / "manifest.json"), "gpu": "0", "startup_timeout_s": 60.,
              "max_model_len": 65536, "gpu_memory_utilization": .9}
    monkeypatch.setenv("TREX_LOCAL_SERVER_CONFIG", json.dumps(config))
    monkeypatch.setenv("TREX_VLLM_BASE_URL", f"http://127.0.0.1:{port}/v1")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    server = SimpleNamespace(returncode=None, pid=1)
    server.poll = lambda: server.returncode
    monkeypatch.setattr(local_server.subprocess, "Popen", lambda command, **kwargs: server)
    monkeypatch.setattr(local_server, "check_endpoint", lambda *a, **k: None)
    monkeypatch.setattr(process_management, "terminate_process_group", lambda proc: None)
    assert local_server.owned_server_exit() is None  # no owned server (Claude CLI, external endpoint)
    with local_server.managed_local_server(tmp_path / "archive"):
        assert local_server.owned_server_exit() is None
        server.returncode = -9  # e.g. killed by the OOM killer mid-campaign
        assert "exited with code -9" in local_server.owned_server_exit()
    assert local_server.owned_server_exit() is None


def test_loop_raises_local_server_exit_past_the_iteration_guard(harness, monkeypatch):
    from trex.llm import local_server
    state = {"checks": 0}

    def exit_reason():
        state["checks"] += 1
        return None if state["checks"] < 2 else "local Qwen server exited with code -9 mid-campaign; see log"
    monkeypatch.setattr(local_server, "owned_server_exit", exit_reason)
    harness.release.set()  # the fixture's planning tick returns at once
    loop = harness.make(mode="sync", iterations=10)
    with pytest.raises(local_server.LocalServerExited, match="exited with code -9"):
        loop.run()
    assert loop.consecutive_errors == 0  # not swallowed and retried by the iteration guard
    errors = (harness.root / "controller_errors.jsonl").read_text()
    assert "local_server" in errors and "LocalServerExited" in errors


# --------------------------------------------------------------------------- signal during cleanup

def test_signal_during_cleanup_finishes_the_drain_and_releases_the_lease(tmp_path, monkeypatch):
    import os
    import signal
    from trex import controller
    events = []
    for name in ("TREX_OPERATOR_SHUTDOWN", "TREX_PLANNING_DEADLINE_EPOCH", "TREX_ALLOCATION_DEADLINE_EPOCH"):
        monkeypatch.delenv(name, raising=False)

    def fake_main(*args, cleanup_callbacks, **kwargs):
        fd = controller._acquire_controller_lock(tmp_path)
        cleanup_callbacks.append(lambda: (events.append("close"), os.close(fd)))

        def drain():  # the campaign ended normally; scancel arrives while workers drain
            os.kill(os.getpid(), signal.SIGTERM)
            events.append(("drain finished", os.environ.get("TREX_OPERATOR_SHUTDOWN")))
        cleanup_callbacks.append(drain)
    monkeypatch.setattr(controller, "_main", fake_main)
    before = signal.getsignal(signal.SIGTERM)
    controller.main([])
    assert events == [("drain finished", "controller received signal 15"), "close"]
    assert signal.getsignal(signal.SIGTERM) == before
    assert "TREX_OPERATOR_SHUTDOWN" not in os.environ  # the process environment is restored
    os.close(controller._acquire_controller_lock(tmp_path))  # the archive lease was released


# --------------------------------------------------------------------------- INIT

def _controller_inputs(tmp_path, bridge, monkeypatch, target_id=None):
    from copy import deepcopy
    from dataclasses import replace
    from trex.schemas import to_jsonable
    adapter = bridge[0]
    target = adapter.target if target_id is None else replace(adapter.target, target_id=target_id)
    config = deepcopy(adapter.config)
    config["require_qualification"] = False
    config["target_profile"]["target_id"] = target.target_id
    config_path = tmp_path / "entry_controller.json"
    config_path.write_text(json.dumps(config))
    monkeypatch.setenv("TREX_EVALUATION_POLICY", "sequence_evaluation_batches")
    monkeypatch.setenv("TREX_TRANCHE_CONFIG", str(config_path))
    monkeypatch.setenv("TREX_POLICY_MODE", "legacy_su")
    monkeypatch.setenv("TREX_WORKER_GPUS", "0,1,2,3")
    monkeypatch.setenv("TREX_LLM_GPU", "none")
    monkeypatch.setenv("TREX_LLM_PROFILE", "opus5_32k_medium")
    constraint = tmp_path / "entry_target.json"
    constraint.write_text(json.dumps(to_jsonable(target)))
    return ["--target-constraint", str(constraint), "--target-pdb", str(adapter.target_pdb)]


def test_init_deterministic_start_failures_are_controller_startup_errors(tmp_path, bridge, monkeypatch):
    import os
    from dataclasses import replace
    from trex import controller
    from trex.archive import Archive
    from trex.tests.fixtures.campaign_interface import _evidence_summary_for_status
    from trex.schemas import ResultRecord
    archive = Archive(tmp_path / "archive")
    argv = ["--archive-root", str(archive.root), *_controller_inputs(tmp_path, bridge, monkeypatch)]
    fd = controller._acquire_controller_lock(archive.root)
    try:
        with pytest.raises(controller.ControllerStartupError, match="active controller"):
            controller.main(argv)
    finally:
        os.close(fd)
    other = Archive(tmp_path / "other_target")
    other.append(replace(_evidence_summary_for_status(), target_id="ANOTHER"))
    with pytest.raises(controller.ControllerStartupError, match="foreign target_ids"):
        controller.main(["--archive-root", str(other.root), *_controller_inputs(tmp_path, bridge, monkeypatch)])
    protocol = Archive(tmp_path / "other_protocol")
    protocol.append(ResultRecord("r1", ["c1"], bridge[0].target.target_id, "complexa_beam",  {},   .01, "ok",
                                 bins={"campaign_scoring_protocol": "another_protocol"}))
    with pytest.raises(controller.ControllerStartupError, match="scoring protocol differs"):
        controller.main(["--archive-root", str(protocol.root), *_controller_inputs(tmp_path, bridge, monkeypatch)])
    with pytest.raises(controller.ControllerStartupError, match="unique GPU"):
        controller.main(argv + ["--worker-gpus", "0,0"])
    assert issubclass(controller.ControllerStartupError, SystemExit)  # python -m trex.controller: as before


def test_init_resume_configuration_changes_are_typed(tmp_path):
    from trex.execution.provider_budget import ProviderBudget
    from trex.identity import ResumeConfigurationChanged
    limits = {"max_attempts": 10, "max_output_tokens_per_call": 100, "max_prompt_bytes": 1000}
    ProviderBudget(tmp_path).initialize(limits)
    with pytest.raises(ResumeConfigurationChanged, match="Provider ceilings changed on resume"):
        ProviderBudget(tmp_path).initialize({**limits, "max_attempts": 11})
    assert issubclass(ResumeConfigurationChanged, ValueError)  # existing callers still see a ValueError


@pytest.mark.parametrize("raised, code", [
    ("startup", 4), ("resume", 4), ("os", 2),
])
def test_init_trex_design_maps_deterministic_start_failures_to_exit_4(tmp_path, raised, code, bridge):
    from unittest.mock import patch
    from trex import controller
    from trex.campaign.preflight import PreflightReport
    from trex.campaign.provenance import CampaignProvenanceArtifact
    from trex.cli import main
    from trex.identity import ResumeConfigurationChanged
    from trex.tests.fixtures.campaign_interface import _campaign_file
    source = _campaign_file(tmp_path, simple_controller=bridge)
    provenance = CampaignProvenanceArtifact(path=tmp_path / "run_provenance.json", source_tree_sha256="s",
                                            model_content_sha256=None)
    error = {"startup": controller.ControllerStartupError("archive already has an active controller: x"),
             "resume": ResumeConfigurationChanged("Tranche controller config changed on resume"),
             "os": OSError("Stale file handle")}[raised]
    with patch("trex.campaign.cli.preflight_campaign", return_value=PreflightReport(())),\
            patch("trex.campaign.cli.write_campaign_provenance", return_value=provenance),\
            patch("trex.controller.main", side_effect=error):
        assert main(["design", str(source)]) == code  # 1/2 restart (crash); 4 does not


# --------------------------------------------------------------------------- transient errors

def test_transient_errors_are_classified():
    import errno
    import subprocess
    from trex.validation import transient_failure
    assert transient_failure(OSError(errno.ESTALE, "Stale file handle"))
    assert transient_failure(OSError(errno.EIO, "I/O error"))
    assert transient_failure(subprocess.TimeoutExpired(["claude", "auth", "status"], 30))
    for permanent in (FileNotFoundError("x"), PermissionError("x"), NotADirectoryError("x"), ValueError("x")):
        assert not transient_failure(permanent)


def test_a_stale_file_handle_inside_a_check_is_a_transient_failure(tmp_path, monkeypatch):
    import errno
    from pathlib import Path
    from trex.campaign.preflight import _tranche_config_check
    config = tmp_path / "controller_config.json"
    config.write_text(json.dumps({"schema": 'trex.tranche-controller', "mode": "adaptive_qualification",
                                  "automatic_observation": None}))
    assert _tranche_config_check(str(config)).status == "ok"
    original = Path.read_text

    def stale(self, *args, **kwargs):
        if self == config:
            raise OSError(errno.ESTALE, "Stale file handle")
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", stale)
    check = _tranche_config_check(str(config))
    assert check.status == "fail" and check.required and check.transient
    missing = _tranche_config_check(str(tmp_path / "absent.json"))
    assert missing.status == "fail" and not missing.transient  # a missing input stays permanent


@pytest.mark.parametrize("transient_flags, code", [((True,), 1), ((True, True), 1), ((True, False), 4), ((False,), 4)])
def test_startup_with_only_transient_failures_exits_1_not_4(tmp_path, transient_flags, code, bridge):
    from unittest.mock import patch
    from trex.campaign.preflight import PreflightReport
    from trex.cli import main
    from trex.tests.fixtures.campaign_interface import _campaign_file
    from trex.validation import Check
    report = PreflightReport(tuple(Check(f"check {n}", "fail", "fixture", transient=flag)
                                   for n, flag in enumerate(transient_flags)))
    with patch("trex.campaign.cli.preflight_campaign", return_value=report),\
            patch("trex.controller.main", side_effect=AssertionError("must not start")):
        assert main(["design", str(_campaign_file(tmp_path, simple_controller=bridge))]) == code


# --------------------------------------------------------------------------- observation processes after restart

def _running_observation(bridge, process):
    from trex.observations import ledger as observation_ledger
    from trex.tests.fixtures.tranches_ledger_liveness import add_observation
    from trex.tests.fixtures.tranche_controller import add_final
    controller, candidate, _ = bridge
    add_final(bridge)
    controller.observe_generation(candidate, cumulative_gpu_h=.001, final=True)
    row_ = controller.ledger.read()["batches"]["g"]["final_rows"][0]
    add_observation(controller.ledger, "g", row_)
    oid = next(iter(observation_ledger.records(controller.ledger.read())))
    observation_ledger.claim(controller.ledger, oid, token="o1")
    if process is not None:
        observation_ledger.acknowledge(controller.ledger, oid, token="o1", process=process)
    return controller, oid


def test_restart_closes_an_observation_whose_process_is_proven_gone(bridge):
    from trex.execution.tranches import consumed_attempts
    from trex.observations import ledger as observation_ledger
    from trex.tests.fixtures.tranches_ledger_liveness import dead_process
    controller, oid = _running_observation(bridge, dead_process())
    before = observation_ledger.records(controller.ledger.read())[oid]
    spent = controller.ledger.read()["spent_gpu_h"]
    result = controller.recover_auxiliary_attempts()
    assert result["closed_observations"] == [oid] and result["held_observations"] == []
    after = observation_ledger.records(controller.ledger.read())[oid]
    attempt = after["attempts"][-1]
    # Lost through the controller's own restart, so administrative, not infrastructure.
    assert attempt["status"] == "failed" and attempt["failure_class"] == "administrative_interrupt"
    assert attempt["charged_gpu_h"] == pytest.approx(before["attempt_cap_gpu_h"])  # absence of measurement
    assert controller.ledger.read()["spent_gpu_h"] == pytest.approx(spent + before["attempt_cap_gpu_h"])
    # Queued again without consuming an attempt; the next attempt's reservation is restored, not held.
    assert after["status"] == "queued" and after["reserved_gpu_h"] == pytest.approx(before["reserved_gpu_h"])
    assert attempt["consumes_attempt"] is False and consumed_attempts(after) == 0
    assert "restart_unresolved_observation_charged_cap" in after["failure_reason"]


@pytest.mark.parametrize("identity", ["live", "remote"])
def test_an_alive_or_unprovable_observation_process_stays_held(bridge, identity):
    from trex.observations import ledger as observation_ledger
    from trex.tests.fixtures.tranches_ledger_liveness import dead_process, live_process
    process = live_process() if identity == "live" else {**dead_process(), "node": "another-node"}
    controller, oid = _running_observation(bridge, process)
    result = controller.recover_auxiliary_attempts()
    assert result["held_observations"] == [oid] and result["closed_observations"] == []
    assert observation_ledger.records(controller.ledger.read())[oid]["status"] == "held"


# --------------------------------------------------------------------------- resume state per target

def _evidence(target_id, *, tick_id="tick040", elapsed_wall_h=47.5):
    from dataclasses import replace
    from trex.tests.fixtures.campaign_interface import _evidence_summary_for_status
    return replace(_evidence_summary_for_status(), target_id=target_id, tick_id=tick_id,
                   elapsed_wall_h=elapsed_wall_h)


def test_resume_state_ignores_another_targets_elapsed_time(tmp_path):
    from trex.archive import Archive
    from trex.controller import _archive_resume_state
    archive = Archive(tmp_path / "shared")
    archive.append(_evidence("23_BetV1"))
    assert _archive_resume_state(archive, target_id="05_CD45")[1] == 0.0  # not 47.5 inherited
    archive.append(_evidence("05_CD45", tick_id="tick041", elapsed_wall_h=3.0))
    assert _archive_resume_state(archive, target_id="05_CD45")[1] == pytest.approx(3.0)


def test_controller_refuses_an_archive_with_another_targets_evidence(tmp_path, bridge, monkeypatch):
    from trex import controller
    from trex.archive import Archive
    archive = Archive(tmp_path / "shared")
    archive.append(_evidence("23_BetV1"))  # evidence only: no ResultRecord carries the target
    inputs = _controller_inputs(tmp_path, bridge, monkeypatch, target_id="05_CD45")
    with pytest.raises(SystemExit, match="foreign target_ids"):
        controller.main(["--archive-root", str(archive.root), *inputs])
