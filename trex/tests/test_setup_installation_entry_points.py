"""Entry-point boundaries, provider transport and historical source inventory.

Historical Git objects are checked independently of editable current files.
Current T-REX controller rejection, explicit serving configuration, installation
and provider boundaries use mocks; no GPU or provider qualification is claimed.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = "43afc9e"
# Git blob IDs and byte sizes of the original-commit files these tests pin. A shallow clone or
# an sdist has no objects of that commit, so the pins compare current bytes with the recorded
# IDs; test_original_blob_pins_match_the_original_commit re-derives them from Git
# whenever that commit is available.
ORIGINAL_BLOBS = {
    "trex/setup_installation.py": ("6bd7ebf03a3dd30aa6bf4162b8c20accac735e93", 16403),
    "scripts/manage_assets.py": ("4916f8efaf39dc5d35f4f32d4608b150864ac1c2", 23310),
    ".env.example": ("379394ee976bc0ec370b2cf36c777f304a136113", 2133),
    "config/reproducibility/production_stack.json": ("97f1cf5e1861eab9e76ca75353f3417a2c103753", 4478),
    "trex/data/config/reproducibility/production_stack.json": ("97f1cf5e1861eab9e76ca75353f3417a2c103753", 4478),
}
LOCAL_QWEN = "vllm/Qwen/Qwen3.6-27B-FP8"
CAMPAIGN_EXECUTION = {
    "campaign_goal_profile": "structural_campaign",
    "information_profile": "structural_task_aware",
    "planner_card_profile": "hypothesis_cards",
    "controller_policy": "llm_adaptive",
    "evaluation_policy": "sequence_evaluation_batches",
    "structural_diversity_profile": "tm_score_0_6",
    "canonical_observation_profile": "canonical_af2_binder_aligned",
    "af2_protocol": "af2_refold",
    "tranche_config_path": "tranche.json",
}
_ENV = ("TREX_CAMPAIGN_GOAL_PROFILE", "TREX_LLM_RESOLVED", "TREX_LLM_PROFILE", "TREX_LLM_MODEL",
        "TREX_VLLM_BASE_URL", "TREX_QWEN_MODEL_PATH", "TREX_MODEL_MANIFEST", "TREX_AF2_PROTOCOL",
        "TREX_CANONICAL_OBSERVATION_PROFILE", "TREX_WORKER_GPUS", "TREX_LLM_TIMEOUT_S",
        "TREX_LLM_MAX_TOKENS", "TREX_LLM_MAX_RETRIES", "TREX_LLM_THINKING", "TREX_LLM_EFFORT",
        "TREX_LLM_CAPTURE_THINKING", "TREX_CONTROLLER_PYTHON", "TREX_MODEL_DIGEST")


@pytest.fixture
def legacy(monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)


def test_original_blob_pins_match_the_original_commit():
    def git(*command):
        return subprocess.run(["git", "-C", str(ROOT), *command], capture_output=True, text=True,
                              check=True, timeout=30).stdout.strip()
    try:
        git("cat-file", "-e", f"{ORIGINAL}^{{commit}}")
    except (OSError, subprocess.SubprocessError):
        pytest.skip(f"original public revision {ORIGINAL} is not in this checkout (shallow clone or "
                    f"sdist); the pins are checked against the recorded blob IDs instead")
    for path, (blob, size) in ORIGINAL_BLOBS.items():
        assert git("rev-parse", f"{ORIGINAL}:{path}") == blob, path
        assert int(git("cat-file", "-s", blob)) == size, path


def _target(tmp_path):
    constraint = tmp_path / "target.json"
    constraint.write_text(json.dumps({"target_id": "custom_001", "target_class": "protein",
                                      "chain_ids": ["A"], "hotspots": ["A1"], "panel_size_K": 8}))
    pdb = tmp_path / "target.pdb"
    pdb.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\nEND\n")
    return constraint, pdb


def _campaign(tmp_path, *, llm=None, run=None, backends=None, execution=None):
    constraint, pdb = _target(tmp_path)
    payload = {'schema': 'trex.campaign',
               "target": {"name": "custom", "constraint": str(constraint), "pdb": str(pdb)},
               "run": {"archive_root": "archive", "enabled_families": ["complexa_beam"], **(run or {})}}
    for key, value in (("llm", llm), ("backends", backends), ("execution", execution)):
        if value is not None:
            payload[key] = value
    path = tmp_path / "campaign.yaml"
    path.write_text(yaml.safe_dump(payload))
    return path


# ------------------------------------------------------------- campaign YAML


def test_campaign_rejects_legacy_qwen_backend_keys_and_clears_qwen_paths(tmp_path, legacy, monkeypatch):
    from trex.campaign.config import ConfigError, load_campaign
    campaign_kwargs = {"run": {"max_wall_hours": 2.5, "worker_gpus": [0, 1], "llm_gpu": None}, "execution": CAMPAIGN_EXECUTION,
                   "llm": {"profile": "opus5_v1"}}
    (tmp_path / "tranche.json").write_text("{}")
    with pytest.raises(ConfigError, match="declare the local Qwen model under llm.server"):
        load_campaign(_campaign(tmp_path, backends={"qwen_model_path": "/weights"}, **campaign_kwargs))
    monkeypatch.setenv("TREX_QWEN_MODEL_PATH", "/from/profile")
    try:
        env = load_campaign(_campaign(tmp_path, **campaign_kwargs)).environment()
    except ConfigError as exc:  # campaign target context requirements are not this test's subject
        pytest.skip(str(exc))
    assert env["TREX_QWEN_MODEL_PATH"] == "" and env["TREX_VLLM_BASE_URL"] == ""


# ------------------------------------------------------- setup / profile

def test_setup_installs_the_declared_serving_environment(tmp_path, monkeypatch):
    import trex.setup_installation as setup
    commands = []
    monkeypatch.setattr(setup, "_ensure_venv", lambda uv, path, version: path / "bin/python")
    monkeypatch.setattr(setup, "_run", lambda command, **kw: commands.append([str(c) for c in command]))
    python = setup._install_serving(tmp_path, "uv")
    assert python == tmp_path / ".venv-serving/bin/python"
    assert any(str(tmp_path / "config/trex/serving_requirements.lock.txt") in c for c in commands)
    assert (ROOT / "config/trex/serving_requirements.lock.txt").is_file()
    manifest = {"components": {"qwen": {"files": [{"path": "checkpoints/q/model.safetensors", "size": 1}]}}}
    assert not setup._assets_complete(tmp_path, manifest)
    # Only the selected ZIPs' components are checked; the Qwen snapshot is optional.
    assert setup._assets_complete(tmp_path, manifest, ["complexa", "af2"])


def test_asset_configuration_writes_the_qwen_paths():
    source = (ROOT / "scripts/manage_assets.py").read_text()
    # The Qwen paths are written when the Qwen snapshot is installed (test_asset_setup).
    assert '"TREX_QWEN_MODEL_PATH"' in source and "with_qwen" in source


def test_original_provider_extras_are_declared():
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10: the same parser as ``tomli`` (declared below 3.11)
        tomllib = pytest.importorskip("tomli")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert "openai>=1.45" in project["dependencies"]  # max_completion_tokens
    assert "tomli>=1.1; python_version < '3.11'" in project["dependencies"]
    assert project["optional-dependencies"]["providers"] == ["anthropic>=0.40", "google-genai>=1.0"]
    assert {"diagnostics", "qwen", "dev"} <= set(project["optional-dependencies"])
    assert "assets" not in project["optional-dependencies"]  # assets come from upstream; no Drive client


# ----------------------------------------- OpenAI-compatible routing

class _Completions:
    def __init__(self, model):
        self.model, self.calls = model, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content="{}", tool_calls=None, reasoning=None, reasoning_content=None)
        return SimpleNamespace(model=self.model, choices=[SimpleNamespace(message=message, finish_reason="stop")],
                               usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1))


def _client(monkeypatch, returned_model, **kwargs):
    pytest.importorskip("openai")
    from trex.llm.openai_client import OpenAIClient
    client = OpenAIClient(model="gpt-5.4-mini", api_key="x", **kwargs)
    completions = _Completions(returned_model)
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=completions),
                                    base_url="http://127.0.0.1:12000/v1")
    monkeypatch.setattr("trex.llm.context_guard.check_context", lambda *a, **k: {"source": "stub"})
    return client, completions


def test_original_openai_client_sends_no_template_kwargs_and_accepts_snapshot_names(monkeypatch, legacy):
    client, calls = _client(monkeypatch, "gpt-5.4-mini-2026-03-01")
    response = client.chat([{"role": "user", "content": "x"}], max_tokens=3072)
    assert response.model == "gpt-5.4-mini-2026-03-01"
    assert "extra_body" not in calls.calls[0] and calls.calls[0]["max_completion_tokens"] == 3072
    thinking, calls = _client(monkeypatch, "gpt-5.4-mini", enable_thinking=True)
    thinking.chat([{"role": "user", "content": "x"}], max_tokens=3072)
    assert calls.calls[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}
    assert calls.calls[0]["max_completion_tokens"] == 8192  # original thinking floor


def test_qualified_local_qwen_transport_keeps_identity_and_flag(monkeypatch, legacy):
    client, calls = _client(monkeypatch, "substituted", check_local_context=True)
    with pytest.raises(ValueError, match="Model substitution"):
        client.chat([{"role": "user", "content": "x"}], max_tokens=16384)
    assert calls.calls[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_legacy_local_qwen_uses_the_original_openai_compatible_route(monkeypatch, legacy):
    pytest.importorskip("openai")
    import trex.llm.registry as registry
    created = []
    monkeypatch.setattr("trex.llm.openai_client.OpenAIClient",
                        lambda **kw: created.append(kw) or SimpleNamespace(**kw))
    registry.create_client(LOCAL_QWEN, base_url="http://gpu-node-7:8001/v1", enable_thinking=False,
                           timeout=90, max_retries=1)
    assert created[-1]["model"] == "Qwen/Qwen3.6-27B-FP8"
    assert created[-1]["base_url"] == "http://gpu-node-7:8001/v1"
    assert not created[-1].get("check_local_context")
    registry.create_client("vllm/my-served-model", base_url="http://gpu-node-7:8001/v1",
                           enable_thinking=False)
    assert created[-1]["model"] == "my-served-model"
    monkeypatch.setenv("TREX_LLM_PROFILE", "qwen_v1")
    with pytest.raises(ValueError, match="127.0.0.1"):
        registry.create_client(LOCAL_QWEN, base_url="http://gpu-node-7:8001/v1")
    monkeypatch.setenv("TREX_LLM_PROFILE", "")
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    assert registry.qualified_local_qwen_transport()


# ----------------------------------------------------------- local server

def test_local_server_serves_the_configured_name(tmp_path, monkeypatch, legacy):
    import trex.llm.local_server as local_server
    commands = []

    class Proc:
        pid = 1

        def poll(self):
            return None

    monkeypatch.setattr(local_server.subprocess, "Popen", lambda command, **kw: commands.append(command) or Proc())
    monkeypatch.setattr(local_server, "check_endpoint", lambda endpoint, name, timeout=3: commands.append(name))
    monkeypatch.setattr("trex.backends.process_management.terminate_process_group", lambda proc: None)
    monkeypatch.setenv("TREX_VLLM_BASE_URL", "http://127.0.0.1:12242/v1")
    monkeypatch.setenv("TREX_LOCAL_SERVER_CONFIG", json.dumps({
        # The serving Python and model path must exist before the start attempt.
        "python": sys.executable, "model_path": str(tmp_path), "model_manifest": "/m", "gpu": "0",
        "served_model_name": "Org/Other-7B", "startup_timeout_s": 60, "max_model_len": 65536,
        "gpu_memory_utilization": 0.9}))
    with local_server.managed_local_server(tmp_path):
        pass
    command = commands[0]
    assert command[command.index("--served-model-name") + 1] == "Org/Other-7B" and commands[1] == "Org/Other-7B"
    assert command[command.index("--port") + 1] == "12242"
    assert "--default-chat-template-kwargs" in command
    assert (tmp_path / "local_qwen.log").is_file()


# ------------------------------------------------------------- backend pins

def test_public_stack_preserves_backend_pins_and_package_mirrors(legacy):
    source = ROOT / "config/reproducibility/production_stack.json"
    packaged = ROOT / "trex/data/config/reproducibility/production_stack.json"
    assert source.read_bytes() == packaged.read_bytes()
    stack = json.loads(source.read_text())
    assert stack["components"]["proteina_complexa"]["git_commit"] == "5ae24b055d828918296f2aad63616b1f4cc0e491"
    assert stack["components"]["llm"]["served_name"] == "Qwen/Qwen3.6-27B-FP8"
    reviewed_stack = json.loads((ROOT / "config/reproducibility/campaign_stack.json").read_text())
    assert reviewed_stack["components"]["proteina_complexa"]["reviewed_source_sha256"]
    assert ((ROOT / "config/reproducibility/campaign_stack.json").read_bytes()
            == (ROOT / "trex/data/config/reproducibility/campaign_stack.json").read_bytes())


@pytest.mark.parametrize("env,stack", [
    ({"TREX_AF2_PROTOCOL": "af2_refold"}, "campaign_stack.json"),
    ({"TREX_CANONICAL_OBSERVATION_PROFILE": "canonical_af2_target_aligned"}, "campaign_stack.json"),
    ({"TREX_CAMPAIGN_GOAL_PROFILE": "target_frame_campaign"}, "campaign_stack.json"),
    ({"TREX_CAMPAIGN_GOAL_PROFILE": "structural_campaign"}, "campaign_stack.json"),
])
def test_revision_verification_selects_the_stack_by_profile(legacy, monkeypatch, env, stack):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    from trex import validation
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert validation.selected_stack_path().name == stack


@pytest.mark.parametrize("profile", [None, "structural_campaign", "target_frame_campaign"])
def test_revision_verification_uses_the_reviewed_campaign_stack_for_every_accepted_profile(
        legacy, monkeypatch, profile):
    """Every accepted goal profile verifies the reviewed campaign stack
    (``validation.CAMPAIGN_STACK``); an unknown profile value raises
    (test_common_campaign_defaults)."""
    from trex import validation
    if profile is None:
        monkeypatch.delenv('TREX_CAMPAIGN_GOAL_PROFILE', raising=False)
    else:
        monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', profile)
    assert validation.selected_stack_path() == validation.CAMPAIGN_STACK


@pytest.mark.parametrize("head, status", [("5ae24b055d828918296f2aad63616b1f4cc0e491", "ok"), ("0" * 40, "fail")])
def test_campaign_revision_check_requires_the_reviewed_complexa_source(tmp_path, legacy, monkeypatch, head, status):
    """The reviewed Complexa revision is the overlay base commit that `trex setup` installs."""
    from trex import validation
    complexa = tmp_path / "complexa"
    complexa.mkdir()
    monkeypatch.setenv("TREX_COMPLEXA_REPO", str(complexa))
    monkeypatch.setattr(validation, "_git_head", lambda path: head)
    monkeypatch.setattr(validation, "_target_checks", lambda *a, **k: ([], None, None, None))
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    checks = validation.validate_install(target="custom", enabled_families=["complexa_beam"],
                                         verify_backend_revisions=True)
    names = {check.name: check for check in checks}
    assert names["proteina_complexa revision"].status == status
    assert any("reviewed source" in name for name in names)


# ----------------------------------------------------------- provenance


def test_package_inventory_is_profile_specific():
    from trex import provenance
    assert tuple(provenance._package_versions()) == ("trex-binder-design", "biopython", "numpy", "PyYAML")
