"""The Claude CLI connectivity smoke builds current role requests (mocked provider, no network)."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from trex import planner, supervisor
from trex.llm.base import LLMResponse

ROOT = Path(__file__).resolve().parents[2]
#: Set by the smoke's synthetic campaign; pinned here so the test restores them afterwards.
SMOKE_ENV = ("TREX_CAMPAIGN_GOAL_PROFILE", "TREX_CANONICAL_OBSERVATION_PROFILE", "TREX_TARGET_CONTEXT",
             "TREX_TARGET_CONTEXT_SHA256", "TREX_TARGET_CONTEXT_TARGET_ID")


def _script(name):
    spec = importlib.util.spec_from_file_location(f"trex_script_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_smoke_sends_both_roles_a_current_campaign_snapshot_and_passes(tmp_path, monkeypatch):
    for name in SMOKE_ENV:
        monkeypatch.setenv(name, "")
    smoke = _script("smoke_claude_cli")
    monkeypatch.setattr(smoke, "cli_metadata",
                        lambda *a: {"provider": "claude_cli", "cli_version": "2.1.284", "auth_method": "claude.ai"})
    built = {}
    project = smoke.synthetic_campaign

    def synthetic_campaign(root):
        built["evidence"], _, built["candidates"] = project(root)
        return built["evidence"], _, built["candidates"]
    monkeypatch.setattr(smoke, "synthetic_campaign", synthetic_campaign)

    def answer(role):
        evidence = built["evidence"]
        if role == "planner":
            return {"abstain": False, "confidence": 0.7, "rationale": "fixture",
                    "cards": [smoke.redesign_card(evidence)]}
        return {"abstain": False, "confidence": 0.7, "rationale": "fixture",
                "mode_mixture": {"exploit": 0.0, "rescue": 0.0, "explore": 1.0},
                "candidate_decisions": [{"candidate_id": built["candidates"][0].candidate_id, "mode": "explore",
                                         "global_rank": 1, "evidence_refs": ["EvidenceSummary.elapsed_wall_h"],
                                         "reasoning_trace": "The parent pose is measured; the redesign "
                                                            "tests whether it is retained."}],
                "actions": []}

    requests = {}

    def client_for(role):
        class Client:
            def chat(self, messages, *args, **kwargs):
                requests.setdefault(role, []).append(json.dumps(messages, default=str))
                return LLMResponse(text=json.dumps(answer(role)), usage={"input_tokens": 11, "output_tokens": 7})
        return lambda *a, **k: Client()
    monkeypatch.setattr(planner, "create_client", client_for("planner"))
    monkeypatch.setattr(supervisor, "create_client", client_for("supervisor"))

    out = tmp_path / "smoke"
    assert smoke.main(["--out", str(out), "--model", "claude-opus-5"]) == 0
    report = json.loads((out / "smoke_report.json").read_text())
    assert report["passed"] and report["model"] == "claude-cli/claude-opus-5"
    assert all(role["usable"] and role["valid"] for role in report["roles"].values()), report["roles"]
    # One provider request per role, each carrying the campaign's current task/capability snapshot.
    assert sorted(requests) == ["planner", "supervisor"] and all(len(v) == 1 for v in requests.values())
    from trex.campaign_contract import prompt_context
    assert prompt_context(built["evidence"])["methods"]["proteinmpnn_redesign"]["executable"]
    for [sent] in requests.values():
        assert "task_context" in sent and "proteinmpnn_redesign" in sent
    rows = [json.loads(line) for line in (out / "llm_call_records.jsonl").read_text().splitlines()]
    assert [row["role"] for row in rows] == ["planner", "supervisor"]
    # The Slurm smoke's own health gate accepts these records.
    health = subprocess.run([sys.executable, str(ROOT / "scripts" / "llm_health.py"), str(out),
                             "--min-ok", "1"], capture_output=True, text=True)
    assert health.returncode == 0, health.stdout + health.stderr


def test_smoke_slurm_initialises_environment_modules_like_launch_sbatch():
    from trex.campaign_entry import _claude_proxy_lines
    lines = [line.strip() for line in (ROOT / "slurm" / "claude_cli_smoke.slurm").read_text().splitlines()]
    load = lines.index('module load "${TREX_CLAUDE_PROXY_MODULE}"')
    # Source /etc/profile.d/modules.sh when `module` is missing, then fail clearly if it still is.
    assert lines[load - 2:load] == [line.strip() for line in _claude_proxy_lines()[1:3]]
