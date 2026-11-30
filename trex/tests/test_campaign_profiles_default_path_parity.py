"""Public-path parity and LLM profiles.

Without a campaign goal profile (the ``legacy`` fixture) T-REX keeps the original public
behavior; campaign profiles (the ``campaign_profile`` fixture) keep their own contracts. Explicit
LLM profiles and distinct call outcomes are pinned too. Each test pins a failure boundary on
both paths.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
from trex.tests.fixtures.campaign_profiles_default_path_parity import (  # noqa: F401
    CAMPAIGN_EXECUTION,
    legacy,
    _campaign,
)


@pytest.fixture
def campaign_profile(legacy, monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")


# ----------------------------------------------------------- campaign file

def test_campaign_must_declare_gpu_sets_and_model(tmp_path, legacy):
    from trex.campaign.config import ConfigError, parse_campaign
    with pytest.raises(ConfigError, match="declare run.worker_gpus"):
        parse_campaign(_campaign(tmp_path, execution=CAMPAIGN_EXECUTION, llm={"model": "claude-cli/claude-opus-5"}))
    with pytest.raises(ConfigError, match="run.llm_gpu"):
        parse_campaign(_campaign(tmp_path, run={"worker_gpus": [0, 1]}, execution=CAMPAIGN_EXECUTION,
                                 llm={"model": "claude-cli/claude-opus-5"}))
    with pytest.raises(ConfigError, match="explicit claude-cli"):
        parse_campaign(_campaign(tmp_path, run={"max_wall_hours": 2.5, "worker_gpus": [0, 1], "llm_gpu": None},
                                 execution=CAMPAIGN_EXECUTION))
    with pytest.raises(ConfigError, match="no local GPU"):
        parse_campaign(_campaign(tmp_path, run={"max_wall_hours": 2.5, "worker_gpus": [1, 2], "llm_gpu": 0},
                                 execution=CAMPAIGN_EXECUTION, llm={"model": "claude-cli/claude-opus-5"}))
    config = parse_campaign(_campaign(tmp_path, run={"max_wall_hours": 2.5, "worker_gpus": [0, 1], "llm_gpu": None},
                                      execution=CAMPAIGN_EXECUTION, llm={"profile": "opus5_v1"}))
    assert config.llm.model == "claude-cli/claude-opus-5" and config.llm.profile == "opus5_v1"
    assert config.policy.critic is False and config.run.reserved_llm_gpu() is None






# --------------------------------------------------------- controller args



def test_controller_args_campaign_is_explicit(campaign_profile):
    from trex.campaign.controller_args import parse_controller_args
    base = ["--archive-root", "a", "--target-constraint", "c", "--target-pdb", "p"]
    with pytest.raises(SystemExit, match="worker-gpus"):
        parse_controller_args(base + ["--llm-model", "claude-cli/claude-opus-5"])
    base += ["--worker-gpus", "0,1"]
    with pytest.raises(SystemExit, match="explicit claude-cli"):
        parse_controller_args(base)
    with pytest.raises(SystemExit, match="Critic is not supported"):
        parse_controller_args(base + ["--llm-model", "claude-cli/claude-opus-5", "--enable-critic", "1"])
    with pytest.raises(SystemExit, match="qwen_32k_nothink"):
        parse_controller_args(base + ["--llm-model", "vllm/Qwen/Qwen3.6-27B-FP8",
                                      "--vllm-base-url", "http://127.0.0.1:12999/v1"])
    with pytest.raises(SystemExit, match="unqualified|accept only"):
        parse_controller_args(base + ["--llm-profile", "anthropic_api"])
    args = parse_controller_args(base + ["--llm-profile", "qwen_v1",
                                         "--vllm-base-url", "http://127.0.0.1:12999/v1"])
    assert args.enable_critic == 0 and args.llm_thinking == 1 and args.llm_max_tokens == 16384
    assert args.llm_planner_temperature is None and args.llm_supervisor_temperature is None


# ---------------------------------------------------------------- timeouts

def test_complexa_hard_ceiling_is_original_unless_extension_opted_in(legacy):
    from trex.campaign.runtime.timeouts import HARD_CEILING_S, worker_timeout_reason
    ceiling = HARD_CEILING_S["complexa_beam"]
    kwargs = dict(elapsed_slot_s=ceiling * 1.5, ceiling_s=ceiling, now_t=10_000.0,
                  progress_count=5, prev_yield_n=4, last_yield_at=9_900.0)
    assert worker_timeout_reason("complexa_beam", **kwargs)[0] == "hard-ceiling"
    assert worker_timeout_reason("complexa_beam", complexa_refinement_extension=True, **kwargs)[0] is None


def test_supervision_stops_complexa_at_original_ceiling_without_adaptive_opt_in(tmp_path, legacy):
    from unittest.mock import MagicMock
    from trex.execution.adaptive_progress import AdaptiveTimeoutConfig
    from trex.execution.worker_supervision import supervise_worker_slots
    from trex.tests.fixtures.worker_supervision import FakeProcess, _dependencies, _worker_slot
    slot = _worker_slot("complexa_beam", FakeProcess(return_code=None), launched_at=0.0)
    slot.out_dir = tmp_path
    (tmp_path / "worker.log").write_text("INFO Refined sample 22/32 in 121.0s\n"
                                         "INFO Refined sample 23/32 in 120.5s\n")
    terminate = MagicMock()
    report = supervise_worker_slots(
        [slot], archive=object(), target=MagicMock(target_id="t"), auto_chain_sequence=[0],
        dependencies=_dependencies(hard_ceiling_seconds=5_400.0, terminate=terminate),
        clock=lambda: 5_401.0, adaptive_config=AdaptiveTimeoutConfig())
    assert report.timed_out_workers == 1
    terminate.assert_called_once()


# ------------------------------------------------------------- overlay

def _helper():
    source = ROOT / "trex/data/external/helpers/evaluation_events.py"
    spec = importlib.util.spec_from_file_location("wp_f_evaluation_events", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_overlay_strictness_is_campaign_only_and_ipae_bound_is_last_bin(monkeypatch):
    helper = _helper()
    monkeypatch.delenv("TREX_AF2_STRICT_VERIFICATION", raising=False)
    assert helper.strict_af2_verification() is False
    monkeypatch.setenv("TREX_AF2_STRICT_VERIFICATION", "1")
    assert helper.strict_af2_verification() is True
    ok = {"reward": {"plddt_log": 0.8, "i_pae": 31.75 / 31, "rmsd": 1.0}, "total_reward": 0.0}
    assert helper.canonical_af2_metrics(ok)["iPAE"] == pytest.approx(31.75 / 31)
    with pytest.raises(helper.AF2EvaluationError):
        helper.canonical_af2_metrics({"reward": {"plddt_log": 0.8, "i_pae": 1.03, "rmsd": 1.0},
                                      "total_reward": 0.0})
    patch = (ROOT / "external/patches/proteina_complexa-runtime-v1.patch").read_text()
    raise_hunk = patch[patch.index("emit_af2_event(pdb_path, error=e"):patch.index("Phase 2")]
    assert "if strict_af2_verification():" in raise_hunk and "raise AF2EvaluationError" in raise_hunk


def test_complexa_launch_exports_strict_verification_only_for_campaign(legacy, monkeypatch):
    # Strictness follows the af2_refold AF2 protocol or a campaign profile; the
    # public path (legacy_v1 without a campaign profile) keeps warn-and-continue.
    from trex.backends.complexa import build_complexa_shell_command
    command = lambda: build_complexa_shell_command(repo=Path("/r"), python=Path("/p"), overrides=[])
    monkeypatch.delenv("TREX_AF2_PROTOCOL", raising=False)
    monkeypatch.setenv("TREX_AF2_PROTOCOL", "af2_refold")
    assert "export TREX_AF2_STRICT_VERIFICATION=1 &&" in command()
    monkeypatch.delenv("TREX_AF2_PROTOCOL")
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    assert "export TREX_AF2_STRICT_VERIFICATION=1 &&" in command()


# --------------------------------------------------------- JSON extraction, server flags, prompts, provider routing



def test_json_extraction_is_profile_gated(legacy, monkeypatch):
    from trex.planner import _extract_json as planner_json
    from trex.supervisor import _extract_json as supervisor_json
    text = 'prose {"cards": [ broken {"abstain": true, "cards": []} trailing'
    # Removed nested-fragment salvage: a malformed outer wrapper is never promoted.
    assert planner_json(text) is None and supervisor_json(text) is None
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    assert planner_json(text) is None and supervisor_json(text) is None


def test_qwen_server_flags_follow_profile(legacy, monkeypatch):
    from trex.llm.local_server import serving_decoding_flags
    assert serving_decoding_flags() == ["--default-chat-template-kwargs", '{"enable_thinking": false}']
    monkeypatch.setenv("TREX_LLM_PROFILE", "qwen_v1")
    assert serving_decoding_flags() == ["--reasoning-parser", "qwen3"]


EXPECTED_LEGACY_PROMPT_SHA256 = {
    "_PLANNER_CORE_CONTRACT": "ac049f88ac9db0ae012f7876ca9686e96a14d009f92a2f7515aca415f6772e80",
    "_PLANNER_EVIDENCE_CONTRACT": "78b05a8378a41c65aeb1f8971031c63e9b63fdbdad9fa4eaadd588c4178c0334",
    "_PLANNER_ACTION_GUIDE": "7d10cd5d293e8664f4530a8e6e2c490af3dde0d5634e9764ea3d4b47fc622203",
    "_PLANNER_OUTPUT_CONSTRAINTS": "10eff915bc16ec13441c600fbd14f13ef4a87ace6b8c12f4d2d8a6d830656c22",
    "_ORIGINAL_PLANNER_USER_INSTRUCTIONS": "90da90530390e63462fa4d3d02bf7732dca48fe9cda24e28b720ec66a2703bb4",
}
# The public Supervisor text includes explicit record-owner labels.
# The Planner remediation-lever section stays pinned to its original public text.
EXPECTED_LEGACY_SUPERVISOR_SYSTEM_SHA256 = "a659305e31a0e05bfdf22c5731f165f7501b364a3563f102926d325c3b0fdd15"
ORIGINAL_LEVER_MAP_SHA256 = "6d4e7911ca82b59dc169dde7d9a3434f882b3d0da30da135493eab15ce193990"




def test_campaign_prompts_are_not_the_legacy_contract(campaign_profile):
    from trex import campaign_contract as comp, planner, supervisor
    from trex.prompt_resources import text
    for role, build in (("planner", planner.planner_system_prompt),
                        ("supervisor", supervisor.supervisor_system_prompt)):
        prompt = build()
        assert prompt.startswith(comp.system_prompt(role))
        assert prompt.count(text("state.assessment")) == 1


def test_provider_routing_is_original_on_legacy_and_strict_for_campaign(legacy):
    from trex.llm.registry import _sdk_kwargs, detect_provider
    assert [detect_provider(m) for m in ("claude-opus-5", "gpt-5.4-mini", "gemini-2.5-pro",
                                          "vllm/Qwen3.5-32B", "ollama/gemma3:27b",
                                          "claude-cli/claude-opus-5", "vllm/Qwen/Qwen3.6-27B-FP8")] == [
        "anthropic", "openai", "gemini", "openai_compat", "openai_compat", "claude_cli", "vllm"]
    for model in ("claude-opus-5", "gpt-5.4-mini", "gemini-2.5-pro", "ollama/gemma3:27b"):
        with pytest.raises(ValueError, match="campaigns accept no SDK"):
            detect_provider(model, campaign=True)
    assert detect_provider("claude-cli/claude-sonnet-5-5", campaign=True) == "claude_cli"
    assert _sdk_kwargs({"enable_thinking": True, "effort": "high", "base_url": "http://x/v1",
                        "timeout": 9, "max_retries": 1}, keep_base_url=False) == {"timeout": 9, "max_retries": 1}


# ------------------------------------------------------------------- Critic phase

def _proposal(monkeypatch, *, enabled, records):
    from trex.critic import CriticCallConfig
    from trex.planner import PlannerCallConfig
    from trex.schemas import PlannerOutput
    from trex.tick.proposal import ProposalPhaseDependencies, ProposalPhaseRequest, run_proposal_phase
    card = SimpleNamespace(hypothesis_id="h1")
    planner_output = PlannerOutput(valid=True, abstain=False,  fail_reason=None,
                                   cards=[card], rationale="", raw_text="{}", usage={})
    call_planner = MagicMock(return_value=planner_output)
    monkeypatch.setattr("trex.tick.proposal.default_registry",
                        lambda: SimpleNamespace(feasible_families=lambda: ["complexa_beam"]))
    monkeypatch.setattr("trex.tick.proposal.build_user_prompt", lambda *a, **k: "payload")
    monkeypatch.setattr("trex.tick.proposal.planner_system_prompt", lambda **_: "system")
    archive = SimpleNamespace(iter_records=lambda record_type: iter(records))
    result = run_proposal_phase(
        ProposalPhaseRequest(archive=archive, evidence=SimpleNamespace(state_label="productive", completed_children=1),
                             active_hypotheses=(), warmstart_missing_families=frozenset(),
                             warmstart_seen=True, unavailable_families=frozenset(),
                             planner_config=PlannerCallConfig(), tick_id="t2", tick_number=2,
                             reuse_prior_plan=False, bootstrap_seed_action_families=(),
                              critic_config=CriticCallConfig(enabled=enabled)),
        ProposalPhaseDependencies(call_planner=call_planner, build_llm_call_record=lambda *a, **k: "planner-record",
                                  build_prompt_audit_snapshot=lambda *a, **k: {}))
    return result, call_planner




def test_campaign_has_no_critic_phase_or_flag_reinjection(campaign_profile, monkeypatch):
    previous = SimpleNamespace(role="critic", critic_flags=["flag_old"])
    result, call_planner = _proposal(monkeypatch, enabled=True, records=[previous])
    assert "recent_critic_flags" not in call_planner.call_args.kwargs
    assert result.critic_flags == () and "critic-record" not in result.records_to_append








# ------------------------------------------------------------------- BindCraft2 JAX allocation

def _bindcraft2(tmp_path):
    """The XLA allocation the BindCraft2 plugin worker receives (trex.backends.worker_memory)."""
    from trex.backends.worker_memory import extension_memory_environment
    return SimpleNamespace(environment=extension_memory_environment("bindcraft2"))


def test_bindcraft2_jax_allocation_follows_the_campaign_fraction(tmp_path, legacy, monkeypatch):
    monkeypatch.setenv("TREX_BINDCRAFT_MEMORY_FRACTION", "0.5")
    assert _bindcraft2(tmp_path / "b").environment["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.5"
    monkeypatch.delenv("TREX_BINDCRAFT_MEMORY_FRACTION")
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    assert _bindcraft2(tmp_path / "c").environment["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.9"


# ------------------------------------------------------------------- route value bound

@pytest.mark.parametrize("ipae,valid", [(1.01, 1), (31.75 / 31, 1), (1.03, 0)])
def test_route_value_valid_count_uses_ssot_ipae_bound(ipae, valid):
    from trex.evidence_reducer import build_route_values
    from trex.schemas import ResultRecord
    from trex.tests.fixtures.adaptive_timeout_and_backfill import (
        _chain_for_parent, _diagnostic_result, _generator_candidate)
    gen = _generator_candidate("g", "boltzgen", {"budget": 4})
    parent = _diagnostic_result("p", "boltzgen", gen.candidate_id)
    child = _chain_for_parent("chain_c", parent.result_id)
    result = ResultRecord(
        result_id="scored", parent_ids=[child.candidate_id, parent.result_id], target_id="t",
        method_family="structure_refilter", 
        metrics={"pLDDT": 50.0, "iPAE": ipae, "binder_scRMSD": 9.0}, 
         gpu_h=0.1, exit_status="ok",
        bins={"refilter_role": "canonical_score_conversion", "refilter_source": parent.result_id})
    rows = build_route_values([parent, result], [parent, result], {parent.result_id: gen, result.result_id: child})
    assert all(r.canonical_score_conversion_valid_count == valid for r in rows if r.action_family == "boltzgen")


# --------------------------------------------------------------- LLM profiles and call outcomes

def test_named_profiles_are_frozen_and_complete(legacy):
    from trex.llm.profiles import PROFILES, resolve_llm
    for name in ("qwen_v1", "sonnet55_v1", "opus5_v1", "anthropic_api"):
        record = PROFILES[name].as_record()
        for key in ("requested_model", "provider", "auth_billing_profile", "effort", "timeout_s",
                    "max_tokens", "decoding", "profile_sha256"):
            assert key in record
    assert PROFILES["sonnet55_v1"].requested_model == "claude-cli/claude-sonnet-5-5"
    assert PROFILES["opus5_v1"].auth_billing_profile == "subscription_oauth"
    assert PROFILES["anthropic_api"].campaign_status == "declared_unqualified"
    with pytest.raises(ValueError, match="frozen"):
        resolve_llm(model=None, profile="opus5_v1", explicit={"max_tokens": 1024})
    with pytest.raises(ValueError, match="fixes model"):
        resolve_llm(model="claude-cli/claude-opus-5", profile="sonnet55_v1")
    with pytest.raises(ValueError):
        resolve_llm(model=None, profile="anthropic_api", campaign=True)
    assert resolve_llm(model=None, profile="anthropic_api", campaign=False).provider == "anthropic"


@pytest.mark.parametrize("kwargs,outcome", [
    (dict(valid=True, abstain=False, fail_reason=None, usage={}), "ok"),
    (dict(valid=True, abstain=True, fail_reason="abstain", usage={}), "abstain"),
    (dict(valid=False, abstain=False, fail_reason="call_error:ClaudeCLIError:x",
          usage={"failure_kind": "refusal"}), "refusal"),
    (dict(valid=False, abstain=False, fail_reason="parse_fail", usage={"stop_reason": "refusal"}), "refusal"),
    (dict(valid=False, abstain=False, fail_reason="call_error:ClaudeCLIError:Claude timed out after 1s",
          usage={}), "timeout"),
    (dict(valid=False, abstain=False, fail_reason="call_error:APITimeoutError:Request timed out.",
          usage={}), "timeout"),
    (dict(valid=False, abstain=False, fail_reason="parse_fail", usage={"stop_reason": "length"},
          raw_text='{"cards": ['), "truncation"),
    (dict(valid=False, abstain=False, fail_reason="parse_fail", usage={}, raw_text="not json"), "invalid_json"),
    (dict(valid=False, abstain=False, fail_reason="schema_fail:missing_top:cards", usage={},
          raw_text="{}"), "schema_invalid"),
])
def test_call_outcomes_are_distinct(kwargs, outcome):
    from trex.llm.call_outcome import classify_call
    assert classify_call(**kwargs) == outcome


def test_call_record_keeps_missing_token_counts_unknown(legacy):
    from trex.live_tick import _llm_call_record
    record = _llm_call_record("planner", tick_id="t", cfg_model="vllm/Qwen/Qwen3.6-27B-FP8",
                              prompt_text="p", raw_text="", valid=False, fail_reason="call_error:TimeoutError:x",
                               abstain=False, fallback=True, latency_s=1.0, usage={})
    assert record.tokens_in is None and record.tokens_out is None
    assert record.provider_usage["call_outcome"] == "timeout"
    zero = _llm_call_record("planner", tick_id="t", cfg_model="m", prompt_text="p", raw_text="{}",
                            valid=True, fail_reason=None,  abstain=False, fallback=False,
                            latency_s=1.0, usage={"input_tokens": 0, "output_tokens": 7})
    assert (zero.tokens_in, zero.tokens_out) == (0, 7)


def test_claude_cli_missing_usage_is_null_not_zero(monkeypatch):
    from trex.llm import claude_cli_client as cli
    monkeypatch.setattr(cli, "cli_metadata", lambda *a: {"provider": "claude_cli"})
    client = cli.ClaudeCLIClient(binary="/usr/bin/true", max_retries=0)
    parsed = client._parse({"result": "{}", "modelUsage": {"claude-opus-5": {}}, "stop_reason": "end_turn"})
    assert parsed.usage["input_tokens"] is None and parsed.usage["output_tokens"] is None
    assert parsed.usage["stop_reason"] == "end_turn"
