"""Common omitted-profile defaults keep explicit current campaign contracts.

No provider or native execution. A frozen T-REX controller configuration is
still required; a missing goal list means SU-only, not a missing campaign goal.
"""
from pathlib import Path

import pytest

from trex import campaign_objective, campaign_profiles, planner, prompt_catalog, supervisor
from trex.af2_protocol import selected_observation_profile, selected_protocol
from trex.campaign.execution_policy import ExecutionConfig
from trex.diversity_profile import active_profile
from trex.success_criteria import STRICT_SUCCESS
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa:F401

ROOT = Path(__file__).parents[2]
PROFILE_ENV = (
    "TREX_CAMPAIGN_GOAL_PROFILE", "TREX_CANONICAL_OBSERVATION_PROFILE",
    "TREX_AF2_PROTOCOL", "TREX_STRUCTURAL_DIVERSITY_PROFILE",
)
STRUCTURAL = "structural_campaign"
CANONICAL = "canonical_af2_binder_aligned"


@pytest.fixture
def no_profiles(monkeypatch):
    for key in PROFILE_ENV:
        monkeypatch.delenv(key, raising=False)
    for key in ("TREX_TARGET_CONTEXT", "TREX_TARGET_CONTEXT_SHA256",
                "TREX_TARGET_CONTEXT_TARGET_ID", "TREX_CROSS_CAMPAIGN_MEMORY"):
        monkeypatch.delenv(key, raising=False)


def test_missing_profile_environment_selects_coherent_common_defaults(no_profiles):
    assert campaign_profiles.goal_profile() == STRUCTURAL
    assert selected_observation_profile() == "canonical_af2_structural_target_aligned"
    assert selected_protocol() == "af2_refold"
    assert active_profile() == "tm_score_0_6"


def test_omitted_execution_profiles_keep_frozen_config_and_original_numeric_defaults(no_profiles):
    path = str(ROOT / "config/campaigns/structural.template.json")
    actual = ExecutionConfig.parse({"tranche_config_path": path})
    assert actual.tranche_config_path == path
    assert (actual.campaign_goal_profile, actual.information_profile,
            actual.planner_card_profile, actual.controller_policy) == (
                STRUCTURAL, "structural_task_aware", "hypothesis_cards", "llm_adaptive")
    assert actual.evaluation_policy == "sequence_evaluation_batches"
    assert actual.af2_protocol == "af2_refold"
    assert actual.canonical_observation_profile == "canonical_af2_structural_target_aligned"
    assert actual.structural_diversity_profile == "tm_score_0_6"
    assert actual.evaluation_tranche_size == 16
    assert actual.strict_thresholds is None
    assert STRICT_SUCCESS["pLDDT"][0] == 90
    assert STRICT_SUCCESS["iPAE"][0] == 7 / 31
    assert STRICT_SUCCESS["binder_scRMSD"][0] == 1.5
    assert actual.worker_timeout_s == {} and actual.binder_length_limits is None
    assert actual.cleanup_reserve_s == 120.0
    assert actual.bindcraft_memory_fraction == 0.90


def test_missing_frozen_simple_controller_configuration_still_rejects(no_profiles):
    with pytest.raises(ValueError, match="tranche_config_path|TREX_TRANCHE_CONFIG|explicit frozen config path"):
        ExecutionConfig.parse({})


@pytest.mark.parametrize("goal,information,observation", [
    ("target_frame_campaign", "target_frame_task_context", "canonical_af2_target_aligned"),
    ("structural_campaign", "structural_task_aware", "canonical_af2_binder_aligned"),
    (STRUCTURAL, "structural_task_aware", CANONICAL),
])
def test_explicit_current_profiles_are_preserved(no_profiles, monkeypatch, goal, information, observation):
    value = {"tranche_config_path": str(ROOT / "config/campaigns/structural.template.json"),
             "campaign_goal_profile": goal, "information_profile": information,
             "canonical_observation_profile": observation}
    actual = ExecutionConfig.parse(value)
    assert actual.campaign_goal_profile == goal
    assert actual.information_profile == information
    assert actual.canonical_observation_profile == observation
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", goal)
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", observation)
    assert campaign_profiles.goal_profile() == goal
    assert selected_observation_profile() == observation


def test_default_role_and_catalog_prompts_equal_explicit_common_profile(no_profiles, monkeypatch):
    default = (planner.planner_system_prompt(), supervisor.supervisor_system_prompt(),
               prompt_catalog.build_prompt_catalog())
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", STRUCTURAL)
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", CANONICAL)
    explicit = (planner.planner_system_prompt(), supervisor.supervisor_system_prompt(),
                prompt_catalog.build_prompt_catalog())
    assert default == explicit
    assert default[2]["roles"]["planner"]["system_prompt"] == default[0]
    assert default[2]["roles"]["supervisor"]["system_prompt"] == default[1]


@pytest.mark.parametrize("goals", [[], [{"id": "activation", "description": "Functional activation"}]])
def test_authored_su_only_or_optional_goal_is_unchanged_without_profile_environment(
        target_campaign, no_profiles, monkeypatch, goals):
    target_campaign(goals=goals)
    before = campaign_objective.configured()
    prompts = (planner.planner_system_prompt(), supervisor.supervisor_system_prompt())
    assert before["secondary_goals"] == goals
    for key in PROFILE_ENV:
        monkeypatch.delenv(key, raising=False)
    assert campaign_objective.configured() == before
    assert (planner.planner_system_prompt(), supervisor.supervisor_system_prompt()) == prompts
    assert before["profile"] == "su_per_worker_gpu_hour"


@pytest.mark.parametrize("profile,expected", [
    (None, True), ("structural_campaign", True), ("target_frame_campaign", True),
    ("structural_campaign", True), ("", None), ("unknown", None),
])
def test_common_campaign_predicate_preserves_profile_results_and_errors(monkeypatch, profile, expected):
    # The campaign predicate, goal_profile() in GOAL_PROFILES, is checked inline.
    if profile is None:
        monkeypatch.delenv("TREX_CAMPAIGN_GOAL_PROFILE", raising=False)
    else:
        monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", profile)
    if expected is None:
        with pytest.raises(ValueError, match="^Unknown campaign goal profile$"):
            campaign_profiles.goal_profile() in campaign_profiles.GOAL_PROFILES
    else:
        assert (campaign_profiles.goal_profile() in campaign_profiles.GOAL_PROFILES) is expected


LEGACY_REMOVED = "campaign_goal_profile legacy is not supported; use structural_campaign"


def test_removed_legacy_goal_profile_is_rejected_with_an_explicit_message(monkeypatch):
    """Reading the retired ``legacy`` goal profile, or loading it from campaign configuration, raises
    the explicit removal message."""
    from trex.campaign.execution_policy import ExecutionConfig
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "legacy")
    for predicate in (campaign_profiles.goal_profile,
                      lambda: campaign_profiles.goal_profile() in campaign_profiles.GOAL_PROFILES):
        with pytest.raises(ValueError) as raised:
            predicate()
        assert str(raised.value) == LEGACY_REMOVED
    monkeypatch.delenv("TREX_CAMPAIGN_GOAL_PROFILE")
    with pytest.raises(ValueError) as raised:
        ExecutionConfig.parse({"campaign_goal_profile": "legacy", "information_profile": "legacy",
                               "planner_card_profile": "legacy_structural_v1", "controller_policy": "legacy"})
    assert str(raised.value) == LEGACY_REMOVED


def test_controller_entry_exits_on_the_removed_legacy_goal_profile(monkeypatch, tmp_path):
    """The controller entry validates the goal profile before any other work."""
    from trex.campaign import controller_args
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "legacy")
    argv = ["--archive-root", str(tmp_path / "archive"), "--target-constraint", str(tmp_path / "t.json"),
            "--target-pdb", str(tmp_path / "t.pdb"), "--worker-gpus", "1,2",
            "--llm-model", "claude-cli/claude-opus-5"]
    with pytest.raises(SystemExit) as raised:
        controller_args.parse_controller_args(argv)
    assert LEGACY_REMOVED in str(raised.value.code)
    assert not (tmp_path / "archive").exists()


def _validation_sites():
    """Functions that validate the goal profile."""
    from trex import capability_registry, diversity_profile, evidence_reducer, validation
    from trex.backends.worker_memory import bindcraft_memory_environment
    from trex.methods.runtime_settings import runtime_environment
    from trex.tests.fixtures.planner_parsing import _empty_evidence
    return {
        "validation.selected_stack_path": validation.selected_stack_path,
        "validation.validate_install[require_model]": lambda: validation.validate_install(
            target="custom", enabled_families=(), require_model=True, require_backends=False),
        "af2_protocol.selected_protocol": selected_protocol,
        "bindcraft_memory_environment": bindcraft_memory_environment,
        "runtime_settings.runtime_environment": lambda: runtime_environment("complexa_beam"),
        "diversity_profile.active_profile": diversity_profile.active_profile,
        "capability_registry._eval_budget_defaults": lambda: capability_registry._eval_budget_defaults("complexa_mcts"),
        "evidence_reducer.label_axis": lambda: evidence_reducer.label_axis(
            1.5, STRICT_SUCCESS["binder_scRMSD"][0], "decrease", 0.25),
        "evidence_reducer._axis_exclusive": lambda: evidence_reducer._axis_exclusive("binder_scRMSD"),
        "prompt_catalog.prompt_flow[critic]": lambda: prompt_catalog.prompt_flow("critic"),
        "campaign_objective.configured": campaign_objective.configured,
        "planner.build_evidence_for_prompt": lambda: planner.build_evidence_for_prompt(_empty_evidence()),
    }


@pytest.mark.parametrize("value,message", [
    ("legacy", "^" + LEGACY_REMOVED.replace("(", r"\(").replace(")", r"\)") + "$"),
    ("unknown_goal_profile_v1", "^Unknown campaign goal profile$"),
    ("bogus", "^Unknown campaign goal profile$"),
])
def test_removed_or_unknown_goal_profile_still_fails_at_its_previous_validation_points(
        monkeypatch, value, message):
    """Each function validates the goal profile, so a removed or unknown value raises there."""
    for key in PROFILE_ENV + ("TREX_OFFICIAL_BINDER_DEFAULTS", "TREX_BINDCRAFT_MEMORY_FRACTION",
                              "TREX_TARGET_CONTEXT", "TREX_LLM_MODEL"):
        monkeypatch.delenv(key, raising=False)
    sites = _validation_sites()
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", value)
    for name, call in sites.items():
        with pytest.raises(ValueError, match=message):
            call()
            pytest.fail(f"{name} accepted TREX_CAMPAIGN_GOAL_PROFILE={value}")


def test_profile_consumers_remain_independent_of_orchestration_imports():
    import os
    import subprocess
    import sys
    code = r'''
import importlib.abc
import sys
class ForbidOrchestration(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {"trex.campaign_contract", "trex.planner", "trex.supervisor",
                        "trex.execution.campaign_runtime"}:
            raise ImportError("Unexpected orchestration dependency: " + fullname)
sys.meta_path.insert(0, ForbidOrchestration())
from trex.campaign_profiles import GOAL_PROFILES, goal_profile
from trex.target_context import prompt_view
from trex.diversity_profile import active_profile
for goals in ([], [{"id": "activation", "description": "Synthetic activation endpoint"}]):
    data = {"target": {"sequence": "AAA", "residue_start": 1}, "claims": [],
            "objectives": {"allocation": {"profile": "su_per_worker_gpu_hour"},
                           "secondary_goals": goals}}
    assert (goal_profile() in GOAL_PROFILES) is True
    assert active_profile() == "tm_score_0_6"
    view = prompt_view(data, "recorded-source-hash")
    assert view["sha256"] == "recorded-source-hash"
    assert view["target"]["length"] == 3 and view["target"]["residue_start"] == 1
assert not set(sys.modules).intersection({"trex.campaign_contract", "trex.planner", "trex.supervisor",
                                         "trex.execution.campaign_runtime"})
'''
    env = {**os.environ, "TREX_CAMPAIGN_GOAL_PROFILE": "structural_campaign"}
    env.pop("TREX_STRUCTURAL_DIVERSITY_PROFILE", None)
    completed = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT,
                               env=env, text=True, capture_output=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
