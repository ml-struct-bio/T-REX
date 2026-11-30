"""Fixtures and helpers that ``test_campaign_profiles_default_path_parity.py`` shares with other test modules."""
from __future__ import annotations

import pytest
import yaml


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


@pytest.fixture
def legacy(monkeypatch):
    monkeypatch.delenv("TREX_CAMPAIGN_GOAL_PROFILE", raising=False)
    for name in ("TREX_LLM_RESOLVED", "TREX_LLM_PROFILE", "TREX_LLM_MODEL", "TREX_WORKER_GPUS",
                 "TREX_LLM_TIMEOUT_S", "TREX_LLM_MAX_TOKENS", "TREX_LLM_MAX_RETRIES",
                 "TREX_LLM_THINKING", "TREX_LLM_EFFORT", "TREX_LLM_CAPTURE_THINKING",
                 "TREX_VLLM_BASE_URL", "TREX_MODEL_DIGEST", "TREX_TASK_CONTROL",
                 "TREX_POLICY_MODE", "TREX_TARGET_CONTEXT", "TREX_CROSS_CAMPAIGN_MEMORY",
                 "TREX_COMPLEXA_REFINEMENT_EXTENSION", "TREX_HIGH_COST_POOL_RELATIVE_CAPS",
                 "TREX_ADAPTIVE_TIMEOUT", "TREX_OFFICIAL_BINDER_DEFAULTS",
                 "TREX_PRESERVE_PLANNER_SCIENTIFIC_PARAMS", "TREX_STRUCTURAL_DIVERSITY_PROFILE"):
        monkeypatch.delenv(name, raising=False)


def _campaign(tmp_path, run=None, llm=None, policy=None, execution=None):
    payload = {'schema': 'trex.campaign', "target": {"name": "custom"},
               "run": {"archive_root": "archive", **(run or {})}}
    if llm is not None:
        payload["llm"] = llm
    if policy is not None:
        payload["policy"] = policy
    if execution is not None:
        payload["execution"] = execution
    path = tmp_path / "campaign.yaml"
    path.write_text(yaml.safe_dump(payload))
    return path
