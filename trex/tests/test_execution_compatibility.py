"""Production-profile defaults of new and existing campaigns and the low-level controller."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from trex.campaign.config import parse_campaign
from trex.campaign.controller_args import parse_controller_args
from trex.campaign.models import PolicyConfig, RunConfig


ROOT = Path(__file__).resolve().parents[2]


def _parse_payload(tmp_path, payload):
    from copy import deepcopy
    payload = deepcopy(payload)
    payload.setdefault("execution", {"tranche_config_path": str(ROOT / "config/campaigns/structural.template.json")})
    payload["run"].setdefault("max_wall_hours", RunConfig.max_wall_hours)
    payload["run"].setdefault("worker_gpus", [0, 1])
    payload["run"].setdefault("llm_gpu", None)
    payload.setdefault("llm", {"model": "claude-cli/claude-opus-5"})
    path = tmp_path / "campaign.yaml"
    path.write_text(yaml.safe_dump(payload))
    return parse_campaign(path)


def test_new_campaign_defaults_match_production_profile(tmp_path):
    config = _parse_payload(
        tmp_path,
        {
            'schema': 'trex.campaign',
            "target": {"name": "custom"},
            "run": {"archive_root": "archive"},
        },
    )
    assert config.run.max_wall_hours == RunConfig.max_wall_hours == 48.0
    assert (
        config.policy.selector_mode_window_k == PolicyConfig.selector_mode_window_k == 1
    )
    assert config.policy.evidence_skip is False


@pytest.mark.parametrize("hours", [0.5, 47.0, 48.0, 72.0])
def test_explicit_existing_campaign_values_are_preserved(tmp_path, hours):
    config = _parse_payload(
        tmp_path,
        {
            'schema': 'trex.campaign',
            "target": {"name": "custom"},
            "run": {"archive_root": "archive", "max_wall_hours": hours},
            "policy": {
                "selector_mode_window_k": 10,
            },
        },
    )
    assert config.run.max_wall_hours == hours
    assert config.policy.selector_mode_window_k == 10


def test_low_level_controller_keeps_original_cli_defaults(tmp_path):
    args = parse_controller_args(
        [
            "--archive-root",
            str(tmp_path / "archive"),
            "--target-constraint",
            str(tmp_path / "target.json"),
            "--target-pdb",
            str(tmp_path / "target.pdb"),
            "--worker-gpus", "0,1", "--llm-model", "claude-cli/claude-opus-5",
        ]
    )
    assert args.max_wall_h == 48.0
    assert args.enable_evidence_skip == 0
    assert args.selector_mode_window_k == 10


@pytest.mark.parametrize("key,option", [("selector_quota_realization", "--selector-quota-realization"),
                                        ("selector_adaptive_mode_window_k", "--selector-adaptive-mode-window-k")])
def test_retired_selector_context_settings_are_not_accepted(tmp_path, key, option):
    """These settings fed only the retired diagnostic selector context."""
    with pytest.raises(ValueError, match=f"policy contains unknown key\\(s\\): {key}"):
        _parse_payload(tmp_path, {'schema': 'trex.campaign', "target": {"name": "custom"},
                                  "run": {"archive_root": "archive"}, "policy": {key: True}})
    from trex.campaign.controller_args import controller_parser
    assert option not in {o for action in controller_parser()._actions for o in action.option_strings}


@pytest.mark.parametrize("hours", [float("nan"), float("inf"), -float("inf"), 10**400])
def test_campaign_rejects_nonfinite_time_limits(tmp_path, hours):
    with pytest.raises(ValueError, match="run.max_wall_hours must be finite"):
        _parse_payload(
            tmp_path,
            {
                'schema': 'trex.campaign',
                "target": {"name": "custom"},
                "execution": {"tranche_config_path": str(ROOT / "config/campaigns/structural.template.json")},
                "run": {"archive_root": "archive", "max_wall_hours": hours,
                        "worker_gpus": list(RunConfig.worker_gpus),
                        "llm_gpu": RunConfig(archive_root=tmp_path / "archive").reserved_llm_gpu()},
            },
        )
