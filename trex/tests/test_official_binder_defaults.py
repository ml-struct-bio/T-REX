"""Opt-in native defaults must survive configuration, admission and dispatch."""
from pathlib import Path
import json

_COMMON_EXECUTION = {"tranche_config_path": str(Path(__file__).resolve().parents[2] / "config/campaigns/structural.template.json")}

import pytest

from trex.campaign.execution_policy import ExecutionConfig
from trex.capability_registry import default_registry


def test_policy_is_explicit_and_backwards_compatible():
    assert ExecutionConfig.parse({**_COMMON_EXECUTION, }).official_binder_defaults is False
    policy = ExecutionConfig.parse({**_COMMON_EXECUTION, "official_binder_defaults": True})
    assert policy.environment()["TREX_OFFICIAL_BINDER_DEFAULTS"] == "1"
    with pytest.raises(ValueError):
        ExecutionConfig.parse({**_COMMON_EXECUTION, "official_binder_defaults": "true"})


def test_yaml_setting_survives_resolution_and_environment(tmp_path, monkeypatch):
    from trex.tests.fixtures.campaign_interface import _campaign_file
    from trex.campaign.config import load_campaign
    from trex.campaign.environment import applied_environment
    monkeypatch.setenv("TREX_OFFICIAL_BINDER_DEFAULTS", "0")
    path = _campaign_file(tmp_path, families=["bindcraft2"],
                          extra={"execution":{**_COMMON_EXECUTION, "official_binder_defaults":True}})
    campaign = load_campaign(path)
    assert campaign.as_dict()["execution"]["official_binder_defaults"] is True
    with applied_environment(campaign.environment()):
        assert "max_trajectories" not in default_registry().get("bindcraft2").allowed_params
