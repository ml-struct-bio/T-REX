"""Timeout overrides validate their own field; scientific settings stay independent."""
import json
import pytest
from trex.campaign.execution_policy import ExecutionConfig, validate_worker_timeouts
from trex.methods.resolve import effective_timeout


@pytest.mark.parametrize("seconds", [60, 2400.0, 604800])
def test_timeout_override_needs_no_second_campaign_config(monkeypatch, seconds):
    overrides = {"complexa_mcts": seconds}
    config = ExecutionConfig.parse({"tranche_config_path": "prepared.json", "worker_timeout_s": overrides})
    assert config.worker_timeout_s == overrides
    monkeypatch.setenv("TREX_WORKER_TIMEOUT_S", json.dumps(overrides))
    result = effective_timeout("complexa_mcts", None)
    assert result["effective_s"] == seconds
    assert result["origin"] == "campaign_override:TREX_WORKER_TIMEOUT_S"
    from trex.controller import _resolve_worker_hard_ceiling_seconds
    assert _resolve_worker_hard_ceiling_seconds("complexa_mcts") == seconds


@pytest.mark.parametrize("overrides", [
    [], {f"family_{i}": 60 for i in range(33)},
    {"complexa_mcts": True}, {"complexa_mcts": "2400"},
    {"complexa_mcts": float("nan")}, {"complexa_mcts": float("inf")},
    {"complexa_mcts": 59}, {"complexa_mcts": 604801},
    {"Bad-name": 2400},
])
def test_timeout_field_validation_preserves_existing_rejections(overrides):
    with pytest.raises(ValueError) as field_error:
        validate_worker_timeouts(overrides)
    with pytest.raises(ValueError) as config_error:
        ExecutionConfig.parse({"tranche_config_path": "prepared.json", "worker_timeout_s": overrides})
    assert str(field_error.value) == str(config_error.value)


def test_runtime_uses_the_same_timeout_validation(monkeypatch):
    monkeypatch.setenv("TREX_WORKER_TIMEOUT_S", '{"complexa_mcts": true}')
    with pytest.raises(ValueError, match="60..604800"):
        effective_timeout("complexa_mcts", None)
    from trex.controller import _resolve_worker_hard_ceiling_seconds
    with pytest.raises(ValueError, match="60..604800"):
        _resolve_worker_hard_ceiling_seconds("complexa_mcts")
