"""Unknown provider evidence must not become a verified model or a zero bill."""
import json
import subprocess

import pytest

from trex.llm import claude_cli_client as cli


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(cli, "cli_metadata", lambda *args: {"provider": "claude_cli"})
    return cli.ClaudeCLIClient(binary="/usr/bin/true", max_retries=0)


@pytest.mark.parametrize("models", [{}, {"claude-opus-5": {}, "claude-sonnet-5": {}}])
def test_unknown_model_cannot_authorize_action(client, monkeypatch, models):
    data = {"result": "{}", "subtype": "success", "modelUsage": models}
    assert client._parse(data).model == "unknown"
    monkeypatch.setattr(client, "_run", lambda *args: subprocess.CompletedProcess([], 0, json.dumps(data), ""))
    with pytest.raises(cli.ClaudeCLIError, match="model unknown|Resolved model ambiguous") as failure:
        client.chat([{"role": "user", "content": "qualified action"}])
    assert failure.value.usage["resolved_model_status"] == "unknown"
    assert failure.value.usage["cost_usd"] is None


def test_missing_cost_propagates_through_retry_aggregation(client):
    missing = client._parse({"result": "{}", "modelUsage": {"claude-opus-5": {}}}).usage
    for a, b in [(missing, {"cost_usd": .03}), ({"cost_usd": .03}, missing)]:
        merged = cli.merge_usage(a, b)
        assert merged["cost_usd"] is None
        assert merged["API_equivalent_estimate"] is None
        assert merged["actual_billed_charge"] is None
        assert merged["cost_status"] == "unknown_or_partial"


@pytest.mark.parametrize("cost", [-1, float("nan"), float("inf"), True])
def test_nonfinite_or_negative_cost_is_invalid(client, cost):
    with pytest.raises(ValueError):
        client._parse({"total_cost_usd": cost})
