"""The production factory accepts only the subscription CLI."""
import pytest
from trex.llm import registry
from trex.llm.claude_cli_client import DEFAULT_MODEL


@pytest.mark.parametrize(
    "model",
    [
        "vllm/test",
        "openai/gpt-test",
        "anthropic/claude-test",
        "claude-opus-5",
        "claude-cli/sonnet",
    ],
)
def test_api_and_server_routing_rejected(model, monkeypatch):
    # Campaign profiles accept only the subscription CLI.
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    with pytest.raises(ValueError):
        registry.create_client(model)


def test_cli_factory_preserves_model_and_limits(monkeypatch):
    calls = []
    monkeypatch.setattr(
        registry, "ClaudeCLIClient", lambda model, **kw: calls.append((model, kw))
    )
    registry.create_client(
        DEFAULT_MODEL, timeout=91, max_retries=2, base_url="", enable_thinking=False
    )
    assert calls == [("claude-opus-5", {"timeout": 91, "max_retries": 2, "enable_thinking": False})]


def test_thinking_and_effort_reach_cli(monkeypatch):
    calls = []
    monkeypatch.setattr(registry, "ClaudeCLIClient", lambda model, **kw: calls.append((model, kw)))
    registry.create_client("claude-cli/claude-opus-5", enable_thinking=True, effort="high", capture_thinking=True)
    assert calls == [("claude-opus-5", {"enable_thinking": True, "effort": "high", "capture_thinking": True})]
