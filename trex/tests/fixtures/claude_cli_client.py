"""Fixtures and helpers that ``test_claude_cli_client.py`` shares with other test modules."""

import json
import subprocess
import pytest
from trex.llm import claude_cli_client as cli


@pytest.fixture
def metadata(monkeypatch):
    value = {
        "provider": "claude_cli",
        "cli_version": "2.1.284",
        "auth_method": "claude.ai",
    }
    monkeypatch.setattr(cli, "cli_metadata", lambda *a: value)
    return value


@pytest.fixture
def client(metadata):
    return cli.ClaudeCLIClient(binary="/usr/bin/true", max_retries=0)


def envelope(**updates):
    return {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "num_turns": 1,
        "result": '{"ok":true}',
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_read_input_tokens": 900,
            "cache_creation_input_tokens": 100,
        },
        "total_cost_usd": 0.02,
        "session_id": "session-1",
        "modelUsage": {"claude-opus-5": {}},
        **updates,
    }


def completed(data, code=0):
    return subprocess.CompletedProcess([], code, json.dumps(data), "")
