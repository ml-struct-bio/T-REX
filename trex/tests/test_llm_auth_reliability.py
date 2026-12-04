"""Credential rotation and fail-closed controller regressions; no real secrets."""
import json
import os
import subprocess
from dataclasses import replace

import pytest

from trex.archive import Archive
from trex.llm import claude_cli_client as cli
from trex.llm.auth import ClaudeAuthenticationError, load_token_file
from trex.llm.auth_health import AuthenticationHealthGuard, AuthenticationHealthStop
from trex.live_tick import _llm_call_record


@pytest.fixture(autouse=True)
def private_environment(monkeypatch):
    monkeypatch.delenv("TREX_CLAUDE_TOKEN_FILE", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)


def private_file(tmp_path, name="token", text="synthetic-token"):
    path = tmp_path / name
    path.write_text(text)
    path.chmod(0o600)
    return path


def test_rotation_is_visible_without_restarting_controller(tmp_path, monkeypatch):
    path = private_file(tmp_path)
    monkeypatch.setenv("TREX_CLAUDE_TOKEN_FILE", str(path))
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "stale-parent-environment")
    first = cli.subscription_environment()
    replacement = private_file(tmp_path, "new", "rotated-token")
    replacement.replace(path)
    second = cli.subscription_environment()
    assert first["CLAUDE_CODE_OAUTH_TOKEN"] == "synthetic-token"
    assert second["CLAUDE_CODE_OAUTH_TOKEN"] == "rotated-token"
    assert os.environ["CLAUDE_CODE_OAUTH_TOKEN"] == "stale-parent-environment"


@pytest.mark.parametrize("kind", ["missing", "symlink", "public", "empty", "multiple", "oversize", "nonascii", "directory"])
def test_invalid_file_fails_closed_without_secret_disclosure(tmp_path, kind):
    path = private_file(tmp_path)
    if kind == "missing":
        path.unlink()
    elif kind == "symlink":
        other = private_file(tmp_path, "target")
        path.unlink()
        path.symlink_to(other)
    elif kind == "public":
        path.chmod(0o644)
    elif kind == "empty":
        path.write_text("")
    elif kind == "multiple":
        path.write_text("synthetic-token another")
    elif kind == "oversize":
        path.write_text("x" * 17000)
    elif kind == "nonascii":
        path.write_bytes(b"synthetic-token\xff")
    else:
        path.unlink()
        path.mkdir()
    env = {"TREX_CLAUDE_TOKEN_FILE": str(path), "CLAUDE_CODE_OAUTH_TOKEN": "inherited-secret"}
    with pytest.raises(ClaudeAuthenticationError) as caught:
        load_token_file(env)
    assert "synthetic-token" not in str(caught.value)
    assert "inherited-secret" not in str(caught.value)


@pytest.mark.parametrize("rotate", [False, True])
def test_401_retries_only_a_rotated_token(tmp_path, monkeypatch, rotate):
    path = private_file(tmp_path)
    monkeypatch.setenv("TREX_CLAUDE_TOKEN_FILE", str(path))
    monkeypatch.setattr(cli, "cli_metadata", lambda *a: {"auth_method": "oauth_token"})
    monkeypatch.setattr(cli.time, "sleep", lambda *a: None)
    client = cli.ClaudeCLIClient(binary="/usr/bin/true", max_retries=1)
    observed = []
    def run(argv, prompt, workdir, env, timeout):
        observed.append(env["CLAUDE_CODE_OAUTH_TOKEN"])
        if len(observed) == 1:
            if rotate:
                private_file(tmp_path, "new", "rotated-token").replace(path)
            data = {"is_error": True, "result": "401 OAuth access token has expired synthetic-token"}
            return subprocess.CompletedProcess(argv, 1, json.dumps(data), "")
        return subprocess.CompletedProcess(argv, 0, json.dumps({"result": "ok", "num_turns": 1, "modelUsage": {"claude-opus-5": {}}}), "")
    monkeypatch.setattr(client, "_run", run)
    if rotate:
        response = client.chat([{"role": "user", "content": "x"}])
        assert response.text == "ok"
        assert response.usage["attempt_count"] == 2
        assert response.usage["credential_rotation_retry"]
        assert "synthetic-token" not in json.dumps(response.usage)
        assert observed == ["synthetic-token", "rotated-token"]
    else:
        with pytest.raises(cli.ClaudeCLIError) as caught:
            client.chat([{"role": "user", "content": "x"}])
        assert caught.value.usage["failure_kind"] == "authentication"
        assert "synthetic-token" not in str(caught.value)
        assert len(observed) == 1


from trex.tests.fixtures.llm_auth_reliability import record  # noqa: F401


def test_guard_records_stop_and_ignores_historical_failures(tmp_path):
    archive = Archive(tmp_path)
    archive.append(record(0))
    guard = AuthenticationHealthGuard(archive, "claude-cli/claude-opus-5")
    for n in (1, 2):
        archive.append(record(n))
        guard.check(archive)
        guard.check(archive)  # repeated read must not count twice
    archive.append(record(3))
    with pytest.raises(AuthenticationHealthStop):
        guard.check(archive)
    events = list(tmp_path.glob("llm_auth_stop_*.json"))
    assert len(events) == 1
    event = json.loads(events[0].read_text())
    assert event["action"] == "planning fault: retried with a doubling delay (up to 900 s); dispatch continues"
    assert len(event["failed_call_ids"]) == 3
    assert len(list(archive.iter_records(type(record(0))))) == 4


def test_success_resets_but_skips_and_network_errors_do_not(tmp_path):
    archive = Archive(tmp_path)
    guard = AuthenticationHealthGuard(archive, "claude-cli/claude-opus-5", threshold=2)
    for r in [record(1), record(2, "ok"), record(3),
              replace(record(4), parse_status="skipped", fail_reason="skipped", provider_usage={}),
              record(5, "call_error", "network connection reset")]:
        archive.append(r)
        guard.check(archive)
    archive.append(record(6))
    with pytest.raises(AuthenticationHealthStop):
        guard.check(archive)


def test_controller_drains_workers_on_guard_error(monkeypatch):
    from trex import controller
    drained = []
    def run(*args, cleanup_callbacks, **kwargs):
        cleanup_callbacks.append(lambda: drained.append(True))
        raise AuthenticationHealthStop("synthetic auth stop")
    monkeypatch.setattr(controller, "_main", run)
    with pytest.raises(AuthenticationHealthStop):
        controller.main([])
    assert drained == [True]


def test_auth_status_is_rechecked_after_credential_change(tmp_path, monkeypatch):
    path = private_file(tmp_path)
    monkeypatch.setenv("TREX_CLAUDE_TOKEN_FILE", str(path))
    statuses = iter(["oauth_token", "claude.ai"])
    def run(argv, **kwargs):
        if "--version" in argv:
            return subprocess.CompletedProcess(argv, 0, "2.1.284", "")
        return subprocess.CompletedProcess(argv, 0, json.dumps({
            "loggedIn": True, "authMethod": next(statuses), "apiProvider": "firstParty"}), "")
    monkeypatch.setattr(cli.subprocess, "run", run)
    cli._version.cache_clear()
    assert cli._inspect("/synthetic/claude", 1)["auth_method"] == "oauth_token"
    with pytest.raises(ClaudeAuthenticationError, match="was not selected"):
        cli._inspect("/synthetic/claude", 1)
    cli._version.cache_clear()


def test_failed_rotation_preserves_completed_attempt_usage(tmp_path, monkeypatch):
    path = private_file(tmp_path)
    monkeypatch.setenv("TREX_CLAUDE_TOKEN_FILE", str(path))
    monkeypatch.setattr(cli, "cli_metadata", lambda *a: {"auth_method":"oauth_token"})
    client = cli.ClaudeCLIClient(binary="/usr/bin/true", max_retries=1)
    def run(argv, *args):
        path.unlink()
        return subprocess.CompletedProcess(argv, 1, json.dumps({
            "is_error":True,"result":"401 OAuth access token has expired",
            "usage":{"input_tokens":7}}), "")
    monkeypatch.setattr(client, "_run", run)
    with pytest.raises(cli.ClaudeCLIError) as caught:
        client.chat([{"role":"user","content":"x"}])
    assert caught.value.usage["attempt_count"] == 1
    assert caught.value.usage["input_tokens"] == 7
    assert caught.value.usage["failure_kind"] == "authentication"
    assert caught.value.usage["attempt_errors"] == ["401 OAuth access token has expired"]
