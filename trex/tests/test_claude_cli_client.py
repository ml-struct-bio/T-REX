"""Offline regressions for the subscription-only process boundary."""
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from trex.llm import create_client
from trex.llm import claude_cli_client as cli
from trex.live_tick import _llm_call_record
from trex.tests.fixtures.campaign_control import campaign, bridge  # noqa:F401


from trex.tests.fixtures.claude_cli_client import metadata, client, envelope, completed  # noqa: F401


def test_capacity_report_keeps_models_separate_and_does_not_invent_admission(client):
    parsed = client._parse(envelope(modelUsage={
        "claude-opus-5": {"contextWindow": 1000000, "maxOutputTokens": 128000},
        "another-model": {"contextWindow": True, "maxOutputTokens": -1},
        "missing-model": {},
    }))
    report = parsed.usage["model_capacity_report"]
    assert report["claude-opus-5"]["context_window_tokens"] == 1000000
    assert report["claude-opus-5"]["max_output_tokens"] == 128000
    assert report["another-model"]["context_window_tokens"] is None
    assert report["another-model"]["max_output_tokens"] is None
    assert report["missing-model"]["context_window_tokens"] is None
    assert all(not row["precall_admission_verified"] for row in report.values())
    assert parsed.model == "unknown"


@pytest.mark.parametrize("turns", [None, 0, 2, True, 1.0])
def test_continuation_or_unknown_turn_count_cannot_authorize(client, monkeypatch, turns):
    # A CLI success envelope and parseable final JSON are insufficient when
    # an internal continuation has violated the requested one-turn boundary.
    monkeypatch.setattr(client, "_run", lambda *a, **kw: completed(envelope(num_turns=turns)))
    with pytest.raises(cli.ClaudeCLIError, match="one-turn contract") as exc:
        client.chat([{"role":"user","content":"Return one decision"}])
    assert exc.value.usage["cli_num_turns"] == turns
    assert exc.value.usage["cli_turn_limit_status"] == "unqualified"
    assert exc.value.usage["attempt_count"] == 1
    assert exc.value.usage["rejected_public_text"] == '{"ok":true}'


def test_subscription_environment_removes_api_and_provider_overrides(monkeypatch):
    for name in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_FOUNDRY",
        "CLAUDE_CODE_EFFORT_LEVEL",
        "MAX_THINKING_TOKENS",
    ):
        monkeypatch.setenv(name, "must-not-propagate")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "subscription-secret")
    env = cli.subscription_environment()
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "subscription-secret"
    assert not any(k.startswith("ANTHROPIC_") for k in env)
    assert not any(k.startswith("CLAUDE_CODE_USE_") for k in env)
    assert "CLAUDE_CODE_EFFORT_LEVEL" not in env
    assert "MAX_THINKING_TOKENS" not in env


@pytest.mark.parametrize("model", ["claude-opus-5", "claude-opus-5-5"])
def test_adaptive_thinking_uses_explicit_effort_without_zero_budget(metadata, monkeypatch, model):
    client = cli.ClaudeCLIClient(model=model, binary="/usr/bin/true", enable_thinking=True, effort="high", max_retries=0)
    def run(argv, prompt, cwd, env, timeout):
        assert "MAX_THINKING_TOKENS" not in env
        assert argv[argv.index("--effort") + 1] == "high"
        settings = json.loads(argv[argv.index("--settings") + 1])
        assert settings["alwaysThinkingEnabled"] is True
        return completed(envelope(modelUsage={model: {}}))
    monkeypatch.setattr(client, "_run", run)
    result = client.chat([{"role": "user", "content": "x"}])
    assert result.usage["execution"]["thinking_enabled"] is True
    assert result.usage["execution"]["effort_requested"] == "high"


def test_opus55_always_on_is_reported_even_if_false_requested(metadata, monkeypatch):
    client = cli.ClaudeCLIClient(model="claude-opus-5-5", binary="/usr/bin/true", max_retries=0)
    def run(argv, prompt, cwd, env, timeout):
        assert "MAX_THINKING_TOKENS" not in env
        return completed(envelope(modelUsage={"claude-opus-5-5": {}}))
    monkeypatch.setattr(client, "_run", run)
    meta = client.chat([{"role": "user", "content": "x"}]).usage["execution"]
    assert meta["thinking_requested"] is False
    assert meta["thinking_enabled"] is True and meta["thinking_mandatory"] is True


def test_stream_summaries_separate_from_final_json(metadata, monkeypatch):
    client = cli.ClaudeCLIClient(model="claude-opus-5", binary="/usr/bin/true", enable_thinking=True, effort="high", capture_thinking=True, max_retries=0)
    events = [
        {"type": "system", "subtype": "init"},
        {"type": "assistant", "message": {"content": [
            {"type": "thinking", "thinking": "Check the observed evidence before ranking.", "signature": "not-archived"},
            {"type": "redacted_thinking", "data": "not-archived"},
            {"type": "text", "text": '{"ok":true}'}]}},
        envelope(modelUsage={"claude-opus-5": {}}),
    ]
    def run(argv, *args):
        assert argv[argv.index("--output-format") + 1] == "stream-json"
        assert "--verbose" in argv
        return subprocess.CompletedProcess(argv, 0, "\n".join(map(json.dumps, events)), "")
    monkeypatch.setattr(client, "_run", run)
    result = client.chat([{"role": "user", "content": "x"}])
    assert result.text == '{"ok":true}'
    assert result.thinking.startswith("Check the observed")
    assert result.usage["thinking_blocks"] == 1
    assert result.usage["redacted_thinking_blocks"] == 1
    assert "not-archived" not in json.dumps(result.usage)


def test_model_substitution_fails_with_observed_identity(metadata, monkeypatch):
    client = cli.ClaudeCLIClient(model="claude-opus-5-5", binary="/usr/bin/true", max_retries=1)
    runner = Mock(return_value=completed(envelope(modelUsage={"claude-opus-5": {}})))
    monkeypatch.setattr(client, "_run", runner)
    with pytest.raises(cli.ClaudeCLIError, match="Model substitution") as error:
        client.chat([{"role": "user", "content": "x"}])
    assert runner.call_count == 1
    assert error.value.usage["resolved_models"] == ["claude-opus-5"]


@pytest.mark.parametrize("stdout", ['{"type":"system"}', 'invalid', '{}\n[]', '{"type":"result"}\n{"type":"result"}'])
def test_incomplete_or_malformed_stream_fails_closed(metadata, monkeypatch, stdout):
    client = cli.ClaudeCLIClient(model="claude-opus-5", binary="/usr/bin/true", enable_thinking=True, capture_thinking=True, max_retries=0)
    monkeypatch.setattr(client, "_run", lambda *a: subprocess.CompletedProcess([], 0, stdout, ""))
    with pytest.raises(cli.ClaudeCLIError):
        client.chat([{"role": "user", "content": "x"}])


@pytest.mark.parametrize("kwargs", [{"effort":"ultracode"}, {"enable_thinking":"true"}, {"capture_thinking":1}, {"effort":"high"}, {"capture_thinking":True}])
def test_invalid_thinking_configuration_fails(metadata, kwargs):
    with pytest.raises(ValueError):
        cli.ClaudeCLIClient(model="claude-opus-5", binary="/usr/bin/true", **kwargs)


@pytest.mark.parametrize(
    "model", ["vllm/Qwen/model", "claude-haiku-4-5", "gpt-4o", "http://localhost/model"]
)
def test_no_api_or_local_provider_fallback(model, monkeypatch):
    # Campaign profiles allow no SDK/API or arbitrary local
    # provider. The public path keeps its own routing.
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    with pytest.raises(ValueError, match="Choose claude-cli"):
        create_client(model)


def test_long_prompts_use_stdin_and_file_not_argv(tmp_path, metadata):
    fake = tmp_path / "fake-claude"
    fake.write_text(
        f"#!{sys.executable}\n"
        + """import json,sys,os
from pathlib import Path
args=sys.argv[1:]
system=Path(args[args.index('--system-prompt-file')+1]).read_text()
text=sys.stdin.read()
print(json.dumps({'subtype':'success','num_turns':1,'modelUsage':{'claude-opus-5':{}},'result':json.dumps({'input':len(text),'system':len(system),'max':os.environ['CLAUDE_CODE_MAX_OUTPUT_TOKENS'],'args':args})}))
"""
    )
    fake.chmod(0o700)
    c = cli.ClaudeCLIClient(binary=str(fake), max_retries=0)
    r = c.chat(
        [{"role": "user", "content": "x" * 200000}], system="s" * 180000, max_tokens=512
    )
    result = json.loads(r.text)
    assert (
        result["input"] == 200000
        and result["system"] == 180000
        and result["max"] == "512"
    )
    args = result["args"]
    assert args[args.index("--tools") + 1] == ""
    assert "--safe-mode" in args and "--no-session-persistence" in args
    assert "--max-turns" in args and "--strict-mcp-config" in args
    assert not Path(args[args.index("--system-prompt-file") + 1]).exists()


def test_usage_and_execution_metadata_survive_archive(client, monkeypatch):
    monkeypatch.setattr(client, "_run", lambda *a: completed(envelope()))
    r = client.chat(
        [{"role": "user", "content": "input"}], max_tokens=768, temperature=0.2
    )
    row = _llm_call_record(
        "planner",
        tick_id="t",
        cfg_model=cli.DEFAULT_MODEL,
        prompt_text="input",
        raw_text=r.text,
        valid=True,
        fail_reason=None,

        abstain=False,
        fallback=False,
        latency_s=1,
        usage=r.usage,
    )
    assert row.tokens_in == 1010 and row.tokens_out == 5
    assert row.provider_usage["cost_usd"] == 0.02
    assert row.provider_usage["session_ids"] == ["session-1"]
    assert row.provider_usage["execution"]["requested_temperature"] == 0.2
    assert row.model_digest is None
    assert row.provider_usage['prompt_hash_scope'] == 'reconstructed_prepack_text'


def test_timeout_is_bounded_and_audited(client, monkeypatch):
    runner = Mock(side_effect=subprocess.TimeoutExpired("claude", 1))
    monkeypatch.setattr(client, "_run", runner)
    with pytest.raises(cli.ClaudeCLIError) as error:
        client.chat([{"role": "user", "content": "x"}])
    assert runner.call_count == 1
    assert error.value.usage["attempt_count"] == 1


def test_transient_error_retries_and_keeps_all_usage(client, monkeypatch):
    client.max_retries = 1
    runner = Mock(
        side_effect=[
            completed(envelope(is_error=True, result="503 temporarily unavailable"), 1),
            completed(envelope(session_id="session-2")),
        ]
    )
    monkeypatch.setattr(client, "_run", runner)
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    r = client.chat([{"role": "user", "content": "x"}])
    assert runner.call_count == 2
    assert r.usage["attempt_count"] == 2 and r.usage["input_tokens"] == 2020
    assert r.usage["session_ids"] == ["session-1", "session-2"]


def test_auth_error_never_retries(client, monkeypatch):
    client.max_retries = 2
    runner = Mock(
        return_value=completed(
            envelope(is_error=True, result="authentication failed"), 1
        )
    )
    monkeypatch.setattr(client, "_run", runner)
    with pytest.raises(cli.ClaudeCLIError):
        client.chat([{"role": "user", "content": "x"}])
    assert runner.call_count == 1


@pytest.mark.parametrize(
    "payload", [[], None, {}, {"subtype": "success", "result": ""}]
)
def test_malformed_envelope_fails_closed(client, monkeypatch, payload):
    monkeypatch.setattr(client, "_run", lambda *a: completed(payload))
    with pytest.raises(cli.ClaudeCLIError):
        client.chat([{"role": "user", "content": "x"}])


def test_missing_binary_returns_role_error_not_tick_exception(monkeypatch):
    from trex import planner, supervisor

    monkeypatch.setattr(cli.shutil, "which", lambda _: None)
    for module in (planner, supervisor):
        monkeypatch.setattr(module, "_allowed_evidence_refs", lambda *a: set())
        monkeypatch.setattr(module, "build_user_prompt", lambda *a, **kw: "{}")
    p = planner.call_planner(None, [], [], tick_id_int=1)
    s = supervisor.call_supervisor(None, [], [])
    assert not p.valid and p.fail_reason.startswith("call_error:")
    assert not s.valid and s.fail_reason.startswith("call_error:")


def test_usage_merge_handles_nonnumeric_metadata():
    a = {"input_tokens": 10, "session_ids": ["a"], "execution": {"temperature": None}}
    b = {"input_tokens": 20, "session_ids": ["b"], "execution": {"temperature": None}}
    r = cli.merge_usage(a, b)
    assert r["input_tokens"] == 30 and r["session_ids"] == ["a", "b"]
    assert a["input_tokens"] == 10


@pytest.mark.parametrize("usage", [[], ["invalid"], {"input_tokens": "oops"}])
def test_malformed_usage_is_audited(client, monkeypatch, usage):
    if usage == []:
        usage = ["invalid"]
    monkeypatch.setattr(client, "_run", lambda *a: completed(envelope(usage=usage)))
    with pytest.raises(cli.ClaudeCLIError) as error:
        client.chat([{"role": "user", "content": "x"}])
    assert error.value.usage["attempt_count"] == 1


def test_timeout_kills_process_group(tmp_path):
    import time

    pidfile = tmp_path / "child.pid"
    script = tmp_path / "slow.py"
    script.write_text(
        "import subprocess,sys,time\nfrom pathlib import Path\n"
        f'p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(30)"])\nPath({str(pidfile)!r}).write_text(str(p.pid))\ntime.sleep(30)\n'
    )
    with pytest.raises(subprocess.TimeoutExpired):
        cli.ClaudeCLIClient._run(
            [sys.executable, str(script)], "", str(tmp_path), dict(os.environ), 0.5
        )
    child_pid = int(pidfile.read_text())
    state = Path(f"/proc/{child_pid}/stat")
    for _ in range(20):
        try:
            child_state = state.read_text().split()[2]
        except (FileNotFoundError, ProcessLookupError):
            # The killed child can be reaped while /proc is being read.
            break
        if child_state == "Z":
            break
        time.sleep(0.05)
    else:
        pytest.fail("timed-out CLI left a live child process")


def test_planner_preserves_original_single_call_on_invalid_evidence(monkeypatch, campaign):
    from trex import planner
    from trex.llm.base import LLMResponse
    from trex.tests.fixtures.planner_parsing import _empty_evidence, _valid_card

    from trex.tests.fixtures.campaign_control import card as current_card
    card = current_card(campaign[1])
    card["evidence_refs"] = ["EvidenceSummary"]
    good = {
        "abstain": False,
        "confidence": 0.8,
        "rationale": "fixture",
        "cards": [card],
    }
    bad = json.loads(json.dumps(good))
    bad["cards"][0]["evidence_refs"] = ["available_families_this_cluster.nonexistent"]
    chat = Mock(
        side_effect=[
            LLMResponse(text=json.dumps(bad), usage={"input_tokens": 5}),
            LLMResponse(text=json.dumps(good), usage={"input_tokens": 7}),
        ]
    )
    monkeypatch.setattr(planner, "create_client", lambda *a, **k: Mock(chat=chat))
    output = planner.call_planner(campaign[1], [], [], tick_id_int=1)
    assert not output.valid and output.cards == []
    assert output.usage["input_tokens"] == 5
    assert "validation_repair" not in output.usage
    assert output.fail_reason.startswith("schema_fail:")
    assert chat.call_count == 1
    assert len(chat.call_args.args[0]) == 1


def test_planner_parse_failure_does_not_add_a_model_call(monkeypatch, campaign):
    from trex import planner
    from trex.llm.base import LLMResponse
    from trex.tests.fixtures.planner_parsing import _empty_evidence

    chat = Mock(return_value=LLMResponse(text="not JSON", usage={"input_tokens": 5}))
    monkeypatch.setattr(planner, "create_client", lambda *a, **k: Mock(chat=chat))
    output = planner.call_planner(campaign[1], [], [], tick_id_int=1)
    assert not output.valid and output.cards == []
    assert output.usage["input_tokens"] == 5
    assert chat.call_count == 1




def test_supervisor_nonobject_decision_is_invalid():
    from trex.supervisor import _validate_schema

    payload = {
        "abstain": False,
        "confidence": 0.7,
        "mode_mixture": {"explore": 1, "exploit": 0, "rescue": 0},
        "candidate_decisions": [None],
        "actions": [],
    }
    ok, why = _validate_schema(payload, set())
    assert not ok and why.startswith("malformed_schema:")


def test_factory_rejects_ignored_api_endpoint():
    with pytest.raises(ValueError, match="API endpoints are disabled"):
        create_client(cli.DEFAULT_MODEL, base_url="http://example.invalid")


def stream_completed(*events):
    return subprocess.CompletedProcess([], 0, '\n'.join(json.dumps(e) for e in events), '')


def test_internal_refusal_cannot_be_masked_by_final_end_turn(metadata, monkeypatch):
    client = cli.ClaudeCLIClient(binary='/usr/bin/true', capture_thinking=True,
                                enable_thinking=True, max_retries=1)
    events = [
        {'type':'stream_event', 'event':{'type':'message_delta',
            'delta':{'stop_reason':'refusal', 'stop_details':{'category':'bio'}}, 'usage':{}}},
        envelope(result='', stop_reason='end_turn', num_turns=2),
    ]
    run = Mock(return_value=stream_completed(*events))
    monkeypatch.setattr(client, '_run', run)
    with pytest.raises(cli.ClaudeCLIError, match='refused') as exc:
        client.chat([{'role':'user','content':'fixture'}])
    assert run.call_count == 1
    assert exc.value.usage['failure_kind'] == 'refusal'
    assert exc.value.usage['cost_usd'] == .02
    assert exc.value.usage['cli_stop_reasons'] == ['refusal']
    assert not exc.value.retryable


def test_refusal_with_valid_json_never_authorizes_or_retries(client, monkeypatch):
    client.max_retries = 1
    run = Mock(return_value=completed(envelope(stop_reason='refusal')))
    monkeypatch.setattr(client, '_run', run)
    with pytest.raises(cli.ClaudeCLIError, match='refused'):
        client.chat([{'role':'user','content':'fixture'}])
    assert run.call_count == 1


@pytest.mark.parametrize('source', ['assistant', 'delta', 'envelope'])
def test_internal_model_substitution_is_not_hidden_by_model_usage(metadata, monkeypatch, source):
    client = cli.ClaudeCLIClient(binary='/usr/bin/true', capture_thinking=True,
                                enable_thinking=True, max_retries=1)
    fallback = {'type':'fallback_message', 'model':'claude-opus-4-8'}
    data = envelope(stop_reason='end_turn')
    events = []
    if source == 'assistant':
        events.append({'type':'assistant','message':{'model':fallback['model'], 'content':[]}})
    elif source == 'delta':
        events.append({'type':'stream_event','event':{'type':'message_delta',
            'delta':{'stop_reason':'end_turn'}, 'usage':{'iterations':[fallback]}}})
    else:
        data['usage']['iterations'] = [fallback]
    run = Mock(return_value=stream_completed(*events, data))
    monkeypatch.setattr(client, '_run', run)
    with pytest.raises(cli.ClaudeCLIError, match='ambiguous') as exc:
        client.chat([{'role':'user','content':'fixture'}])
    assert run.call_count == 1
    assert exc.value.usage['resolved_model_status'] == 'unknown'
    assert exc.value.usage['resolved_models'] == ['claude-opus-4-8','claude-opus-5']


def test_normal_public_delta_preserves_single_model_response(metadata, monkeypatch):
    client = cli.ClaudeCLIClient(binary='/usr/bin/true', capture_thinking=True,
                                enable_thinking=True, max_retries=0)
    events = [
        {'type':'assistant','message':{'model':'claude-opus-5','content':[{'type':'text','text':'unused'}]}},
        {'type':'stream_event','event':{'type':'message_delta','delta':{'stop_reason':'end_turn'},
                                      'usage':{'iterations':[]}}},
        envelope(stop_reason='end_turn'),
    ]
    monkeypatch.setattr(client, '_run', lambda *a:stream_completed(*events))
    out = client.chat([{'role':'user','content':'fixture'}])
    assert out.text == '{"ok":true}'  # Only the final envelope authorizes.
    assert out.usage['resolved_model_status'] == 'verified'
    assert out.usage['cli_stop_reasons'] == ['end_turn']
    assert '--include-partial-messages' in out.usage['execution']['resolved_argv']
