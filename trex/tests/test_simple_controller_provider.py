"""Provider response envelope boundaries of the T-REX controller.

These synthetic envelopes extend the existing regression fixtures. They are
not evidence that the provider emitted these combinations in a real campaign.
"""
import json
import os
import socket
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest
from trex import planner
from trex.llm import claude_cli_client as cli
from trex.llm.call_outcome import classify_call
from trex.llm.profiles import resolve_llm
from trex.tests.fixtures.claude_cli_client import envelope, completed, metadata
from trex.tests.fixtures.campaign_control import campaign, bridge
from trex.tests.fixtures.lookup_dialogue import reply, final_card

OBSERVATIONS = []

@pytest.fixture(scope="session", autouse=True)
def write_observations(tmp_path_factory):
    path = tmp_path_factory.mktemp("provider_boundaries") / "observations.json"
    yield
    path.write_text(json.dumps(OBSERVATIONS, indent=2, ensure_ascii=False) + '\n')

@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError('Network access is forbidden in the offline review')
    monkeypatch.setattr(socket.socket, 'connect', deny)
    monkeypatch.setattr(socket, 'create_connection', deny)
    monkeypatch.setattr(cli.time, 'sleep', lambda _: None)


def turn(reason):
    return {'type': 'stream_event', 'event': {'type': 'message_delta',
        'delta': {'stop_reason': reason}, 'usage': {'iterations': []}}}


def stream(*events, code=0):
    return subprocess.CompletedProcess([], code, '\n'.join(map(json.dumps, events)), '')


def stream_client(metadata, monkeypatch, replies, *, retries=0):
    client = cli.ClaudeCLIClient(binary='/usr/bin/true', model='claude-opus-5',
        enable_thinking=True, capture_thinking=True, max_retries=retries, timeout=60)
    runner = Mock(side_effect=replies)
    monkeypatch.setattr(client, '_run', runner)
    return client, runner


def save(case, **details):
    OBSERVATIONS.append({'case': case, **details})


def test_successful_retry_has_successful_final_outcome(metadata, monkeypatch):
    client, runner = stream_client(metadata, monkeypatch, [
        subprocess.TimeoutExpired('fake-cli', 1),
        stream(turn('end_turn'), envelope(stop_reason='end_turn'))], retries=1)
    response = client.chat([{'role': 'user', 'content': 'offline fixture'}])
    outcome = classify_call(valid=True, abstain=False, fail_reason=None,
        usage=response.usage, raw_text=response.text)
    save('timeout_then_success', calls=runner.call_count, outcome=outcome,
         failure_kind=response.usage.get('failure_kind'), usage=response.usage, text=response.text)
    assert runner.call_count == 2
    assert outcome == 'ok', 'A successful final answer is incorrectly classified by an earlier attempt timeout'
    assert response.usage['cost_usd'] is None  # the earlier timeout has unknown spend
    assert 'failure_kind' not in response.usage
    assert response.usage['attempt_failures'][0]['failure_kind'] == 'timeout'
    assert response.usage['attempt_failures'][0]['timeout_scope'] == 'provider_process'


def test_observed_single_turn_max_tokens_never_authorizes(campaign, metadata, monkeypatch):
    _, evidence = campaign
    text = json.dumps(final_card(evidence))
    client, runner = stream_client(metadata, monkeypatch, [
        stream(turn('max_tokens'), envelope(result=text, num_turns=1, stop_reason='end_turn'))])
    monkeypatch.setattr(planner, 'create_client', lambda *a, **kw: client)
    output = planner.call_planner(evidence, [], [], tick_id_int=1)
    save('single_turn_internal_max_tokens', valid=output.valid, cards=len(output.cards),
         calls=runner.call_count, failure=output.fail_reason, usage=output.usage)
    assert not output.valid and not output.cards, 'Observed max_tokens was ignored on the one-turn path'


@pytest.mark.parametrize('error_text', ['provider refused the request', '503 temporarily unavailable'])
def test_structured_refusal_is_preserved_before_error_envelope_retry(metadata, monkeypatch, error_text):
    failed = stream(turn('refusal'), envelope(is_error=True, subtype='error_during_execution',
        result=error_text, stop_reason='refusal'), code=1)
    succeeded = stream(turn('end_turn'), envelope(stop_reason='end_turn'))
    client, runner = stream_client(metadata, monkeypatch, [failed, succeeded], retries=1)
    try:
        response = client.chat([{'role': 'user', 'content': 'offline fixture'}])
        accepted, usage = True, response.usage
    except cli.ClaudeCLIError as exc:
        accepted, usage = False, exc.usage
    save('refusal_error_envelope', error_text=error_text, accepted=accepted,
         calls=runner.call_count, failure_kind=usage.get('failure_kind'), usage=usage)
    assert not accepted and runner.call_count == 1 and usage.get('failure_kind') == 'refusal'


@pytest.mark.parametrize('reason', ['refusal', 'model_mismatch'])
def test_rejected_public_text_is_not_lost_at_adapter_boundary(metadata, monkeypatch, reason):
    text = '{"audit_marker":"retain-this-returned-public-text"}'
    data = envelope(result=text, stop_reason='refusal' if reason == 'refusal' else 'end_turn')
    if reason == 'model_mismatch':
        data['modelUsage'] = {'claude-opus-4-8': {}}
    client, runner = stream_client(metadata, monkeypatch, [stream(turn(data['stop_reason']), data)])
    with pytest.raises(cli.ClaudeCLIError) as error:
        client.chat([{'role': 'user', 'content': 'offline fixture'}])
    usage = error.value.usage
    retained = any(text == v for v in usage.values() if isinstance(v, str))
    save('rejected_text_retention', reason=reason, retained=retained, error=str(error.value), usage=usage)
    assert retained, 'Adapter received the public final text but did not preserve it in its failure record'


@pytest.mark.parametrize('stop', ['refusal', 'content_filter'])
def test_common_dialogue_never_accepts_explicit_refusal(campaign, monkeypatch, stop):
    _, evidence = campaign
    response = reply(final_card(evidence))
    response.stop_reason = stop
    response.usage.update(failure_kind='refusal', stop_reason=stop)
    client = Mock()
    client.chat.return_value = response
    monkeypatch.setattr(planner, 'create_client', lambda *a, **kw: client)
    output = planner.call_planner(evidence, [], [], tick_id_int=1)
    save('common_dialogue_refusal', stop=stop, valid=output.valid, cards=len(output.cards),
         failure=output.fail_reason, calls=client.chat.call_count,
         outcome=classify_call(valid=output.valid, abstain=output.abstain,
             fail_reason=output.fail_reason, usage=output.usage, raw_text=output.raw_text))
    assert not output.valid and not output.cards, 'Common dialogue accepted a response marked as refusal'


def test_named_profiles_capture_events_but_explicit_cli_can_disable_it(metadata):
    named = resolve_llm(model=None, profile='opus5_32k_medium', campaign=True)
    explicit = resolve_llm(model='claude-cli/claude-opus-5', campaign=True,
                          explicit={'capture_thinking': False})
    client = cli.ClaudeCLIClient(binary='/usr/bin/true', enable_thinking=explicit.enable_thinking,
                                capture_thinking=explicit.capture_thinking)
    argv = client._argv(Path('/tmp/unused-system-file'))
    save('event_capture_scope', named_capture=named.capture_thinking,
         explicit_capture=explicit.capture_thinking,
         explicit_format=argv[argv.index('--output-format')+1],
         explicit_partial_events='--include-partial-messages' in argv)
    # This is a scope observation, not a claim of a captured hidden provider event.
    assert named.capture_thinking and not explicit.capture_thinking
    assert argv[argv.index('--output-format')+1] == 'json'


def test_requested_token_limit_is_not_an_aggregate_postcondition(metadata, monkeypatch):
    data = envelope(stop_reason='end_turn', usage={'input_tokens': 10, 'output_tokens': 1200})
    client, runner = stream_client(metadata, monkeypatch, [stream(turn('end_turn'), data)])
    response = client.chat([{'role': 'user', 'content': 'offline fixture'}], max_tokens=1024)
    save('requested_limit_scope', requested=1024, reported=response.usage['output_tokens'], accepted=True)
    # This descriptive probe imposes no rejection policy.
    assert response.usage['output_tokens'] == 1200



def test_local_adapter_content_filter_reaches_planner(campaign, monkeypatch):
    from types import SimpleNamespace
    from trex.llm import openai_client, context_guard
    from trex import provenance
    _, evidence = campaign
    model = 'Qwen/Qwen3.6-27B-FP8'
    message = SimpleNamespace(content=json.dumps(final_card(evidence)), tool_calls=None,
                              reasoning=None, reasoning_content=None)
    native = SimpleNamespace(model=model, choices=[SimpleNamespace(message=message, finish_reason='content_filter')],
                             usage=SimpleNamespace(prompt_tokens=10, completion_tokens=20))
    sdk = SimpleNamespace(base_url='http://127.0.0.1:12999/v1',
                          chat=SimpleNamespace(completions=Mock()))
    sdk.chat.completions.create.return_value = native
    monkeypatch.setattr(openai_client, 'OpenAI', lambda **kwargs: sdk)
    monkeypatch.setattr(context_guard, 'check_context', lambda *args, **kwargs: {'fixture': True})
    monkeypatch.setattr(provenance, 'model_digest_from_env', lambda: 'a'*64)
    client = openai_client.OpenAIClient(model=model, api_key='fixture',
        base_url=sdk.base_url, check_local_context=True, max_retries=0)
    monkeypatch.setattr(planner, 'create_client', lambda *args, **kwargs: client)
    output = planner.call_planner(evidence, [], [], tick_id_int=1)
    save('local_adapter_content_filter_to_planner', valid=output.valid, cards=len(output.cards),
         failure=output.fail_reason, usage_failure_kind=output.usage.get('failure_kind'),
         outcome=classify_call(valid=output.valid, abstain=output.abstain,
             fail_reason=output.fail_reason, usage=output.usage, raw_text=output.raw_text))
    assert not output.valid and not output.cards, 'Real adapter code marked refusal but Planner accepted it'
