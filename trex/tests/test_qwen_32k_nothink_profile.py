"""qwen_32k_nothink: qwen_32k with thinking off and Planner 0.2 / Supervisor 0.0."""
import json
from types import SimpleNamespace

import pytest

from trex.campaign.controller_args import parse_controller_args
from trex.campaign_entry import PrepareError
from trex.llm.local_server import serving_decoding_flags
from trex.llm.profiles import (CAMPAIGN_LLM_PROFILES, call_identity, get_profile,
                               qualified_local_profile, resolve_llm)
from trex.llm.registry import LOCAL_QWEN_MODEL, create_client, qualified_local_qwen_transport
from trex.tests.fixtures.campaign_model_switching import configured

NAME = 'qwen_32k_nothink'


def test_only_thinking_temperatures_decoding_and_notes_differ_from_qwen_32k():
    before, after = get_profile('qwen_32k').as_record(), get_profile(NAME).as_record()
    changed = {key for key in before if before[key] != after[key]}
    assert changed == {'name', 'enable_thinking', 'capture_thinking', 'planner_temperature',
                       'supervisor_temperature', 'decoding', 'notes', 'profile_sha256'}
    assert after['enable_thinking'] is False and after['capture_thinking'] is False
    assert (after['planner_temperature'], after['supervisor_temperature']) == (0.2, 0.0)
    assert (after['timeout_s'], after['max_tokens'], after['max_retries']) == (600.0, 32768, 1)
    assert after['provider'] == 'vllm' and after['requested_model'] == LOCAL_QWEN_MODEL
    assert after['effort'] is None and after['json_extraction'] == before['json_extraction']
    decoding = after['decoding']
    assert decoding['chat_template_kwargs'] == {'enable_thinking': False}
    assert decoding['server_reasoning_parser'] == 'qwen3'
    assert (decoding['planner_temperature'], decoding['supervisor_temperature']) == (0.2, 0.0)
    assert decoding['request_sampling_parameters'] != 'none sent'
    assert 'ORIGINAL_DEFAULTS' in after['notes']


@pytest.mark.parametrize('name,sha', [
    ('qwen_v1', '5ec9543026974596ca27c9072ab2eeddcaad303138aa4370b556772327a5766e'),
    ('qwen_32k', '544af668b3911885c1c9d13aa800d7cc9699d2933831d807ecad44167f9e673e'),
])
def test_existing_qwen_profile_hashes_are_unchanged(name, sha):
    assert get_profile(name).as_record()['profile_sha256'] == sha


def test_campaign_resolution_carries_thinking_off_and_role_temperatures():
    assert NAME in CAMPAIGN_LLM_PROFILES and qualified_local_profile(NAME)
    resolved = resolve_llm(model=None, profile=NAME, campaign=True)
    assert resolved.provider == 'vllm' and resolved.model == LOCAL_QWEN_MODEL
    assert resolved.enable_thinking is False and resolved.capture_thinking is False
    assert (resolved.planner_temperature, resolved.supervisor_temperature) == (0.2, 0.0)
    assert (resolved.timeout_s, resolved.max_tokens) == (600.0, 32768)
    with pytest.raises(ValueError, match='frozen'):
        resolve_llm(model=None, profile=NAME, explicit={'enable_thinking': True}, campaign=True)


def test_shares_qwen_32k_transport_and_server_flags(monkeypatch):
    monkeypatch.setenv('TREX_LLM_PROFILE', NAME)
    monkeypatch.delenv('TREX_LLM_RESOLVED', raising=False)
    monkeypatch.delenv('TREX_CAMPAIGN_GOAL_PROFILE', raising=False)  # outside a campaign profile
    assert qualified_local_qwen_transport(campaign=False)
    assert serving_decoding_flags() == ['--reasoning-parser', 'qwen3']


def test_per_call_identity_reports_role_temperatures(monkeypatch):
    record = resolve_llm(model=None, profile=NAME, campaign=True).as_record()
    monkeypatch.setenv('TREX_LLM_RESOLVED', json.dumps(record))
    planner, supervisor = call_identity({}, role='planner'), call_identity({}, role='supervisor')
    assert planner['llm_profile'] == supervisor['llm_profile'] == NAME
    assert planner['llm_profile_sha256'] == get_profile(NAME).as_record()['profile_sha256']
    assert (planner['requested_temperature'], supervisor['requested_temperature']) == (0.2, 0.0)


def test_authored_profile_reaches_campaign_and_template(tmp_path):
    definition = configured(tmp_path, NAME, qwen=True)
    llm = definition.campaign.llm
    assert llm.profile == NAME and llm.enable_thinking is False and llm.capture_thinking is False
    assert (llm.planner_temperature, llm.supervisor_temperature) == (0.2, 0.0)
    assert llm.effort is None and llm.max_tokens == 32768 and llm.timeout_s == 600
    assert definition.template['tranche_controller']['provider_limits']['max_output_tokens_per_call'] == 32768
    (tmp_path / 'remote').mkdir()
    with pytest.raises(PrepareError, match='(?i)loopback|localhost|local'):
        configured(tmp_path / 'remote', NAME, qwen=True, base_url='https://example.com/v1')


def test_controller_args_resolve_profile_temperatures_and_thinking(tmp_path, monkeypatch):
    monkeypatch.delenv('TREX_CAMPAIGN_GOAL_PROFILE', raising=False)
    monkeypatch.setenv('TREX_LLM_PROFILE', NAME)
    monkeypatch.setenv('TREX_LLM_RESOLVED', '')  # parse_controller_args exports it; restored on teardown
    args = ['--archive-root', str(tmp_path / 'archive'), '--target-constraint', str(tmp_path / 't.json'),
            '--target-pdb', str(tmp_path / 't.pdb'), '--worker-gpus', '1,2,3', '--llm-model', LOCAL_QWEN_MODEL,
            '--llm-profile', NAME, '--vllm-base-url', 'http://127.0.0.1:12999/v1']
    parsed = parse_controller_args(args)
    assert parsed.llm_thinking == 0 and parsed.llm_capture_thinking == 0
    assert (parsed.llm_planner_temperature, parsed.llm_supervisor_temperature) == (0.2, 0.0)
    assert parsed.llm_max_tokens == 32768 and parsed.llm_timeout_s == 600
    with pytest.raises(SystemExit):
        parse_controller_args(args[:-1] + ['https://api.example.org/v1'])


def test_local_transport_sends_thinking_off_and_temperature(monkeypatch):
    monkeypatch.delenv('TREX_CAMPAIGN_GOAL_PROFILE', raising=False)
    monkeypatch.delenv('TREX_LLM_RESOLVED', raising=False)
    monkeypatch.setenv('TREX_LLM_PROFILE', NAME)
    from trex.llm import context_guard, openai_client
    captured = {}

    def complete(**kwargs):
        captured['request'] = kwargs
        message = SimpleNamespace(content='{"ready":true}', reasoning=None, tool_calls=[])
        return SimpleNamespace(model='Qwen/Qwen3.6-27B-FP8', choices=[SimpleNamespace(finish_reason='stop', message=message)],
                               usage=SimpleNamespace(prompt_tokens=12, completion_tokens=5))

    def client(**kwargs):
        captured['client'] = kwargs
        return SimpleNamespace(base_url=kwargs['base_url'], chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
    monkeypatch.setattr(openai_client, 'OpenAI', client)

    def context_check(base_url, **kwargs):
        captured['context_request'] = kwargs
        return {'input_tokens': 12, 'reserved_output_tokens': kwargs['max_tokens']}
    monkeypatch.setattr(context_guard, 'check_context', context_check)
    profile = get_profile(NAME)
    llm = create_client(LOCAL_QWEN_MODEL, base_url='http://127.0.0.1:12999/v1', enable_thinking=profile.enable_thinking,
                        capture_thinking=profile.capture_thinking, effort=None, timeout=profile.timeout_s, max_retries=1)
    result = llm.chat([{'role': 'user', 'content': 'probe'}], max_tokens=profile.max_tokens,
                      temperature=profile.planner_temperature)
    assert captured['request']['extra_body'] == {'chat_template_kwargs': {'enable_thinking': False}}
    assert captured['request']['temperature'] == 0.2
    assert captured['request']['max_completion_tokens'] == 32768
    assert captured['context_request']['enable_thinking'] is False
    assert result.text == '{"ready":true}' and result.usage['thinking_enabled'] is False
    captured['client']['http_client'].close()
