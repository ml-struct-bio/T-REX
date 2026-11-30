from types import SimpleNamespace
import pytest
from trex.campaign.controller_args import parse_controller_args
from trex.llm.registry import LOCAL_QWEN_MODEL, create_client, detect_provider

@pytest.fixture
def qualified_qwen(monkeypatch):
    monkeypatch.delenv('TREX_CAMPAIGN_GOAL_PROFILE', raising=False)
    monkeypatch.delenv('TREX_LLM_RESOLVED', raising=False)
    monkeypatch.setenv('TREX_LLM_PROFILE', 'qwen_v1')

def test_qwen_transport_sends_thinking_and_preserves_provider_output(monkeypatch, qualified_qwen):
    from trex.llm import openai_client
    captured = {}

    def complete(**kwargs):
        captured['request'] = kwargs
        return SimpleNamespace(model='Qwen/Qwen3.6-27B-FP8', choices=[SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content='{"ready":true}', reasoning='provider reasoning', tool_calls=[]))], usage=SimpleNamespace(prompt_tokens=12, completion_tokens=25))

    def client(**kwargs):
        captured['client'] = kwargs
        return SimpleNamespace(base_url=kwargs['base_url'], chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
    monkeypatch.setattr(openai_client, 'OpenAI', client)
    from trex.llm import context_guard

    def context_check(base_url, **kwargs):
        captured['context_request'] = kwargs
        return {'input_tokens': 12, 'reserved_output_tokens': kwargs['max_tokens']}
    monkeypatch.setattr(context_guard, 'check_context', context_check)
    llm = create_client(LOCAL_QWEN_MODEL, base_url='http://127.0.0.1:12999/v1', enable_thinking=True, capture_thinking=True, effort=None, timeout=300, max_retries=1)
    result = llm.chat([{'role': 'user', 'content': 'probe'}], max_tokens=16384)
    assert captured['context_request']['max_tokens'] == 16384
    assert captured['context_request']['enable_thinking'] is True
    assert captured['context_request']['messages'] == [{'role': 'user', 'content': 'probe'}]
    assert result.text == '{"ready":true}'
    assert result.usage['reasoning_text'] == 'provider reasoning'
    assert captured['request']['extra_body']['chat_template_kwargs']['enable_thinking'] is True
    assert captured['request']['max_completion_tokens'] == 16384
    assert captured['client']['timeout'] == 300
    assert 'effort' not in captured['client']
    assert 'capture_thinking' not in captured['client']
    captured['client']['http_client'].close()

@pytest.mark.parametrize('url', ['', 'https://api.openai.com/v1', 'http://example.com:80/v1', 'http://127.0.0.1:12999/other', 'http://u:p@127.0.0.1:12999/v1'])
def test_qwen_requires_explicit_loopback_endpoint(url, qualified_qwen):
    with pytest.raises(ValueError, match='127.0.0.1'):
        create_client(LOCAL_QWEN_MODEL, base_url=url)

def test_claude_stays_cli_only():
    assert detect_provider('claude-cli/claude-opus-5') == 'claude_cli'
    with pytest.raises(ValueError, match='API endpoints'):
        create_client('claude-cli/claude-opus-5', base_url='http://127.0.0.1:12999/v1')

def test_qwen_controller_accepts_only_local_endpoint(qualified_qwen):
    args = ['--archive-root', '/tmp/test', '--target-constraint', '/tmp/t.json', '--target-pdb', '/tmp/t.pdb', '--worker-gpus', '1,2,3', '--llm-model', LOCAL_QWEN_MODEL, '--llm-profile', 'qwen_v1', '--llm-thinking', '1', '--llm-capture-thinking', '1']
    parsed = parse_controller_args(args + ['--vllm-base-url', 'http://127.0.0.1:12999/v1'])
    assert parsed.llm_thinking == 1 and parsed.llm_capture_thinking == 1
    with pytest.raises(SystemExit):
        parse_controller_args(args + ['--vllm-base-url', 'https://api.example.org/v1'])

def test_same_scientific_prompts_for_each_provider(monkeypatch):
    from trex.planner import planner_system_prompt
    from trex.supervisor import supervisor_system_prompt
    observed = []
    for model in [LOCAL_QWEN_MODEL, 'claude-cli/claude-opus-5']:
        monkeypatch.setenv('TREX_LLM_MODEL', model)
        observed.append((planner_system_prompt(), supervisor_system_prompt()))
    assert observed[0] == observed[1]
