"""qwen4_32k_nothink: Qwen4 model, qwen4 parser, recipe server flags and model card sampling."""
from types import SimpleNamespace

from trex.llm.local_server import serving_decoding_flags
from trex.llm.profiles import LOCAL_QWEN4_MODEL, get_profile
from trex.llm.registry import create_client, detect_provider


def test_qwen4_profile_serves_and_samples_as_declared(monkeypatch):
    monkeypatch.delenv('TREX_CAMPAIGN_GOAL_PROFILE', raising=False)
    monkeypatch.delenv('TREX_LLM_RESOLVED', raising=False)
    monkeypatch.setenv('TREX_LLM_PROFILE', 'qwen4_32k_nothink')
    from trex.llm import context_guard, openai_client
    assert detect_provider(LOCAL_QWEN4_MODEL, campaign=True) == 'vllm'
    assert serving_decoding_flags() == ['--reasoning-parser', 'qwen4', '--kv-cache-dtype', 'nvfp4',
                                        '--attention-config.indexer_kv_dtype', 'fp8', '--language-model-only']
    captured = {}

    def complete(**kwargs):
        captured.update(kwargs)
        message = SimpleNamespace(content='{"ready":true}', reasoning=None, tool_calls=[])
        return SimpleNamespace(model='Qwen/Qwen4-35B-A3B-FP8', choices=[SimpleNamespace(finish_reason='stop', message=message)],
                               usage=SimpleNamespace(prompt_tokens=12, completion_tokens=5))
    monkeypatch.setattr(openai_client, 'OpenAI', lambda **kw: SimpleNamespace(
        base_url=kw['base_url'], chat=SimpleNamespace(completions=SimpleNamespace(create=complete))))
    monkeypatch.setattr(context_guard, 'check_context', lambda base_url, **kw: {'input_tokens': 12})
    profile = get_profile('qwen4_32k_nothink')
    llm = create_client(LOCAL_QWEN4_MODEL, base_url='http://127.0.0.1:12999/v1', enable_thinking=profile.enable_thinking,
                        capture_thinking=False, effort=None, timeout=profile.timeout_s, max_retries=1)
    llm.chat([{'role': 'user', 'content': 'probe'}], max_tokens=profile.max_tokens, temperature=profile.planner_temperature)
    assert captured['extra_body'] == {'chat_template_kwargs': {'enable_thinking': False}, 'top_k': 20}
    assert (captured['temperature'], captured['top_p'], captured['presence_penalty']) == (0.7, 0.8, 1.5)
