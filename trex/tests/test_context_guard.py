"""Bounded evidence projection and serving-tokenizer admission regressions."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import httpx

from trex.llm import context_guard
from trex.llm.context_guard import ContextWindowError
from trex.llm.openai_client import OpenAIClient


def tokenizer(monkeypatch, count, limit=65536):
    posted = []
    class Client:
        def __init__(self, **kwargs):
            assert kwargs["trust_env"] is False
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def post(self, url, json):
            posted.append((url, json))
            return httpx.Response(200, json={"count":count,"max_model_len":limit},
                                  request=httpx.Request("POST",url))
    monkeypatch.setattr(context_guard.httpx, "Client", Client)
    return posted


def test_output_reservation_and_actual_tokenizer_template_are_preserved(monkeypatch):
    posted = tokenizer(monkeypatch, 41459)
    budget = context_guard.check_context(
        "http://127.0.0.1:13814/v1/", model="Qwen/Qwen3.6-27B-FP8",
        messages=[{"role":"user","content":"x"}],max_tokens=16384,
        enable_thinking=True, timeout=30)
    assert budget["reserved_output_tokens"] == 16384
    assert posted[0][0] == "http://127.0.0.1:13814/tokenize"
    assert posted[0][1]["chat_template_kwargs"] == {"enable_thinking":True}


def test_known_overflow_is_rejected_before_generation(monkeypatch):
    tokenizer(monkeypatch, 49616)
    with pytest.raises(ContextWindowError) as caught:
        context_guard.check_context(
            "http://127.0.0.1:8000/v1",model="Qwen/Qwen3.6-27B-FP8",
            messages=[],max_tokens=16384,enable_thinking=True,timeout=30)
    assert caught.value.usage["context_budget"]["input_tokens"] == 49616
    assert caught.value.usage["context_budget"]["reserved_output_tokens"] == 16384


def test_guard_blocks_chat_rpc_when_context_does_not_fit(monkeypatch):
    c = OpenAIClient(model="Qwen/Qwen3.6-27B-FP8",base_url="http://127.0.0.1:8000/v1",
                     api_key="local-only",check_local_context=True)
    create = Mock()
    c.client.chat.completions.create = create
    tokenizer(monkeypatch, 60000)
    with pytest.raises(ContextWindowError):
        c.chat([{"role":"user","content":"x"}],max_tokens=16384)
    create.assert_not_called()


@pytest.mark.parametrize("has_usage", [True, False])
def test_local_response_identity_survives_missing_token_usage(monkeypatch, has_usage):
    model = "Qwen/Qwen3.6-27B-FP8"
    c = OpenAIClient(model=model, base_url="http://127.0.0.1:8000/v1",
                     api_key="local-only", check_local_context=True)
    response = SimpleNamespace(model=model,
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10) if has_usage else None,
        choices=[SimpleNamespace(message=SimpleNamespace(content='{}', tool_calls=[]), finish_reason='stop')])
    c.client.chat.completions.create = Mock(return_value=response)
    tokenizer(monkeypatch, 100)
    monkeypatch.delenv("TREX_MODEL_DIGEST", raising=False)
    out = c.chat([{"role": "user", "content": "x"}])
    # A served alias alone never proves the checkpoint.
    assert out.usage['resolved_model_status'] == 'served_alias_only'
    assert out.usage['model_weights_digest'] is None
    assert out.usage['checkpoint_identity_basis'] == 'unverified_no_weights_manifest_digest'
    monkeypatch.setenv("TREX_MODEL_DIGEST", "a" * 64)
    out = c.chat([{"role": "user", "content": "x"}])
    assert out.usage['resolved_model_status'] == 'verified'
    assert out.usage['model_weights_digest'] == "a" * 64
    assert out.usage['provider'] == 'vllm'
    assert out.usage['resolved_model'] == model
    assert out.usage['model_identity_basis'] == 'local_response_model_exact_match'
    assert out.usage['checkpoint_identity_basis'] == 'weights_manifest_content_sha256'
    assert out.usage['input_tokens'] == (100 if has_usage else None)
    assert out.usage['output_tokens'] == (10 if has_usage else None)
    response.model = 'unexpected-checkpoint'
    with pytest.raises(ValueError, match='Model substitution'):
        c.chat([{"role": "user", "content": "x"}])


@pytest.mark.parametrize("count,limit", [(True,65536),(-1,65536),(2,None),(2,False)])
def test_invalid_tokenizer_metadata_fails_closed(monkeypatch,count,limit):
    tokenizer(monkeypatch,count,limit)
    with pytest.raises(ValueError,match="invalid context budget"):
        context_guard.check_context(
            "http://127.0.0.1:8000/v1",model="Qwen/Qwen3.6-27B-FP8",
            messages=[],max_tokens=16384,enable_thinking=True,timeout=30)
