"""Use the serving tokenizer to check a local Qwen request before generation."""
from __future__ import annotations

import httpx

from .context_blocks import SAFETY_MARGIN_TOKENS  # one definition of the 256-token margin


class ContextWindowError(ValueError):
    def __init__(self, budget: dict):
        self.usage = {"context_budget": budget}
        super().__init__(
            f"Input context budget exceeded: {budget['input_tokens']} input + "
            f"{budget['reserved_output_tokens']} output + {budget['safety_margin_tokens']} margin "
            f"> {budget['max_model_len']}; compress evidence, keep the output reservation."
        )


def check_context(base_url, *, model, messages, max_tokens, enable_thinking, timeout, tools=None):
    # This entry point is used only for the validated local vLLM transport.
    from .registry import validate_local_qwen_endpoint
    validate_local_qwen_endpoint(str(base_url))
    request = {
        "model": model, "messages": messages, "add_generation_prompt": True,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if tools:
        request["tools"] = tools
    endpoint = str(base_url).rstrip("/").removesuffix("/v1") + "/tokenize"
    with httpx.Client(trust_env=False, timeout=min(30.0, timeout)) as client:
        response = client.post(endpoint, json=request)
        response.raise_for_status()
        data = response.json()
    count, limit = data.get("count"), data.get("max_model_len")
    if type(count) is not int or count < 0 or type(limit) is not int or limit < 1:
        raise ValueError("Local Qwen tokenizer returned an invalid context budget")
    budget = {"input_tokens": count, "reserved_output_tokens": max_tokens,
              "max_model_len": limit, "safety_margin_tokens": SAFETY_MARGIN_TOKENS,
              "source": "serving_tokenizer"}
    if count + max_tokens + SAFETY_MARGIN_TOKENS > limit:
        raise ContextWindowError(budget)
    return budget
