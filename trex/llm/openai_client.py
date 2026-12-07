"""OpenAI (GPT) LLM client. Also works with any OpenAI-compatible API."""

import json
import os
import time
import uuid
from typing import List, Optional

from openai import OpenAI

from .base import LLMClient, LLMResponse, ToolCall


class OpenAIResponseError(RuntimeError):
    """A failed provider response with observed attempts and unknown usage kept explicit."""

    def __init__(self, message, *, failure_kind, attempt_count, usage=None):
        super().__init__(message)
        self.usage = {"input_tokens": None, "output_tokens": None, "cost_usd": None,
                      **(usage or {}), "failure_kind": failure_kind, "attempt_count": attempt_count}


def _convert_tools_to_openai(tools: List[dict]) -> List[dict]:
    """Convert canonical (Anthropic) tool format to OpenAI format.

    Anthropic: {"name", "description", "input_schema": {...}}
    OpenAI:    {"type": "function", "function": {"name", "description", "parameters": {...}}}
    """
    result = []
    for tool in tools:
        result.append({
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool.get("input_schema", {"type": "object", "properties": {}}),
            },
        })
    return result


def _convert_messages_to_openai(messages: List[dict], system: str = "") -> List[dict]:
    """Convert canonical messages to OpenAI format.

    Key differences:
    - System message is a regular message with role="system"
    - Tool results use role="tool" with tool_call_id
    - Assistant tool_use blocks become tool_calls array
    """
    result = []
    if system:
        result.append({"role": "system", "content": system})

    for msg in messages:
        role = msg["role"]
        content = msg["content"]

        if role == "assistant":
            # Check if content has tool_use blocks (Anthropic format)
            if isinstance(content, list):
                text_parts = []
                tool_calls = []
                for block in content:
                    if isinstance(block, dict):
                        if block.get("type") == "text":
                            text_parts.append(block["text"])
                        elif block.get("type") == "tool_use":
                            tool_calls.append({
                                "id": block["id"],
                                "type": "function",
                                "function": {
                                    "name": block["name"],
                                    "arguments": json.dumps(block["input"]),
                                },
                            })
                oai_msg = {"role": "assistant"}
                if text_parts:
                    oai_msg["content"] = "\n".join(text_parts)
                else:
                    oai_msg["content"] = None if tool_calls else ""
                if tool_calls:
                    oai_msg["tool_calls"] = tool_calls
                result.append(oai_msg)
            else:
                result.append({"role": "assistant", "content": content})

        elif role == "user":
            # Check for tool_result blocks (Anthropic format)
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        result.append({
                            "role": "tool",
                            "tool_call_id": block["tool_use_id"],
                            "content": block["content"],
                        })
                    else:
                        result.append({"role": "user", "content": str(block)})
            else:
                result.append({"role": "user", "content": content})

        else:
            result.append(msg)

    return result


class OpenAIClient(LLMClient):
    """GPT via OpenAI SDK. Also works with any OpenAI-compatible API.

    When ``enable_thinking`` is True, sends the Qwen/vLLM
    ``chat_template_kwargs.enable_thinking`` flag and stores any returned
    reasoning text on ``LLMResponse.thinking``.
    """

    def __init__(
        self,
        model: str = "gpt-5.4-mini",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        enable_thinking: bool = False,
        capture_thinking: bool = False,
        check_local_context: bool = False,
        **kwargs,
    ):
        super().__init__(model)
        self.enable_thinking = enable_thinking
        self.capture_thinking = capture_thinking
        self.check_local_context = check_local_context
        client_kwargs = {}
        if base_url:
            client_kwargs["base_url"] = base_url
        if api_key:
            client_kwargs["api_key"] = api_key
        self.timeout = float(kwargs.get("timeout", 300))
        self.max_retries = int(kwargs.pop("max_retries", 1))
        kwargs["max_retries"] = 0
        client_kwargs.update(kwargs)
        self.client = OpenAI(**client_kwargs)

    def chat(
        self,
        messages: List[dict],
        system: str = "",
        tools: Optional[List[dict]] = None,
        max_tokens: int = 4096,
        temperature: Optional[float] = None,
    ) -> LLMResponse:
        oai_messages = _convert_messages_to_openai(messages, system)
        # The plain OpenAI-compatible client raises the output floor when thinking
        # is requested; the qualified local-Qwen transport keeps the exact budget.
        effective_max = (max(max_tokens, 8192) if self.enable_thinking and not self.check_local_context
                         else max_tokens)

        kwargs = {
            "model": self.model,
            "max_completion_tokens": effective_max,
            "messages": oai_messages,
        }
        if temperature is not None:
            kwargs["temperature"] = float(temperature)
        if tools:
            kwargs["tools"] = _convert_tools_to_openai(tools)
        if self.check_local_context:
            # Qualified local-Qwen transport: explicit flag on every request.
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": self.enable_thinking}}
            from .profiles import selected_local_profile
            sampling = dict(getattr(selected_local_profile(), "decoding", {}).get("request_sampling", {}))
            if "top_k" in sampling:  # not an OpenAI parameter; vLLM reads it from the body
                kwargs["extra_body"]["top_k"] = sampling.pop("top_k")
            kwargs.update(sampling)
        elif self.enable_thinking:
            # Plain OpenAI-compatible client: Qwen/vLLM flag only when requested;
            # other OpenAI-compatible endpoints never receive chat_template_kwargs.
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True}}

        from ..execution.deadline import remaining_call_seconds
        started = time.monotonic()
        context_budget = None
        if self.check_local_context:
            from .context_guard import check_context
            context_budget = check_context(
                self.client.base_url, model=self.model, messages=oai_messages,
                max_tokens=max_tokens, enable_thinking=self.enable_thinking,
                timeout=remaining_call_seconds(self.timeout), tools=kwargs.get("tools"),
            )
        for attempt in range(self.max_retries + 1):
            kwargs["timeout"] = remaining_call_seconds(self.timeout - (time.monotonic() - started))
            provider_budget = None
            provider_token = None
            attempt_usage = None
            failure = None
            invoked = False
            try:
                if os.environ.get("TREX_PROVIDER_BUDGET_ROOT"):
                    from ..execution.provider_budget import ProviderBudget
                    provider_budget = ProviderBudget(os.environ["TREX_PROVIDER_BUDGET_ROOT"])
                    provider_token = provider_budget.reserve(
                        # Bound model-visible content, as the Claude transport
                        # does; JSON escaping is not additional prompt content.
                        prompt="\n".join(m["content"] if isinstance(m.get("content"), str)
                                         else json.dumps(m.get("content"), ensure_ascii=False)
                                         for m in oai_messages) +
                               (json.dumps(kwargs["tools"], ensure_ascii=False) if tools else ""),
                        max_output_tokens=effective_max)
                invoked = True
                resp = self.client.chat.completions.create(**kwargs)
                if resp is None:
                    raise OpenAIResponseError("Provider returned an empty response",
                        failure_kind="provider_error", attempt_count=attempt + 1)
                reported = getattr(resp, "usage", None)
                attempt_usage = {
                    "input_tokens": getattr(reported, "prompt_tokens", None),
                    "output_tokens": getattr(reported, "completion_tokens", None),
                    # Local serving has no API-dollar receipt. Unknown is not $0.
                    "cost_usd": None,
                    "resolved_models": [getattr(resp, "model", None)],
                }
                for detail, key in (("prompt_tokens_details", "cached_tokens"),
                                    ("completion_tokens_details", "reasoning_tokens")):
                    native = getattr(reported, detail, None)
                    value = getattr(native, key, None)
                    if value is not None:
                        attempt_usage[key] = value
                break
            except Exception as exc:
                from .local_server import owned_server_stop_requested
                if invoked and self.check_local_context and owned_server_stop_requested():
                    stopped = OpenAIResponseError("Owned local model server stopped during campaign shutdown",
                        failure_kind="stopped", attempt_count=attempt + 1, usage=attempt_usage)
                    failure = f"{type(stopped).__name__}: {stopped}"
                    raise stopped from exc
                failure = f"{type(exc).__name__}: {exc}"
                if attempt == self.max_retries or type(exc).__name__ not in {
                    "APITimeoutError", "APIConnectionError", "RateLimitError", "InternalServerError"}:
                    raise
            except BaseException as exc:
                failure = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                if provider_token:
                    provider_budget.finish(provider_token, usage=attempt_usage, failure=failure)
        if self.check_local_context:
            # Loopback served alias must match exactly; provider APIs may return
            # dated snapshot names, so other endpoints are not checked here.
            if resp.model != self.model:
                raise ValueError(f"Model substitution: requested {self.model}, observed {resp.model}")
        choice = resp.choices[0]
        thinking_text = (getattr(choice.message, "reasoning", None)
                         or getattr(choice.message, "reasoning_content", None) or "")

        # Parse tool calls
        tool_calls = []
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                tool_calls.append(ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=json.loads(tc.function.arguments),
                ))

        usage = {
            # Missing provider counts stay unknown (None), never zero.
            "input_tokens": getattr(resp.usage, "prompt_tokens", None) if resp.usage else None,
            "output_tokens": getattr(resp.usage, "completion_tokens", None) if resp.usage else None,
            "resolved_models": [resp.model],
            "stop_reason": choice.finish_reason,
            "thinking_enabled": self.enable_thinking,
            "context_budget": context_budget,
            "reasoning_text": thinking_text if self.capture_thinking else "",
            "attempt_count": attempt + 1,
        }
        if choice.finish_reason == "content_filter":
            usage["failure_kind"] = "refusal"
        elif choice.finish_reason == "length":
            usage["failure_kind"] = "truncation"
        if self.check_local_context:
            # The loopback served alias was checked above. That alone does not
            # establish the checkpoint: identity is verified only when the
            # launcher verified the weights manifest and exported its digest.
            from ..provenance import model_digest_from_env
            digest = model_digest_from_env()
            usage.update(provider="vllm", requested_model=self.model,
                         resolved_model=resp.model,
                         resolved_model_status="verified" if digest else "served_alias_only",
                         model_identity_basis="local_response_model_exact_match",
                         model_weights_digest=digest,
                         checkpoint_identity_basis=(
                             "weights_manifest_content_sha256" if digest
                             else "unverified_no_weights_manifest_digest"))

        return LLMResponse(
            text=choice.message.content or "",
            tool_calls=tool_calls,
            stop_reason="tool_use" if tool_calls else (choice.finish_reason or "end_turn"),
            model=resp.model,
            usage=usage,
            thinking=thinking_text,
        )
