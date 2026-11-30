"""Anthropic (Claude) LLM client."""

import json
from typing import List, Optional

import anthropic

from .base import LLMClient, LLMResponse, ToolCall


class AnthropicClient(LLMClient):
    """Claude via Anthropic SDK. Tools use native format (no conversion needed)."""

    def __init__(self, model: str = "claude-haiku-4-5-20251001", **kwargs):
        super().__init__(model)
        self.client = anthropic.Anthropic(**kwargs)

    def chat(
        self,
        messages: List[dict],
        system: str = "",
        tools: Optional[List[dict]] = None,
        max_tokens: int = 4096,
        temperature: Optional[float] = None,
    ) -> LLMResponse:
        kwargs = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        if temperature is not None:
            kwargs["temperature"] = float(temperature)
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = tools

        resp = self.client.messages.create(**kwargs)

        # Parse response
        text_parts = []
        tool_calls = []
        for block in resp.content:
            if hasattr(block, "text"):
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(
                    id=block.id,
                    name=block.name,
                    arguments=block.input,
                ))

        usage = getattr(resp, "usage", None)
        stop_reason = getattr(resp, "stop_reason", None)
        return LLMResponse(
            text="\n".join(text_parts),
            tool_calls=tool_calls,
            stop_reason="tool_use" if tool_calls else (stop_reason or "end_turn"),
            model=resp.model,
            usage={
                # Missing counts stay unknown; refusal/max_tokens stay visible.
                "input_tokens": getattr(usage, "input_tokens", None),
                "output_tokens": getattr(usage, "output_tokens", None),
                "stop_reason": stop_reason,
                "resolved_models": [resp.model],
            },
        )
