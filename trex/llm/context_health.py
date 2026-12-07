"""Stop persistent Qwen context rejection instead of silently running fallback forever."""
from __future__ import annotations

import json
import time

from ..schemas import LLMCallRecord
from .registry import LOCAL_QWEN_MODELS, qualified_local_qwen_transport


class ContextHealthStop(RuntimeError):
    pass


class ContextHealthGuard:
    """Per-role failure streak. Resume ignores history; a fitting response resets it.

    This is a fail-closed backstop, not a substitute for evidence compaction.
    Never shorten the reasoning/output budget or discard archived evidence here.
    """

    def __init__(self, archive, model: str, threshold: int = 3):
        if threshold < 1:
            raise ValueError("context failure threshold must be positive")
        # Only the qualified local-Qwen transport prechecks context. Any other
        # client (outside campaign profiles) keeps the per-call fallback to
        # deterministic candidates and never stops the campaign.
        self.enabled = model in LOCAL_QWEN_MODELS and qualified_local_qwen_transport()
        self.threshold = threshold
        self.seen = ({r.call_id for r in archive.iter_records(LLMCallRecord, copy_records=False)}
                     if self.enabled else set())
        self.failures: dict[str, list[str]] = {}

    def check(self, archive):
        if not self.enabled:
            return
        # Read-only: the controller checks on every loop iteration, and a copy of every call
        # record (prompt audit and response text included) grows with the run.
        for record in archive.iter_records(LLMCallRecord, copy_records=False):
            if record.call_id in self.seen:
                continue
            self.seen.add(record.call_id)
            if record.model not in LOCAL_QWEN_MODELS:
                continue
            budget = (record.provider_usage or {}).get("context_budget")
            if not isinstance(budget, dict):
                continue
            keys = ("input_tokens", "reserved_output_tokens", "safety_margin_tokens", "max_model_len")
            if not all(type(budget.get(key)) is int and budget[key] >= 0 for key in keys):
                continue
            count, output, margin, limit = (budget[key] for key in keys)
            failures = self.failures.setdefault(record.role, [])
            if record.parse_status == "call_error" and count + output + margin > limit:
                failures.append(record.call_id)
            elif count + output + margin <= limit and ((record.tokens_out or 0) > 0 or record.response_text):
                failures.clear()
            if len(failures) >= self.threshold:
                event = {"kind": "persistent_llm_context_overflow", "model": record.model,
                         "role": record.role, "failed_call_ids": list(failures),
                         "context_budget": budget, "threshold": self.threshold,
                         "action": "planning fault: retried with a doubling delay (up to 900 s); dispatch continues",
                         "resume_requires": "automatic_on_next_successful_call"}
                path = archive.root / f"llm_context_stop_{time.time_ns()}.json"
                temporary = path.with_suffix(".tmp")
                temporary.write_text(json.dumps(event, indent=2) + "\n")
                temporary.replace(path)
                raise ContextHealthStop(
                    f"Qwen {record.role} context exceeded {self.threshold} times; "
                    f"planning pauses and is retried with a growing delay. Evidence: {path}")
