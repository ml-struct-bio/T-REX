"""Stop persistent authentication failures without discarding worker output."""
from __future__ import annotations

import time

from .auth import is_authentication_error
from ..schemas import LLMCallRecord
from ..identity import atomic_json


class AuthenticationHealthStop(RuntimeError):
    pass


class AuthenticationHealthGuard:
    """Count failed provider calls since the last authenticated response.

    Old calls are excluded on resume. Skips and transient network errors neither
    add authentication failures nor clear them. A schema-invalid response still
    proves authentication worked and clears the streak.
    """

    def __init__(self, archive, model: str, threshold: int = 3):
        if threshold < 1:
            raise ValueError("authentication failure threshold must be positive")
        self.enabled = model.startswith("claude-cli/")
        self.threshold = threshold
        self.seen = {r.call_id for r in archive.iter_records(LLMCallRecord, copy_records=False)} if self.enabled else set()
        self.failures: list[str] = []

    def check(self, archive) -> None:
        if not self.enabled:
            return
        for record in archive.iter_records(LLMCallRecord, copy_records=False):
            if record.call_id in self.seen:
                continue
            self.seen.add(record.call_id)
            if not record.model.startswith("claude-cli/"):
                continue
            usage = record.provider_usage or {}
            if record.parse_status in {"ok", "schema_fail", "parse_fail", "no_hypotheses_or_candidates"} and (
                usage.get("attempt_count", 0) or (record.tokens_out or 0) > 0 or record.response_text
            ):
                self.failures.clear()
            elif record.parse_status == "call_error" and (
                usage.get("failure_kind") == "authentication"
                or is_authentication_error(record.fail_reason or "")
            ):
                self.failures.append(record.call_id)
            if len(self.failures) >= self.threshold:
                event = {
                    "kind": "persistent_llm_authentication_failure",
                    "timestamp_epoch": time.time(),
                    "model": record.model,
                    "threshold": self.threshold,
                    "failed_call_ids": list(self.failures),
                    "tick_id": record.tick_id,
                    "action": "planning fault: retried with a doubling delay (up to 900 s); dispatch continues",
                    "resume_requires": "automatic_on_next_successful_call",
                }
                path = archive.root / f"llm_auth_stop_{time.time_ns()}.json"
                atomic_json(path, event)
                raise AuthenticationHealthStop(
                    f"Claude authentication failed {len(self.failures)} times without "
                    f"an authenticated response; planning pauses and is retried with a growing delay. "
                    f"Evidence: {path}"
                )
