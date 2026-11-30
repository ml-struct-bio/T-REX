"""Fixtures and helpers that ``test_llm_auth_reliability.py`` shares with other test modules."""

from trex.live_tick import _llm_call_record


def record(n, status="call_error", detail="401 OAuth access token has expired"):
    return _llm_call_record(
        "planner", tick_id=f"t{n}", cfg_model="claude-cli/claude-opus-5",
        prompt_text="test", raw_text="{}" if status == "ok" else "",
        valid=status == "ok", fail_reason=None if status == "ok" else status + ":" + detail,
         abstain=False, fallback=status != "ok", latency_s=1,
        usage={"attempt_count": 1, "output_tokens": 5 if status == "ok" else 0},
    )
