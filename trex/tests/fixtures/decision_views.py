"""Test-only ``decision_reason``; the tests read the trace through it."""
from __future__ import annotations

from typing import Any


def decision_reason(decision: Any) -> str | None:
    """The Supervisor explanation; never execution authorization."""
    trace = (decision.get("reasoning_trace") if isinstance(decision, dict)
             else getattr(decision, "reasoning_trace", None))
    return trace if isinstance(trace, str) and trace.strip() else None
