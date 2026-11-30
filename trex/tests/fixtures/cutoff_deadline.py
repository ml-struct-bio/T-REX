"""Test-only ``bind_deadline``: records an allocation deadline in the ledger so the cutoff
tests can exercise close/restart."""
from __future__ import annotations

import math


def bind_deadline(ledger, deadline):
    """Resume may shorten an allocation, never reset its original end."""
    if not math.isfinite(deadline) or deadline <= 0:
        raise ValueError("Invalid allocation deadline")
    def bind(state):
        if state.get("allocation_closed_at") is not None:
            raise ValueError("This campaign allocation is closed; no new GPU work is authorized")
        state["allocation_deadline_epoch"] = min(deadline, state.get("allocation_deadline_epoch", deadline))
        return state["allocation_deadline_epoch"]
    return ledger._mutate("allocation_deadline", {"deadline": deadline}, bind)
