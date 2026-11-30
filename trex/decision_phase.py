"""Phase of the planning decision in flight, for idle-cause accounting only.

The decision thread sets the phase; the controller loop reads it when it records
scheduler intervals, so idle time charged to ``awaiting_llm`` can be split into
preparing evidence, building the model request and waiting for the model reply.
It never changes what the decision does.
"""
from __future__ import annotations

PREPARING_EVIDENCE = "preparing_evidence"
BUILDING_REQUEST = "building_request"
AWAITING_RESPONSE = "awaiting_llm_response"
PHASES = (PREPARING_EVIDENCE, BUILDING_REQUEST, AWAITING_RESPONSE)

_current: dict[str, str | None] = {"phase": None}


def set_phase(phase: str | None) -> None:
    if phase is not None and phase not in PHASES:
        raise ValueError(f"Unknown decision phase: {phase}")
    _current["phase"] = phase


def current() -> str | None:
    return _current["phase"]
