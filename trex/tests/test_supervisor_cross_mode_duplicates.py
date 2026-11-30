"""Tests for duplicate Supervisor recommendations and small-share allocation."""

from __future__ import annotations

import pytest

from trex.supervisor import _validate_schema


def _decision(cid: str, mode: str, rank: int = 1, global_rank: int | None = None):
    return {
        "candidate_id": cid,
        "mode": mode,
        "global_rank": global_rank if global_rank is not None else rank,
        "evidence_refs": ["e1"],
        "reasoning_trace": "x: y. Expected observation: z. Reconsider if w.",
    }


def test_supervisor_rejects_same_candidate_across_modes():
    obj = {
        "abstain": False,
        "confidence": 0.7,
        "rationale": "r",
        "actions": [],
        "mode_mixture": {"exploit": 0.5, "rescue": 0.4, "explore": 0.1},
        "candidate_decisions": [
            _decision("c1", "exploit", rank=1),
            _decision("c2", "rescue", rank=1),
            _decision("c1", "explore", rank=1),  # c1 appears twice
        ],
    }
    ok, why = _validate_schema(obj, known_candidate_ids={"c1", "c2"})
    assert not ok
    assert "duplicate_candidate_across_modes" in why


def test_supervisor_accepts_unique_candidates():
    obj = {
        "abstain": False,
        "confidence": 0.7,
        "rationale": "r",
        "actions": [],
        "mode_mixture": {"exploit": 0.5, "rescue": 0.4, "explore": 0.1},
        "candidate_decisions": [
            _decision("c1", "exploit", rank=1, global_rank=1),
            _decision("c2", "rescue", rank=1, global_rank=2),
            _decision("c3", "explore", rank=1, global_rank=3),
        ],
    }
    ok, why = _validate_schema(obj, known_candidate_ids={"c1", "c2", "c3"})
    assert ok, why


def test_supervisor_same_candidate_same_mode_caught_by_rank_check():
    """Two decisions for c1 both in exploit with same rank is caught by
    the existing dup_rank check. Different ranks within same mode is
    weird but not strictly invalid (single mode, single candidate could
    appear with rank 1 then rank 2 — but the dup_rank check actually
    requires distinct ranks per mode, so duplicate candidate same mode
    with same rank also fails)."""
    obj = {
        "abstain": False,
        "confidence": 0.7,
        "rationale": "r",
        "actions": [],
        "mode_mixture": {"exploit": 1.0, "rescue": 0.0, "explore": 0.0},
        "candidate_decisions": [
            _decision("c1", "exploit", rank=1),
            _decision("c1", "exploit", rank=2),  # same mode, distinct rank
        ],
    }
    ok, why = _validate_schema(obj, known_candidate_ids={"c1"})
    # The duplicate-candidate check fires first regardless of mode/rank
    assert not ok
    assert "duplicate_candidate_across_modes" in why

    # Current common execution is controlled by candidate decisions/actions, not mode_mixture.
