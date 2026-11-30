from __future__ import annotations

import json
from pathlib import Path

from trex.analysis import decision_trace


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_trace_matches_production_tick_ids_and_deduplicates_updates(
    tmp_path: Path,
) -> None:
    _write(tmp_path / "evidence_summaries.jsonl", [
        {"tick_id": "tick007", "target_id": "T"},
        {"tick_id": "tick008", "target_id": "T"},
    ])
    card = {
        "tick_created": 7,
        "hypothesis_id": "hyp_0007_00",
        "description": "first revision",
    }
    revised = {**card, "description": "latest revision"}
    _write(tmp_path / "hypothesis_cards.jsonl", [card, revised])
    _write(tmp_path / "launch_decisions.jsonl", [{
        "tick_id": "tick008",
        "candidate_id": "chain_only",
        "status": "launched",
    }])

    trace = decision_trace(tmp_path, limit=1)

    assert trace[0]["tick_id"] == "tick007"
    assert len(trace[0]["hypotheses"]) == 1
    assert trace[0]["hypotheses"][0]["description"] == "latest revision"


def test_trace_joins_cards_to_control_review_ticks_by_exact_tick_id(tmp_path: Path) -> None:
    """Tick ``tick012_control`` joins to round 12 (its own controller round), not to 'no trailing digits'."""
    _write(tmp_path / "evidence_summaries.jsonl", [
        {"tick_id": "tick011", "target_id": "T"},
        {"tick_id": "tick012_control", "target_id": "T"},
        {"tick_id": "tick013", "target_id": "T"},
    ])
    _write(tmp_path / "hypothesis_cards.jsonl", [
        {"tick_created": 11, "hypothesis_id": "hyp_0011_00", "description": "planning"},
        {"tick_created": 12, "hypothesis_id": "hyp_0012_00", "description": "control review"},
    ])

    trace = {row["tick_id"]: row for row in decision_trace(tmp_path, limit=10)}

    assert [card["description"] for card in trace["tick012_control"]["hypotheses"]] == ["control review"]
    assert [card["description"] for card in trace["tick011"]["hypotheses"]] == ["planning"]
    assert "tick013" not in trace  # no cards and no actions: not a decision tick
