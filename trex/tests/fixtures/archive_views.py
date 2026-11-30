"""Test-side archive helpers that ``trex.archive.Archive`` does not provide.

``active_hypotheses`` is the reference view of active hypotheses that the tests compare
against. ``append_all`` appends several records in order.
"""
from __future__ import annotations

from trex.schemas import HypothesisCard


def append_all(archive, records) -> None:
    for record in records:
        archive.append(record)


def active_hypotheses(archive, *, target_id: str | None = None, limit: int | None = 8) -> list[HypothesisCard]:
    """Recent proposals, latest revision per ID, newest first; the append-only stream is unchanged."""
    latest: dict[str, tuple[int, HypothesisCard]] = {}
    for index, hypothesis in enumerate(archive.iter_records(HypothesisCard)):
        if target_id and not archive.hypothesis_matches_target(hypothesis, target_id):
            continue
        latest[hypothesis.hypothesis_id] = (index, hypothesis)
    rows = sorted(latest.values(), key=lambda item: (item[0], item[1].tick_created), reverse=True)
    out = [hypothesis for _, hypothesis in rows]
    return out if limit is None else out[:limit]
