"""Fixtures and helpers that ``test_candidate_decision_rank_schema.py`` shares with other test modules."""

from trex.schemas import CandidateDecision


def current(cid='C1', **changes):
    values = dict(candidate_id=cid, mode='explore', evidence_refs=['evidence'], global_rank=1, reasoning_trace='Existing pose; retention is uncertain. Compare the next sequence.')
    values.update(changes)
    return CandidateDecision(**values)
