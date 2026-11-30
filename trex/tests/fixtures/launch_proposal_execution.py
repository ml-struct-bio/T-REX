"""Fixtures and helpers that ``test_launch_proposal_execution.py`` shares with other test modules."""

from trex.schemas import CandidateDecision, SupervisorOutput
from trex.tests.fixtures.campaign_control import action


def _proposed(evidence, candidate, *, request_execution=True):
    decision = CandidateDecision(candidate_id=candidate.candidate_id, mode='explore', evidence_refs=['evidence'], global_rank=1, reasoning_trace='Measure this alternative while preserving its parent.')
    command = action(evidence, candidate)
    out = SupervisorOutput(valid=True, abstain=False,  fail_reason=None, mode_mixture={}, candidate_decisions=[decision], rationale='Test this alternative', raw_text='{}', usage={'resolved_model_status': 'verified'}, actions=[command] if request_execution else [])
    return (out, command)
