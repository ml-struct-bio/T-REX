"""Fixtures and helpers that ``test_controller_standby_launches.py`` shares with other test modules."""

from dataclasses import replace
from trex.execution import control_actions as ca
from trex.schemas import CandidateDecision, SupervisorOutput
from trex.tests.fixtures.campaign_control import action, built, launch
from trex.tests.fixtures.observations_request_lifecycle import obs


def _supervisor(proposals, decisions):
    return SupervisorOutput(True, False, None, {}, decisions, '', '', {'resolved_model_status': 'verified'}, proposals)


def _two_ranked(obs):
    (adapter, evidence) = obs
    (_, first) = built(evidence)
    extra = replace(first, candidate_id=first.candidate_id + 'extra')
    proposals = [action(evidence, first), action(evidence, extra)]
    decisions = [CandidateDecision(first.candidate_id, 'exploit', ['evidence'], 1, 'rank one'),
                 CandidateDecision(extra.candidate_id, 'explore', ['evidence'], 2, 'next free worker')]
    result = ca.apply_actions(adapter, evidence.task_context, proposals, [first], decision_id='tick:t',
                              selected_launches=[launch(first)], candidate_decisions=decisions,
                              ranked_candidate_ids=[first.candidate_id, extra.candidate_id])
    return adapter, evidence, first, extra, proposals, decisions, result
