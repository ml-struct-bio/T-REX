"""Fixtures and helpers that ``test_proton_lane_integration.py`` shares with other test modules."""

from dataclasses import replace
from trex.identity import digest
from trex.planner import _materialize_cards, _validate_schema
from trex.proton.contracts import arm_key, paired_arms
from trex.tests.fixtures.campaign_control import card


def wp_d_group(n_arms=8):
    group = digest('render-group')
    arms = []
    for (i, arm) in enumerate(paired_arms()[:n_arms]):
        arms.append({**arm, 'comparison_group_id': group, 'design_key': arm_key(group, arm), 'native_status': 'inadmissible' if i == 7 else 'complete', 'canonical_evaluation_status': 'not_admitted' if i == 7 else 'queued', 'inadmissible_reason': 'canonical_edit_cap_exceeded' if i == 7 else None, 'canonical_edit_cap': 6, 'child_geometry': 'unresolved', 'expansion_eligibility': {'eligible': False, 'reasons': ['tau_not_frozen']}, 'debug_internal': 'dropped'})
    return {'comparison_group_id': group, 'center_plan_id': group, 'parent_ref': None, 'tau_status': {'status': 'tau_unfrozen', 'expansion_enabled': False}, 'stage': 'A', 'desired_direction': 'low_pH_OFF', 'solver_profile_id': 'proton_v6_low_pH_OFF_binder_v1', 'family': 'H', 'arms': arms, 'coverage': {'paired_canonical_evaluation_complete': False}, 'experimental_pH_selectivity': 'unmeasured', 'expansion_enabled': False, 'retention_and_Pareto_status': 'tau_unfrozen'}


def observation_card(evidence, observations):
    obj = {'abstain': False, 'confidence': 0.4, 'cards': [{**card(evidence), 'requested_observations': observations}], 'rationale': 'observe'}
    assert _validate_schema(obj, allowed_evidence_refs={'evidence'}) == (True, '')
    return _materialize_cards(obj, target_id=evidence.target_id, tick_id=1)[0]


def with_protocols(evidence, protocols):
    context = dict(evidence.task_context)
    context['observation_protocols'] = {**context['observation_protocols'], **protocols}
    context['context_sha256'] = digest({k: v for (k, v) in context.items() if k != 'context_sha256'})
    return replace(evidence, task_context=context)
