"""Test rejection and one-shot retry of Supervisor candidates assigned to multiple modes."""
from __future__ import annotations
from trex.schemas import ActionCandidate
import json
import pytest
from dataclasses import replace
from unittest.mock import MagicMock, patch
from trex.supervisor import supervisor_system_prompt, SupervisorCallConfig, _allowed_evidence_refs, _evidence_ref_allowed, _materialize_decisions, _validate_schema, build_user_prompt, call_supervisor
from trex.planner import _short_route_id
from trex.schemas import ActionCandidate, HypothesisCard
from trex.tests.fixtures.campaign_evidence import case_stalled



def test_supervisor_evidence_ref_accepts_compact_namespace_refs():
    allowed = {'route_values', 'selector_context', 'family_route_accounting', 'state_label'}
    assert _evidence_ref_allowed('route_values::complexa_mcts', allowed)
    assert not _evidence_ref_allowed('route::93113c943', allowed)
    assert _evidence_ref_allowed('route::93113c943', allowed | {'route::93113c943'})
    assert _evidence_ref_allowed('selector_context.cost_admission', allowed)
    assert _evidence_ref_allowed('family_route_accounting::complexa_beam', allowed)
    assert _evidence_ref_allowed('state=stalled', allowed)
    assert _evidence_ref_allowed('warmstart', allowed)
    assert _evidence_ref_allowed('EvidenceSummary', allowed)
    assert _evidence_ref_allowed('hypotheses.hyp_0010_00', allowed)
    assert _evidence_ref_allowed('hypothesis_ids.hyp_0010_00', allowed)
    assert _evidence_ref_allowed('cross_family_escape', allowed)
    assert not _evidence_ref_allowed('recent_critic_flags_last_tick', allowed)
    assert _evidence_ref_allowed('mode_mixture_ranges', allowed)
    assert not _evidence_ref_allowed('exemplar::7f9868d3351b1952', allowed)
    assert not _evidence_ref_allowed('example:a955dda2185c4f63', allowed)

def test_supervisor_allows_evidence_tldr_alias_citations():
    (h, c) = _hyp_and_cand('cand_abc')
    (_, ev) = case_stalled()
    allowed = _allowed_evidence_refs(ev, [h], [c])
    for ref in ('diagnostic_summary', 'mode_mixture_ranges', 'mode_mixture_ranges=low_evidence:explore', 'diagnostic_summary=min_ipae:decrease', 'min_ipae[src=complexa_beam:32]', 'min_ipae[src=complexa:8]', 'diagnostic_improvement_score=0.62', 'diagnostic_improvement_axes=design_to_target_iptm', 'negative_evidence', 'negative_evidence=zero_su_route', 'top_diagnostic_blocker=min_ipae', 'top_bin_share(live,all)=0.73', 'strict_su_top_bin_share(live,winners)=0.50', 'dry_since_last_SU=6worker-GPUh', 'SU/GPUh_recent=0.12', 'remediation_outcomes', 'remediation_outcomes=near_miss_rescue', 'diagnostic_i4_mcts', 'diagnostic_i4_mcts=plddt_i_pae_seed', 'cross_family_escape=needed', 'hypothesis_ids.hyp_0020_00'):
        assert _evidence_ref_allowed(ref, allowed), ref
    concrete = allowed | {'abcdef1234567890', 'route::abc123'}
    assert _evidence_ref_allowed('result_id:abcdef1234567890', concrete)
    assert _evidence_ref_allowed('result::abcdef1234567890', concrete)
    assert _evidence_ref_allowed('route::abc123', concrete)
    assert not _evidence_ref_allowed('result_id:hallucinated', allowed)
    assert not _evidence_ref_allowed('result_fake', allowed)
    assert not _evidence_ref_allowed('route::fake', allowed)

def test_supervisor_evidence_ref_accepts_scalar_values_and_candidate_ids():
    (h, c) = _hyp_and_cand('cand_abc')
    (_, ev) = case_stalled()
    allowed = _allowed_evidence_refs(ev, [h], [c])
    assert 'cand_abc' in allowed
    assert _evidence_ref_allowed('cand_abc', allowed)
    assert _evidence_ref_allowed('top_bin_share=0.73', allowed)
    assert _evidence_ref_allowed('run_SU=0', allowed)
    assert _evidence_ref_allowed('route_replay_tick017_00_complexa_fk_steering', allowed)
    assert _evidence_ref_allowed('route_value_replay', allowed)

def test_supervisor_allowed_refs_include_exact_candidate_hypothesis_ids():
    from trex.candidate_hypotheses import hypothesis_ref
    h,c0=_hyp_and_cand('cand_abc')
    extra=replace(h,hypothesis_id='diagnostic_i4_mcts')
    c=replace(c0,hypothesis_refs=[hypothesis_ref(row,archive_id='11111111-1111-4111-8111-111111111111') for row in [extra,h]])
    _,ev=case_stalled()
    allowed=_allowed_evidence_refs(ev,[h],[c])
    assert _evidence_ref_allowed('diagnostic_i4_mcts',allowed)
    assert _evidence_ref_allowed(h.hypothesis_id,allowed)

def test_supervisor_allowed_refs_include_compact_route_ids_and_tick_aliases():
    (h, c) = _hyp_and_cand('c1')
    (_, ev0) = case_stalled()
    ev = replace(ev0, tick_id='tick004')
    strategy_key = 'route::complexa_fk_steering:complexa_fk_steering_default:temperature=0.1#abcdef'
    ev.route_values.append({'scope': 'route', 'strategy_key': strategy_key, 'evidence_refs': ['rid_route']})
    allowed = _allowed_evidence_refs(ev, [h], [c])
    assert 'tick_tick004' in allowed
    assert strategy_key in allowed
    assert _short_route_id(strategy_key) in allowed
    assert 'route::abcdef' in allowed
    assert 'rid_route' in allowed
    obj = {'abstain': False, 'confidence': 0.7, 'rationale': 'r', 'mode_mixture': {'exploit': 0.5, 'rescue': 0.2, 'explore': 0.3}, 'candidate_decisions': [{**_dec('c1', 'exploit', 1), 'evidence_refs': [_short_route_id(strategy_key), 'tick_tick004']}], 'actions': []}
    (ok, why) = _validate_schema(obj, known_candidate_ids={'c1'}, allowed_evidence_refs=allowed)
    assert ok, why

from trex.tests.fixtures.supervisor_duplicate_priority import (  # noqa: F401
    _dec,
    _fake_response,
    _hyp_and_cand,
)


def test_supervisor_system_prompt_forbids_duplicate_mode():
    """The prompt must explicitly state the duplicate-mode constraint
    so the LLM has it in-context."""
    prompt = supervisor_system_prompt()
    assert 'unique contiguous global_rank' in prompt
    assert 'candidate_id' in prompt and 'exploit/rescue/explore' in prompt
    duplicate = {'actions': [], 'abstain': False, 'candidate_decisions': [
        _dec('same-candidate', 'exploit', 1), _dec('same-candidate', 'rescue', 2)]}
    ok, why = _validate_schema(duplicate, {'same-candidate'})
    assert not ok and 'duplicate_candidate_across_modes' in why



def test_supervisor_requires_unique_contiguous_global_launch_order():
    base = {'abstain': False, 'confidence': 0.7, 'rationale': 'r', 'mode_mixture': {'exploit': 0.5, 'rescue': 0.3, 'explore': 0.2}, 'candidate_decisions': [{**_dec('c1', 'exploit', 1), 'global_rank': 1}, {**_dec('c2', 'rescue', 1), 'global_rank': 2}], 'actions': []}
    (ok, why) = _validate_schema(base, known_candidate_ids={'c1', 'c2'})
    assert ok, why
    duplicate = {**base, 'candidate_decisions': [{**_dec('c1', 'exploit', 1), 'global_rank': 1}, {**_dec('c2', 'rescue', 1), 'global_rank': 1}]}
    (ok, why) = _validate_schema(duplicate, known_candidate_ids={'c1', 'c2'})
    assert not ok and why == 'dup_global_rank'
    gap = {**base, 'candidate_decisions': [{**_dec('c1', 'exploit', 1), 'global_rank': 1}, {**_dec('c2', 'rescue', 1), 'global_rank': 3}]}
    (ok, why) = _validate_schema(gap, known_candidate_ids={'c1', 'c2'})
    assert not ok and why == 'noncontiguous_global_rank'


def test_supervisor_accepts_joined_route_value_citations():
    (h, c) = _hyp_and_cand('candidate_a', fam='complexa_beam')
    (_, ev) = case_stalled()
    allowed = _allowed_evidence_refs(ev, [h], [c])
    assert _evidence_ref_allowed('matched_exact_route_value', allowed)
    assert _evidence_ref_allowed('matched_exact_route_value.strict_quality_p25', allowed)
    obj = {'abstain': False, 'confidence': 0.7, 'rationale': 'r', 'mode_mixture': {'exploit': 1.0, 'rescue': 0.0, 'explore': 0.0}, 'candidate_decisions': [{**_dec('candidate_a', 'exploit', 1), 'evidence_refs': ['matched_exact_route_value']}], 'actions': []}
    (ok, why) = _validate_schema(obj, known_candidate_ids={'candidate_a'}, allowed_evidence_refs=allowed)
    assert ok, why


def test_supervisor_system_prompt_requests_reasoning_trace():
    assert 'reasoning_trace' in supervisor_system_prompt()
    assert 'expected' in supervisor_system_prompt().lower()

def test_validator_requires_explicit_reasoning_without_inventing_prose():
    decision=_dec('c1','exploit',1);decision.pop('reasoning_trace')
    obj={'actions':[],'abstain':False,'candidate_decisions':[decision]}
    before=json.loads(json.dumps(obj))
    ok,why=_validate_schema(obj,{'c1'})
    assert not ok and 'explicit_reasoning_trace_required' in why
    assert obj==before

@pytest.mark.parametrize('value',['','   ',None,{'observed_signal':'measured'}])
def test_validator_rejects_missing_blank_or_structured_reasoning(value):
    obj={'actions':[],'abstain':False,'candidate_decisions':[{**_dec('c1','exploit'),'reasoning_trace':value}]}
    ok,why=_validate_schema(obj,{'c1'})
    assert not ok and 'explicit_reasoning_trace_required' in why

def test_validator_reports_empty_evidence_refs_before_trace_repair():
    obj = {'abstain': False, 'confidence': 0.7, 'rationale': 'r', 'mode_mixture': {'exploit': 1.0, 'rescue': 0.0, 'explore': 0.0}, 'candidate_decisions': [{**_dec('c1', 'exploit', 1), 'evidence_refs': []}], 'actions': []}
    (ok, why) = _validate_schema(obj, known_candidate_ids={'c1'})
    assert not ok
    assert 'evidence_refs_empty' in why













def test_validator_rejects_duplicate_across_modes():
    obj = {'abstain': False, 'confidence': 0.7, 'rationale': 'r', 'mode_mixture': {'exploit': 0.5, 'rescue': 0.4, 'explore': 0.1}, 'candidate_decisions': [_dec('c1', 'exploit', 1), _dec('c2', 'rescue', 1), _dec('c1', 'explore', 1)], 'actions': []}
    (ok, why) = _validate_schema(obj, known_candidate_ids={'c1', 'c2'})
    assert not ok
    assert 'duplicate_candidate_across_modes' in why

def test_materialize_decisions_preserves_the_single_authored_reasoning_string():
    trace='A measured iPAE near miss motivates this candidate; its next canonical result tests the expected improvement.'
    obj={'candidate_decisions':[{**_dec('c1','rescue'),'reasoning_trace':trace}]}
    [decision]=_materialize_decisions(obj)
    assert decision.reasoning_trace==trace

