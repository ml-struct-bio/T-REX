"""Test Planner JSON validation, raw parsing and current response contracts."""
from __future__ import annotations
from dataclasses import replace
import pytest
from trex.planner import _allowed_evidence_refs, _evidence_ref_allowed, _extract_json as _extract_planner_json, _materialize_cards, _repair_planner_schema_drift, _short_route_id, _validate_schema, build_evidence_for_prompt, evidence_tldr
from trex.supervisor import _extract_json as _extract_supervisor_json

def test_planner_allows_evidence_tldr_alias_citations():
    ev = _empty_evidence()
    allowed = _allowed_evidence_refs(ev, [])
    for ref in ('diagnostic_summary', 'mode_mixture_ranges', 'mode_mixture_ranges=low_evidence:explore', 'diagnostic_summary=min_ipae:decrease', 'min_ipae[src=complexa_beam:32]', 'min_ipae[src=complexa:8]', 'diagnostic_improvement_score=0.62', 'diagnostic_improvement_axes=design_to_target_iptm', 'negative_evidence', 'negative_evidence=zero_su_route', 'top_diagnostic_blocker=min_ipae', 'top_bin_share(live,all)=0.73', 'strict_su_top_bin_share(live,winners)=0.50', 'strict_su_top_bin_share(live,strict_records)=0.50', 'objective_summary.live_su_tm06=4', 'diversity_summary.recent_strict_records_live_su_bin_share=0.75', 'dry_since_last_SU=6worker-GPUh', 'SU/GPUh_recent=0.12', 'remediation_outcomes', 'remediation_outcomes=near_miss_rescue', 'diagnosis_outcomes::binder_scRMSD', 'hyp_cross_family_escape'):
        assert _evidence_ref_allowed(ref, allowed), ref
    concrete = allowed | {'abcdef1234567890', 'route::abc123'}
    assert _evidence_ref_allowed('result_id:abcdef1234567890', concrete)
    assert _evidence_ref_allowed('result::abcdef1234567890', concrete)
    assert _evidence_ref_allowed('route::abc123', concrete)
    assert not _evidence_ref_allowed('result_id:hallucinated', allowed)
    assert not _evidence_ref_allowed('result_fake', allowed)
    assert not _evidence_ref_allowed('route::fake', allowed)
from trex.schemas import EvidenceSummary

from trex.tests.fixtures.planner_parsing import _valid_card, _empty_evidence  # noqa: F401


def test_validate_minimal_valid_object():
    obj = {'abstain': False, 'rationale': 'x', 'cards': [_valid_card()]}
    (ok, why) = _validate_schema(obj)
    assert ok, why

def test_json_extractors_ignore_braces_inside_strings():
    planner_raw = 'Planner output follows.```json\n{"abstain": false, "confidence": 0.7, "rationale": "brace text {not a boundary}", "cards": [{"claim": "keep {literal}", "mode_affinity": {"exploit": 1, "rescue": 0, "explore": 0}, "evidence_refs": ["e1"], "predicted_metric_changes": [{"axis": "pLDDT", "direction": "increase", "min_relative_deficit_reduction": 0.1}], "preserve_constraints": [], "recommended_action_families": ["complexa_beam"]}]}\n```'
    obj = _extract_planner_json(planner_raw)
    assert obj is not None
    assert obj['cards'][0]['claim'] == 'keep {literal}'
    supervisor_raw = '```json\n{"confidence": 0.8, "mode_mixture": {"exploit": 0.7, "rescue": 0.2, "explore": 0.1}, "ranking": [{"candidate_id": "c1", "mode": "exploit", "resource_class": "low", "score": 1.0, "rationale": "uses {brace} safely"}], "rationale": "ok"}\n```'
    sup = _extract_supervisor_json(supervisor_raw)
    assert sup is not None
    assert sup['ranking'][0]['rationale'] == 'uses {brace} safely'

def test_validate_rejects_missing_authored_top_level_fields():
    """Responses explicitly author their required choices; nothing is coerced."""
    for missing in ('abstain', 'rationale'):
        obj = {'abstain': False, 'rationale': 'x', 'cards': [_valid_card()]}
        del obj[missing]
        (ok, why) = _validate_schema(obj)
        assert ok is (missing == 'rationale')
        if missing in {'abstain'}:
            assert f'missing_top:{missing}' in why
        assert missing not in obj

def test_validate_missing_cards_fails():
    """`cards` is the only field with no default; missing → fail-fast."""
    obj = {'abstain': False, 'rationale': 'x'}
    (ok, why) = _validate_schema(obj)
    assert not ok
    assert 'missing_top:cards' in why


def test_validate_post_mcr_no_required_field():
    """Deprecated optional fields are not required."""
    obj = {'abstain': False, 'rationale': 'x', 'cards': [_valid_card()]}
    (ok, why) = _validate_schema(obj)
    assert ok, why
    obj_with_mcr = dict(obj, missing_candidate_requests=[{'x': 1}])
    (ok2, why2) = _validate_schema(obj_with_mcr)
    assert ok2, why2

def test_validate_card_evidence_refs_empty_fails():
    obj = {'abstain': False, 'rationale': 'x', 'cards': [{**_valid_card(), 'evidence_refs': []}]}
    (ok, why) = _validate_schema(obj)
    assert not ok
    assert 'evidence_refs_empty' in why

def test_repair_schema_drift_preserves_safe_planner_card():
    card = _valid_card()
    card['mode_affinity'] = {'exploit': 0.8}
    card['evidence_refs'] = ['made_up_result', 'evidence']
    card['predicted_metric_changes'] = [{'axis': 'ipae', 'direction': 'decrease'}]
    obj = {'abstain': False, 'rationale': 'x', 'cards': [card]}
    (ok, why) = _validate_schema(obj, allowed_evidence_refs={'evidence'})
    assert not ok
    (repaired, repairs) = _repair_planner_schema_drift(obj, allowed_evidence_refs={'evidence'})
    (ok2, why2) = _validate_schema(repaired, allowed_evidence_refs={'evidence'})
    assert not ok2
    assert repaired == obj and repairs == []
    assert repaired['cards'][0]['mode_affinity'] == {'exploit': 0.8}
    assert repaired['cards'][0]['evidence_refs'] == ['made_up_result', 'evidence']
    assert repaired['cards'][0]['predicted_metric_changes'] == [{'axis': 'ipae', 'direction': 'decrease'}]


def test_evidence_tldr_includes_current_healthy_route_value_before_stale_collapse(monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")  # Explicit existing library projection; no campaign execution.
    from trex.schemas import RouteValueSummary
    ev = _empty_evidence()
    ev.route_values.extend([RouteValueSummary(strategy_key='route::complexa_fk_steering:stale:default', scope='route', family='complexa_fk_steering', root_family='complexa_fk_steering', action_family='complexa_fk_steering', scoring_family=None, operator_id='op', config_signature='default', route_gpu_h=10.0, new_su=20, record_recent_new_su=0, new_su_recent_gpu=0, new_su_per_route_gpu_h=10.0, gpu_recent_route_gpu_h=3.0, gpu_recent_new_su_per_route_gpu_h=0.0, status='collapse_risk', marginal_status='dry_duplicate'), RouteValueSummary(strategy_key='route::complexa_beam:fresh:default', scope='route', family='complexa_beam', root_family='complexa_beam', action_family='complexa_beam', scoring_family=None, operator_id='op', config_signature='default', route_gpu_h=1.0, new_su=2, record_recent_new_su=1, new_su_recent_gpu=1, new_su_per_route_gpu_h=2.0, gpu_recent_route_gpu_h=0.5, gpu_recent_new_su_per_route_gpu_h=2.0, status='healthy', marginal_status='productive')])
    tl = evidence_tldr(ev)
    assert 'ROUTE VALUE / COST-NORMALIZED FEEDBACK' in tl
    assert tl.index('healthy/productive:route::complexa_beam') < tl.index('collapse_risk/dry_duplicate:route::complexa_fk_steering')
    assert 'SU=2(+1)' in tl
    assert 'collapse_risk/dry_duplicate:route::complexa_fk_steering' in tl
    assert 'rate=10' not in tl

def test_evidence_ref_validator_accepts_compact_namespace_refs():
    allowed = {'route_values', 'selector_context', 'family_route_accounting', 'state_label'}
    assert _evidence_ref_allowed('route_values::complexa_mcts', allowed)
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
    assert _evidence_ref_allowed('design_examples::7f9868d3351b1952', allowed)
    assert _evidence_ref_allowed('design_examples:a955dda2185c4f63', allowed)

def test_evidence_ref_validator_accepts_scalar_value_refs():
    allowed = {'top_bin_share', 'strict_su_top_bin_share', 'run_SU', 'route_values', 'route_replay', 'route_value_replay'}
    assert _evidence_ref_allowed('top_bin_share=0.73', allowed)
    assert _evidence_ref_allowed('strict_su_top_bin_share=0.50', allowed)
    assert _evidence_ref_allowed('run_SU=0', allowed)
    assert _evidence_ref_allowed('route_replay_tick017_00_complexa_fk_steering', allowed)
    assert _evidence_ref_allowed('route_value_replay', allowed)

def test_allowed_refs_include_compact_route_ids_and_tick_aliases():
    ev = replace(_empty_evidence(), tick_id='tick004')
    strategy_key = 'route::complexa_beam:complexa_beam_default:beam_width=8#abcdef'
    parent_key = 'route::complexa_beam:complexa_beam_default:beam_width=4#123456'
    ev.route_values.append({'scope': 'route', 'strategy_key': strategy_key, 'parent_strategy_key': parent_key, 'evidence_refs': ['rid_parent', 'rid_child']})
    ev.route_values[-1]['feedback'] = {'selection_order': 0, 'representative_failure_ids': ['rid_fail'], 'representative_near_miss_ids': ['rid_near']}
    allowed = _allowed_evidence_refs(ev, [])
    assert 'tick_tick004' in allowed
    assert strategy_key in allowed
    assert parent_key in allowed
    assert _short_route_id(strategy_key) in allowed
    assert _short_route_id(parent_key) in allowed
    assert 'route::abcdef' in allowed
    assert 'route::123456' in allowed
    assert 'rid_child' in allowed
    assert 'rid_fail' in allowed

def test_available_family_advice_does_not_rewrite_authored_proposals():
    """A card recommending only unavailable families is dropped (recovers the
    hypothesis slot); a mixed card is trimmed to the available subset; an
    all-available card is unchanged."""
    from trex.planner import _filter_cards_to_available
    good = _valid_card()
    good['proposals'] = [{'method_family': 'complexa_beam', 'config_delta': {}}]
    mixed = _valid_card()
    mixed['proposals'] = [{'method_family': family, 'config_delta': {}} for family in ['complexa_mcts', 'boltzgen']]
    bad = _valid_card()
    bad['proposals'] = [{'method_family': 'boltzgen', 'config_delta': {}}]
    cards = _materialize_cards({'cards': [good, mixed, bad]}, target_id='t', tick_id=1)
    out = _filter_cards_to_available(cards, {'complexa_beam', 'complexa_mcts'})
    assert out == cards
    assert [[p['method_family'] for p in c.proposals] for c in out] == [['complexa_beam'], ['complexa_mcts', 'boltzgen'], ['boltzgen']]

def test_filter_cards_to_available_noop_when_empty_or_all_available():
    from trex.planner import _filter_cards_to_available
    c = _valid_card()
    c['proposals'] = [{'method_family': 'complexa_beam', 'config_delta': {}}]
    cards = _materialize_cards({'cards': [c]}, target_id='t', tick_id=1)
    assert _filter_cards_to_available(cards, set()) == cards
    assert len(_filter_cards_to_available(cards, {'complexa_beam'})) == 1
