"""Scientific proposals have no age/score execution gate; history is exact."""

from trex.tests.fixtures.tranche_controller import bridge
from trex.candidate_comparisons import local_baseline_id
from dataclasses import replace
from trex import campaign_contract
from trex.identity import digest
from trex.live_tick import campaign_active_view
from trex.planner import _materialize_cards, _validate_schema
from trex.schemas import HypothesisCard, to_jsonable
from trex.tests.fixtures.campaign_control import campaign, card

def fresh(**kwargs):
    return HypothesisCard(hypothesis_id='fresh', tick_created=1, description='Explore a different native sampling configuration. The route has uncertain yield; compare completed results and GPU cost.', evidence_refs=['evidence'], proposals=[], **kwargs)

def test_new_card_has_no_expiry_or_automatic_belief_update():
    card = HypothesisCard('H1', 1, 'Existing question', [])
    assert not any((hasattr(card, key) for key in ('ttl_ticks', 'last_evaluated_tick', 'status', 'support_points', 'contradiction_points', 'assessment_history')))
    assert to_jsonable(card)['description'] == 'Existing question'

def test_bounded_recent_view_does_not_change_record_state():
    cards = [replace(fresh(), hypothesis_id=f'h{i}', tick_created=i) for i in range(12)]
    assert [h.hypothesis_id for h in campaign_active_view(cards)] == [f'h{i}' for i in range(4, 12)]
    assert all((not hasattr(h, 'status') for h in cards))

def test_fresh_structural_exploration_needs_no_invented_baseline_or_threshold(campaign):
    (_, evidence) = campaign
    value = card(evidence)
    value = {key: val for (key, val) in value.items() if key not in {'mode_affinity', 'predicted_metric_changes', 'preserve_constraints', 'recommended_action_families', 'config_delta_suggestions', 'card_profile'}}
    value.update(intent='structural_improvement', comparison_refs=[], requested_observations=[], proposals=[{'method_family': 'proteinmpnn_redesign', 'config_delta': {'num_sequences': 2}}])
    obj = {'abstain': False, 'confidence': 0.5, 'cards': [value], 'rationale': 'Explore a native method.'}
    assert _validate_schema(obj, allowed_evidence_refs={'evidence'}) == (True, '')
    hypothesis = _materialize_cards(obj, target_id=evidence.target_id, tick_id=1)[0]
    (built, rejected) = campaign_contract.build_with_rejections([hypothesis], evidence)
    assert built == [] and rejected[0].code == 'execution_parent_missing'
    context = evidence.task_context
    cap = {**context['capabilities']['proteinmpnn_redesign'], 'requires_parent_pdb': False}
    de_novo_context = {**context, 'capabilities': {'proteinmpnn_redesign': cap}}
    de_novo_context['context_sha256'] = digest({k: v for (k, v) in de_novo_context.items() if k != 'context_sha256'})
    de_novo = replace(evidence, task_context=de_novo_context)
    (built, rejected) = campaign_contract.build_with_rejections([hypothesis], de_novo)
    assert rejected == [] and len(built) == 1
    assert built[0].parent_result_id is None and local_baseline_id(built[0], archive_id=evidence.task_context['archive_id']) is None
    assert not set(to_jsonable(hypothesis)) & {'status', 'ttl_ticks', 'predicted_metric_changes'}

def test_multiple_current_comparisons_do_not_silently_choose_first(campaign):
    (_, evidence) = campaign
    original = evidence.task_context['input_rows'][0]['ref']
    second = {**original, 'local_id': 'other'}
    assert campaign_contract.primary_comparison_ref({'description': 'Compare exact measured results', 'intent': 'structural_improvement', 'comparison_refs': [{'ref': original}, {'ref': second}]}) is None
    assert campaign_contract.primary_comparison_ref({'description': 'Compare exact measured results', 'intent': 'structural_improvement', 'comparison_refs': [{'ref': original}, {'ref': second, 'primary': True}]}) == second

def test_optional_structural_observation_shape_is_still_checked(campaign):
    (_, evidence) = campaign
    value = card(evidence)
    value.update(intent='structural_improvement', requested_observations=[{'not': 'an executable observation'}])
    obj = {'abstain': False, 'confidence': 0.5, 'cards': [value], 'rationale': 'Test actual observation binding.'}
    (valid, reason) = _validate_schema(obj, allowed_evidence_refs={'evidence'})
    assert not valid and 'Unknown observation kind' in reason
