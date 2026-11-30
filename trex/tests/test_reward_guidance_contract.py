"""Method reward choice remains distinct from campaign credit; no GPU/provider."""
from trex.candidate_hypotheses import candidate_intent_contracts, hypothesis_revision_index
import copy
from dataclasses import replace
from pathlib import Path
import pytest
from trex import campaign_contract
from trex.backends.complexa import build_complexa_overrides
from trex.capability_registry import builtin_capabilities
from trex.identity import digest
from trex.planner import _materialize_cards, _validate_schema
from trex.tests.fixtures.campaign_control import campaign, card
from trex.tests.fixtures.tranche_controller import bridge
WEIGHTS = dict(reward_i_pae_weight=-1.3, reward_plddt_weight=0.7, reward_min_ipae_weight=-0.4, reward_min_ipsae_weight=0.6, reward_avg_ipsae_weight=0.3, reward_max_ipsae_weight=0.2, reward_i_con_weight=-0.1, reward_i_ptm_weight=0.9)
FAMILIES = ['complexa_beam', 'complexa_best_of_n', 'complexa_fk_steering', 'complexa_mcts']

@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('goal,profile', [('target_frame_campaign', 'canonical_af2_target_aligned'), ('structural_campaign', 'canonical_af2_binder_aligned')])
def test_card_build_backend_preserves_native_reward_combination(campaign, monkeypatch, family, goal, profile):
    (_, evidence) = campaign
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', goal)
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', profile)
    monkeypatch.setenv('TREX_COMPLEXA_REWARD_CONTRACT', 'confidence_reward')
    monkeypatch.delenv('TREX_METHOD_SEARCH_PROFILE', raising=False)
    cap = builtin_capabilities()[family]
    domains = {k: {'minimum': cap.allowed_params[k][0], 'maximum': cap.allowed_params[k][1]} for k in WEIGHTS}
    context = copy.deepcopy(evidence.task_context)
    context['profile'] = goal
    context['capabilities'] = {family: dict(executable=True, requires_parent_pdb=False, operator_id=family, lane_id='generate', resource_class='medium', runtime_bucket_id='fixture', native_parameters=domains)}
    context['observation_protocols'] = {profile: {'kind': 'af2_refold', 'qualified': True}}
    context['context_sha256'] = digest({k: v for (k, v) in context.items() if k != 'context_sha256'})
    evidence = replace(evidence, task_context=context)
    proposal = card(evidence)
    proposal.update(comparison_refs=[], requested_observations=[dict(request_id='q', kind='af2_refold', protocol_id=profile, input_role='generated_descendants')], proposals=[{'method_family': family, 'config_delta': {family: dict(WEIGHTS)}.get(family, {})} for family in [family]])
    obj = dict(abstain=False, confidence=0.4, cards=[proposal], rationale='Compare search configurations by observed outcomes')
    assert _validate_schema(obj, allowed_evidence_refs={'evidence'}) == (True, '')
    hypotheses = _materialize_cards(obj, target_id=evidence.target_id, tick_id=1)
    (candidates, rejected) = campaign_contract.build_with_rejections(hypotheses, evidence)
    assert not rejected, rejected
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.config_delta == WEIGHTS
    overrides = build_complexa_overrides(family=family, candidate_id=candidate.candidate_id, config_delta=candidate.config_delta, target_id=evidence.target_id, run_name='cpu_fixture', repo=Path(__file__).resolve().parents[2], campaign_seed=0)
    for (key, value) in WEIGHTS.items():
        metric = key.removeprefix('reward_').removesuffix('_weight')
        expected = -value if metric in {'plddt', 'i_ptm'} else value
        matching = [o for o in overrides if '.reward_weights.' + metric + '=' in o]
        assert len(matching) == 1 and float(matching[0].split('=')[1]) == expected
    assert 'requested_observations' not in candidate.intent_contract
    assert candidate_intent_contracts(candidate, hypothesis_revision_index(hypotheses), archive_id=evidence.task_context['archive_id'])[0]['requested_observations'][0]['protocol_id'] == profile

@pytest.mark.parametrize('key', ['reward_actifptm_weight', 'reward_archive_diversity_weight', 'reward_python'])
def test_unimplemented_term_is_not_silently_treated_as_executable(key):
    cap = {'native_parameters': {'reward_i_ptm_weight': {'minimum': 0.0, 'maximum': 2.0}}}
    with pytest.raises(ValueError, match='Unknown native parameter'):
        campaign_contract.native_parameters(cap, {'reward_i_ptm_weight': 0.8, key: 1.0}, 'complexa_mcts')
