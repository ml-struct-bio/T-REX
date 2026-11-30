"""Method/config/parent alternatives preserve existing execution and baseline contracts."""

from trex.tests.fixtures.campaign_control import bridge
from trex.candidate_comparisons import local_baseline_id
from copy import deepcopy
from dataclasses import fields, replace
import pytest
from trex import campaign_contract, planner
from trex.identity import digest
from trex.prompt_resources import text
from trex.record_reconstruction import _reconstruct
from trex.schemas import HypothesisCard, ResultRecord, to_jsonable
from trex.tests.fixtures.campaign_control import campaign, card
OLD_CHOICES = {'recommended_action_families', 'config_delta_suggestions', 'execution_parent_ref', 'no_comparison_reason'}

def current(evidence, proposals=None):
    value = deepcopy(card(evidence))
    if proposals is not None:
        value['proposals'] = deepcopy(proposals)
    return value


def obj(value):
    return {'abstain': False, 'confidence': 0.5, 'cards': [value], 'rationale': 'Compare alternative settings using the measured evidence'}

def materialize(evidence, value):
    assert planner._validate_schema(obj(value), allowed_evidence_refs={'evidence'}) == (True, '')
    return planner._materialize_cards(obj(value), target_id=evidence.target_id, tick_id=1)[0]

def generator_capability(evidence):
    context = deepcopy(evidence.task_context)
    context['capabilities']['rfd4_proteina'] = {'executable': True, 'requires_parent_pdb': False, 'operator_id': 'rfd4_proteina_default', 'lane_id': 'denovo', 'resource_class': 'low', 'runtime_bucket_id': 'fixture', 'native_parameters': {'num_samples': {'type': 'integer', 'minimum': 1, 'maximum': 64}}, 'output_bound_semantics': {'kind': 'qualified_exact_parameter_bound', 'parameter': 'num_samples', 'default': 8}}
    context['context_sha256'] = digest({k: v for (k, v) in context.items() if k != 'context_sha256'})
    return replace(evidence, task_context=context)

def test_two_settings_of_one_family_build_distinct_candidates(campaign):
    (_, evidence) = campaign
    value = current(evidence, [{'method_family': 'proteinmpnn_redesign', 'config_delta': {'num_sequences': 2}}, {'method_family': 'proteinmpnn_redesign', 'config_delta': {'num_sequences': 7}}])
    hypothesis = materialize(evidence, value)
    (built, rejected) = campaign_contract.build_with_rejections([hypothesis], evidence)
    assert len(fields(HypothesisCard)) == 8
    assert not OLD_CHOICES & to_jsonable(hypothesis).keys()
    assert not rejected
    assert [c.config_delta['num_sequences'] for c in built] == [2, 7]
    assert len({c.candidate_id for c in built}) == 2
    assert all(('proposals' not in c.intent_contract for c in built))

def test_parent_is_bound_to_only_its_redesign_alternative(campaign):
    (_, evidence) = campaign
    evidence = generator_capability(evidence)
    parent = evidence.task_context['input_rows'][0]['ref']
    value = current(evidence, [{'method_family': 'rfd4_proteina', 'config_delta': {'num_samples': 2}}, {'method_family': 'proteinmpnn_redesign', 'config_delta': {'num_sequences': 2}, 'execution_parent_ref': parent}])
    hypothesis = materialize(evidence, value)
    (built, rejected) = campaign_contract.build_with_rejections([hypothesis], evidence)
    assert not rejected and len(built) == 2
    by_family = {c.method_family: c for c in built}
    assert by_family['rfd4_proteina'].parent_result_id is None
    assert by_family['rfd4_proteina'].intent_contract['execution_parent_ref'] is None
    assert by_family['proteinmpnn_redesign'].intent_contract['execution_parent_ref'] == parent

def test_parent_and_measurement_baseline_remain_independent_per_proposal(campaign):
    (adapter, evidence) = campaign
    original = next(adapter.archive.iter_records(ResultRecord))
    adapter.archive.append(replace(original, result_id='alternate_parent'))
    from trex.execution import campaign_runtime
    evidence = replace(evidence, task_context=campaign_runtime.project(adapter, evidence))
    refs = {row['ref']['local_id']: row['ref'] for row in evidence.task_context['input_rows']}
    baseline = refs[original.result_id]
    value = current(evidence, [{'method_family': 'proteinmpnn_redesign', 'config_delta': {'num_sequences': 2}, 'execution_parent_ref': refs['alternate_parent']}])
    value['comparison_refs'] = [{'ref':baseline}]
    hypothesis = materialize(evidence, value)
    candidate = campaign_contract.build_candidates([hypothesis], evidence)[0]
    assert candidate.parent_result_id == 'alternate_parent'
    assert local_baseline_id(candidate, archive_id=evidence.task_context['archive_id']) == original.result_id
    assert candidate.intent_contract['execution_parent_ref'] == refs['alternate_parent']

def test_invalid_native_alternative_preserves_valid_sibling_and_exact_failure(campaign):
    (_, evidence) = campaign
    invalid = {'method_family': 'proteinmpnn_redesign', 'config_delta': {'num_sequences': 0}}
    value = current(evidence, [invalid, {'method_family': 'proteinmpnn_redesign', 'config_delta': {'num_sequences': 7}}])
    hypothesis = materialize(evidence, value)
    (built, rejected) = campaign_contract.build_with_rejections([hypothesis], evidence)
    assert len(built) == len(rejected) == 1
    assert built[0].config_delta['num_sequences'] == 7
    assert rejected[0].code == 'native_parameter_invalid'
    assert rejected[0].details['proposal'] == invalid

def test_equivalent_alternatives_are_one_candidate_without_new_ids(campaign):
    (_, evidence) = campaign
    proposal = {'method_family': 'proteinmpnn_redesign', 'config_delta': {'num_sequences': 2}}
    hypothesis = materialize(evidence, current(evidence, [proposal, deepcopy(proposal)]))
    (built, rejected) = campaign_contract.build_with_rejections([hypothesis], evidence)
    assert len(built) == 1 and (not rejected)
    single = materialize(evidence, current(evidence, [proposal]))
    assert campaign_contract.build_candidates([single], evidence)[0].candidate_id == built[0].candidate_id

def test_existing_result_observation_needs_no_method_proposal(campaign):
    (_, evidence) = campaign
    value = current(evidence, [])
    value['requested_observations'][0].pop('input_role')
    value['requested_observations'][0]['input_ref'] = value['comparison_refs'][0]['ref']
    hypothesis = materialize(evidence, value)
    assert campaign_contract.build_candidates([hypothesis], evidence) == []
    assert campaign_contract.observation_proposals([hypothesis], evidence.task_context)

def test_no_baseline_explanation_has_one_owner_in_description(campaign):
    (_, evidence) = campaign
    evidence = generator_capability(evidence)
    value = current(evidence, [{'method_family': 'rfd4_proteina', 'config_delta': {'num_samples': 2}}])
    value['comparison_refs'] = []
    value['description'] = 'Explore a declared de novo setting because no measured candidate exists yet.'
    hypothesis = materialize(evidence, value)
    assert 'no_comparison_reason' not in to_jsonable(hypothesis)
    assert campaign_contract.build_candidates([hypothesis], evidence)

@pytest.mark.parametrize('proposal', [None, {}, {'method_family': []}, {'method_family': 'proteinmpnn_redesign', 'config_delta': []}, {'method_family': 'proteinmpnn_redesign', 'execution_parent_ref': {'archive_id': 'x', 'kind': 'evidence', 'local_id': 'x', 'row_sha256': 'a' * 64}}, {'method_family': 'proteinmpnn_redesign', 'proposal_id': 'invented'}])
def test_malformed_proposal_cannot_hide_an_execution_choice(campaign, proposal):
    (_, evidence) = campaign
    (valid, reason) = planner._validate_schema(obj(current(evidence, [proposal])), allowed_evidence_refs={'evidence'})
    assert not valid and reason

def test_current_record_roundtrip_keeps_config_parent_and_candidate_identity(campaign):
    _, evidence = campaign
    parent = evidence.task_context['input_rows'][0]['ref']
    value = current(evidence, [{'method_family':'proteinmpnn_redesign',
        'config_delta':{'num_sequences':7}, 'execution_parent_ref':parent}])
    original = materialize(evidence,value)
    restored = _reconstruct(HypothesisCard,to_jsonable(original))
    assert restored == original
    candidates = [campaign_contract.build_candidates([row],evidence)[0] for row in (original,restored)]
    assert to_jsonable(candidates[0]) == to_jsonable(candidates[1])
    assert candidates[0].parent_result_id == parent['local_id']


def test_new_and_old_proposal_owners_cannot_conflict(campaign):
    (_, evidence) = campaign
    value = current(evidence)
    value['config_delta_suggestions'] = {'proteinmpnn_redesign': {'num_sequences': 99}}
    (valid, reason) = planner._validate_schema(obj(value), allowed_evidence_refs={'evidence'})
    assert not valid and reason

@pytest.mark.parametrize('key', ['campaign_contract.PLANNER_RULES', 'campaign_contract.PLANNER_OUTPUT_TEMPLATE'])
def test_current_prompt_has_proposals_and_no_global_choice_duplication(key):
    prompt = text(key)
    assert 'proposals' in prompt and 'config_delta' in prompt and ('execution_parent_ref' in prompt)
    assert all((name not in prompt for name in ('recommended_action_families', 'config_delta_suggestions', 'no_comparison_reason')))

def test_invalid_comparison_guidance_uses_current_explanation_owner(campaign):
    (_, evidence) = campaign
    value = current(evidence)
    value['comparison_refs'] = [{'ref':evidence.task_context['summary_ref']}]
    hypothesis = materialize(evidence, value)
    (built, rejected) = campaign_contract.build_with_rejections([hypothesis], evidence)
    assert not built and len(rejected) == 1
    assert 'description' in rejected[0].reason
    assert 'no_comparison_reason' not in rejected[0].reason
