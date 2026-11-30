"""Proposed Proton conditions must survive real candidate building and reservation."""
import time
from types import SimpleNamespace
import pytest
from trex import campaign_contract
from trex.identity import digest
from trex.proton import registry
from trex.proton.contracts import request_arms
from trex.schemas import ActionCandidate, HypothesisCard
from trex.tests.fixtures.proton_lane_failure_boundaries import registered_plan

@pytest.mark.parametrize('selected', [{}, {'combined_lambda': 0.7, 'solver_seed': 19, 'max_outputs': 9}])
def test_build_selected_conditions_matches_authority_and_reserves_actual_count(tmp_path, monkeypatch, selected):
    (controller, parent, plan) = registered_plan(tmp_path, monkeypatch)
    (view_plan,) = registry.registry_view(controller)['plans']
    parent_ref = parent['local_ref']
    params = {'center_plan_id': plan['center_plan_id'], **selected}
    hypothesis = HypothesisCard(hypothesis_id='selected_proton', tick_created=1, evidence_refs=[], intent='mechanism_test', comparison_refs=[{'ref': parent_ref, 'primary': True}], description='Test selected protonation preference', proposals=[{'method_family': family, 'config_delta': {'proton_pottsmpnn_redesign': params}.get(family, {}), 'execution_parent_ref': parent_ref} for family in ['proton_pottsmpnn_redesign']])
    row = {'ref': parent_ref, 'frozen_parent': parent['frozen_parent']}
    cap = {'executable': True, 'requires_parent_pdb': True, 'operator_id': 'proton_independent_v1', 'lane_id': 'campaign', 'runtime_bucket_id': 'proton_v6_cpu_v1', 'native_parameters': {'center_plan_id': {'enum': [plan['center_plan_id']]}, 'max_outputs': {'type': 'integer', 'minimum': 1, 'maximum': 2 ** 31}, 'solver_seed': {'type': 'integer', 'minimum': 0, 'maximum': 2 ** 31 - 1}, 'combined_lambda': {'minimum': 0.0, 'maximum': 1.0}}}
    context = {'archive_id': controller.origin, 'snapshot_id': 'fixture', 'capabilities': {'proton_pottsmpnn_redesign': cap}, 'proton_plans': [view_plan]}
    candidate = campaign_contract._build_family(hypothesis, 'proton_pottsmpnn_redesign', context, SimpleNamespace(tick_id=1), {digest(parent_ref): row}, row, parent_ref, ActionCandidate, proposal=hypothesis.proposals[0])
    expected = registry.execution_contract(controller, candidate)
    assert candidate.intent_contract['proton_execution'] == expected
    count = len(request_arms(expected['request']))
    assert count == selected.get('max_outputs', 1)
    candidate.config_delta['resource_lease'] = {'max_worker_gpu_h': 0.05, 'lease_expires_at': time.time() + 600}
    controller.reserve_candidates([candidate], request_id='selected_conditions')
    state = controller.ledger.read()
    batch = state['batches'][candidate.candidate_id]
    assert state['rounds'][batch['round_ids'][0]]['quota'] == min(16, count)

@pytest.mark.parametrize('supervisor', [False, True])
@pytest.mark.parametrize('modern', [False, True])
def test_packed_capability_retains_frozen_native_setup_and_output_default(supervisor, modern):
    from trex.decision_context import compact_capability, _core_capability, SIGN_RULES
    setup = {'profile_id': 'fixture_official', 'profile_sha256': digest('fixture'), 'native_parameters': {'block_size': 3, 'samples_per_site': 2, 'max_mutations': 0}, 'center_compositions': [['H', 'H', 'D']]}
    cap = {'executable': True, 'solver_profile_id': setup['profile_id'], 'desired_direction': 'low_pH_OFF', 'native_setup': setup, 'native_parameters': {'max_outputs': {'type': 'integer', 'minimum': 1}}, 'output_bound_semantics': {'kind': 'qualified_exact_parameter_bound', 'parameter': 'max_outputs', 'default': 2}}
    shown = _core_capability(compact_capability(cap), supervisor, modern=modern)
    for key in ('solver_profile_id', 'desired_direction', 'native_setup', 'output_bound_semantics'):
        assert shown[key] == cap[key]

@pytest.mark.parametrize('direction', ['low_pH_ON', 'low_pH_OFF'])
def test_official_configured_defaults_and_repeated_centers_reach_roles(direction):
    from trex.decision_context import compact_plan
    from trex.proton.profiles import official_profile, request_fields
    from trex.proton.contracts import select_execution
    value = official_profile(direction, native_parameters={'combined_lambda': 0.7, 'samples_per_site': 3}, center_compositions=[['H', 'H', 'D']])
    authority = select_execution({'request': request_fields(value, ['A']), 'solver_profile_id': value['profile_id']}, {})
    shown = compact_plan({'family': 'H+H+D', 'proton_execution': authority})
    assert shown['desired_direction'] == direction
    assert [row['family'] for row in shown['center_tokens']] == ['H', 'H', 'D']
    assert [row['target'] for row in shown['center_tokens']] == (['HIS-P', 'HIS-P', 'ASP-P'] if direction == 'low_pH_ON' else ['HIS-S', 'HIS-S', 'ASP-D'])
    assert len(request_arms(authority['request'])) == 3
    rebound = select_execution(authority, {'solver_seed': 19})
    assert list(request_arms(rebound['request'])) == [{'lambda': 0.7, 'solver_seed': seed} for seed in (19, 20, 21)]

@pytest.mark.parametrize('supervisor', [False, True])
@pytest.mark.parametrize('params', [{}, {'num_samples': 1}, {'num_samples': 6}])
def test_arc_runtime_settings_reach_both_core_roles(monkeypatch, supervisor, params):
    import json
    from trex.execution import campaign_runtime as runtime
    from trex.methods import resolve
    from trex.decision_context import compact_capability, _core_capability
    monkeypatch.setenv('TREX_ARCREFINE_PARAMETERS', json.dumps(params))
    method = SimpleNamespace(snapshot_entry=lambda : {'executable': True, 'requires_parent_pdb': True})
    resolved = SimpleNamespace(configured=lambda : [('arcrefine', method)])
    monkeypatch.setattr(resolve, 'resolve_campaign', lambda adapter: resolved)
    cap = runtime.capabilities(SimpleNamespace(config={'require_qualification': False}, target=SimpleNamespace(target_id='arc_fixture')))['arcrefine']
    shown = _core_capability(compact_capability(cap), supervisor, modern=True)['native_setup']
    assert shown['native_parameters'] == params
    assert shown['num_samples'] == params.get('num_samples', 4)
    assert shown['final_output_count'] == 1
    assert 'Config' in shown['defaults_owner']

def test_repeated_histidine_centers_follow_the_same_presentation_order():
    from trex.proton.contracts import his_first
    families = ['E', 'H+H+D', 'D+E', 'H']
    assert sorted(families, key=his_first) == ['H', 'H+H+D', 'E', 'D+E']

@pytest.mark.parametrize('bound', [{'kind': 'qualified_exact_parameter_bound', 'parameter': 'old_count', 'default': 1}, {'kind': 'bounded_initial_tranche', 'initial_unique_limit': 8}])
@pytest.mark.parametrize('samples', [2, 3])
def test_official_output_contract_reserves_exact_native_default_without_stale_bounds(bound, samples):
    import copy
    from trex.proton.contracts import independent_campaign_contract, select_execution
    from trex.proton.profiles import official_profile, request_fields
    from trex.methods.resolve import initial_l_quota
    profile = official_profile('low_pH_OFF', native_parameters={'samples_per_site': samples})
    source = {'native_parameters': {}, 'output_bound_semantics': bound, 'control_support': {}}
    original = copy.deepcopy(source)
    contract = independent_campaign_contract(source, profile=profile)
    authority = select_execution({'request': request_fields(profile, ['A'])}, {})
    quota = initial_l_quota(contract['output_bound_semantics'], {})
    assert quota == len(request_arms(authority['request'])) == samples
    assert contract['output_bound_semantics']['parameter'] == 'max_outputs'
    assert 'initial_unique_limit' not in contract['output_bound_semantics']
    assert source == original

@pytest.mark.parametrize('correct_digest', [False, True])
def test_optional_certification_accepts_only_the_actual_official_profile(tmp_path, correct_digest):
    import json
    from trex.af2_observation import file_sha256
    from trex.execution import campaign_runtime as runtime
    from trex.proton.adapter import backend
    from trex.proton.profiles import official_profile, profile_digest
    profile = official_profile('low_pH_OFF', native_parameters={'samples_per_site': 3})
    adapter = SimpleNamespace(target_profile={'fixture': 'target'}, evaluator={'fixture': 'evaluator'}, observation_profile='canonical_af2_binder_aligned', config={'proton': {'solver_profile': profile}})
    receipt = {'schema': 'trex.method-qualification.v1', 'method_family': 'proton_pottsmpnn_redesign', 'target_profile_sha256': digest(adapter.target_profile), 'evaluator_profile_sha256': digest(adapter.evaluator), 'solver_profile_sha256': profile_digest(profile) if correct_digest else digest('wrong_profile'), 'status': 'qualified', 'scope': 'contract_test_fixture', 'native_parameters': {}, 'output_bound_semantics': {}, 'control_support': {}}
    path = tmp_path / 'receipt.json'
    path.write_text(json.dumps(receipt))
    cap = runtime._proton_capability(adapter, {'proton_pottsmpnn_redesign': backend().capability}, {'qualification_receipt': str(path), 'qualification_sha256': file_sha256(path)})
    assert cap['executable'] is correct_digest
    if correct_digest:
        assert cap['native_setup']['profile_sha256'] == profile_digest(profile)
        assert cap['native_setup']['native_parameters']['samples_per_site'] == 3
    else:
        assert 'another solver profile' in cap['unavailable_reason']

def test_auxiliary_tau_helpers_use_resolved_profile_digest(tmp_path, monkeypatch):
    from trex.proton import calibration
    from trex.proton.profiles import official_profile, profile_digest
    from trex.execution.proton_evidence import _tau
    value = official_profile('low_pH_OFF', {'max_mutations': 0})
    config = {'observation_profile': 'canonical_af2_binder_aligned', 'proton': {'solver_profile': value}}
    calls = []

    def status(root, **kw):
        calls.append(kw)
        return {'status': 'tau_unfrozen', 'expansion_enabled': False, 'frozen': False}
    monkeypatch.setattr(calibration, 'tau_status', status)
    adapter = SimpleNamespace(config=config, observation_profile='canonical_af2_binder_aligned', archive=SimpleNamespace(root=tmp_path), evaluator={}, target_profile={}, ledger=SimpleNamespace(read=lambda : {}))
    assert _tau(adapter)['status'] == 'tau_unfrozen'
    assert len(calls) == 1
    assert all((call['solver_profile_sha256'] == profile_digest(value) for call in calls))
