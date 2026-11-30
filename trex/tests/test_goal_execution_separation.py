"""Regressions for target data versus campaign execution/admission contracts."""
import copy
import json
from types import SimpleNamespace

import pytest

from trex.identity import digest
from trex.execution.production import file_sha256


@pytest.mark.parametrize('protocol_id', ['mouse_af2_refold', 'mouse_af2_refold'])
def test_mouse_card_describes_actual_af2_launch(tmp_path, monkeypatch, protocol_id):
    from trex.backends.af2 import prepare_af2_refilter_launch
    from trex.execution.observation_descriptions import describe
    monkeypatch.setenv('TREX_AF2_PROTOCOL', 'af2_refold')
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', 'canonical_af2_binder_aligned')
    monkeypatch.delenv('TREX_TRANCHE_CONFIG', raising=False)
    parent = tmp_path / 'input.pdb'
    parent.write_text('END\n')
    launch = prepare_af2_refilter_launch(
        output_dir=tmp_path/'af2', parent_pdb=parent, target_chain='A', binder_chain='B',
        gpu_id='0', python=tmp_path/'bin/python', community_root=tmp_path,
        af2_data_dir=tmp_path, trex_repo_root=tmp_path, candidate_id='fixture',
        campaign_seed=42, config_delta={})
    expected = json.loads((launch.output_dir/'af2_expected_protocol.json').read_text())
    card = describe(SimpleNamespace(config={'canonical_evaluation_attempt_cap_s': 180}), protocol_id, {})
    sample = card['sample_plan']
    assert sample['models'] == expected['model_names']
    assert sample['recycles'] == expected['num_recycles']
    assert sample['seeds'] == [int(launch.argv[launch.argv.index('--seed') + 1])]


@pytest.mark.parametrize('profile', ['c3_homotrimer_geometry_rules_v1', 'structural_geometry_rules_v1'])
@pytest.mark.parametrize('condition', ['alert', 'severe_clash', 'off_site', 'missing_context'])
def test_campaign_exploratory_admission_is_not_target_specific(tmp_path, profile, condition):
    from trex.observations import geometry, protocols
    from trex.proton.geometry_admission import apply_policy
    from trex.tests.fixtures.proton_exploratory_geometry import admission, REF, EVAL
    rules = protocols.geometry_rule_profile(profile)
    flags = {'configured_cleft_engaged': True, 'trimer_overlap_totals': {
        'heavy_atom_pairs_below_2.0A': 0},
        'missing_region_min_distance_A': 25., 'full_context': {'status': 'complete'}}
    if condition == 'severe_clash':
        flags['trimer_overlap_totals']['heavy_atom_pairs_below_2.0A'] = 10
    if condition == 'off_site':
        flags['configured_cleft_engaged'] = False
    if condition == 'missing_context':
        flags['full_context']['status'] = 'unknown'
        flags['missing_region_min_distance_A'] = None
    row = {'schema': geometry.SCHEMA, 'definition_sha256': geometry.definition_sha256(rules),
           'rule_profile': {'id': rules['id'], 'sha256': digest(rules)},
           'canonical_evaluation_result_ref': REF, 'evaluator_profile_sha256': EVAL,
           'flags': {k: copy.deepcopy(flags) for k in ('frozen_design_input', 'canonical_L_prediction')}}
    path = tmp_path/'geometry.json'
    path.write_text(json.dumps(row))
    g = {'status': 'review_required', 'reason': 'bound_review_requires_review', 'reviews': [
        {'automated': True, 'status': 'review_required', 'path': str(path), 'sha256': file_sha256(path)}]}
    config = {'observation_profile': 'canonical_af2_binder_aligned',
              'proton': {'geometry_admission_policy': 'strict_exploratory_geometry_v1'}}
    out = apply_policy(admission(), g, config=config)
    assert out['status'] == 'admissible'  # Geometry diagnostics do not veto parent quality.
    assert out['geometry_evidence'] == g
    assert out['common']['geometry_status'] == 'review_required'
