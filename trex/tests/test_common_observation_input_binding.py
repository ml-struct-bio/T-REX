"""CPU qualification input binding, not new model/native scientific evidence."""
import copy
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex import campaign_entry as ce
from trex.af2_observation import file_sha256
from trex.campaign import target_assets as assets
from trex.identity import digest
from trex.observations import protocols
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa:F401

from trex.tests.fixtures.common_observation_input_binding import (  # noqa: F401
    PIDS,
    EVALUATOR,
    setup,
    write,
    bind,
)


def test_common_binding_keeps_original_and_exact_runtime_verifier(target_campaign, tmp_path):
    definition, profile, registry, original, path = setup(target_campaign(), tmp_path)
    before = path.read_bytes()
    saved_registry = copy.deepcopy(registry)
    bound, files = bind(definition, profile, registry, tmp_path / 'run')
    entry = bound['observations'][PIDS[0]]
    adapter = SimpleNamespace(target_profile=profile, evaluator=EVALUATOR)
    receipt = protocols.verify_qualification(adapter, PIDS[0], {
        'qualification_receipt': entry['path'], 'qualification_sha256': entry['sha256']})
    assert path.read_bytes() == before and registry == saved_registry
    assert receipt['target_profile_sha256'] == digest(profile)
    assert receipt['source_files'] == original['source_files']
    assert receipt['evidence'] == original['evidence'] and receipt['status'] == original['status']
    provenance = receipt['qualification_input_binding']
    assert provenance['tested_target_profile_sha256'] == original['target_profile_sha256']
    assert provenance['original_qualification'] == assets._ref(path)
    assert provenance['scientific_results_imported'] is False
    assert receipt['runtime_files'][str(path)] == file_sha256(path)
    assert len(files) == 1 and all(Path(item['path']).is_relative_to(tmp_path / 'run') for item in files.values())
    assert ce.select_observations(definition, bound, {}, target_profile=profile,
        evaluator={'profile': EVALUATOR}, canonical_evaluation_attempt_cap_s=180)[1][PIDS[0]]['status'] == 'configured'
    path.write_text('{}')
    with pytest.raises(ValueError, match='runtime differs'):
        protocols.verify_qualification(adapter, PIDS[0], {
            'qualification_receipt': entry['path'], 'qualification_sha256': entry['sha256']})


@pytest.mark.parametrize('defect', ['ref_hash', 'missing_target', 'target_type', 'status', 'evaluator',
                                   'protocol', 'source_hash', 'source_missing', 'runtime', 'support'])
def test_invalid_proof_never_rebinds(target_campaign, tmp_path, defect):
    definition, profile, registry, receipt, path = setup(target_campaign(), tmp_path)
    if defect == 'missing_target': receipt.pop('target_profile_sha256')
    elif defect == 'target_type': receipt['target_profile_sha256'] = {}
    elif defect == 'status': receipt['status'] = 'qualification_only'
    elif defect == 'evaluator': receipt['evaluator_profile_sha256'] = digest('foreign evaluator')
    elif defect == 'protocol': receipt['protocol_spec_sha256'] = digest('foreign protocol')
    elif defect == 'source_hash': receipt['source_files'][next(iter(receipt['source_files']))] = digest('changed')
    elif defect == 'source_missing': receipt['source_files'].pop(next(iter(receipt['source_files'])))
    elif defect == 'runtime': Path(next(iter(receipt['runtime_files']))).write_text('changed')
    elif defect == 'support': registry['observations'][PIDS[0]]['config']['r_pose_policy'] = {'profile_id': 'design_pose_support_v1'}
    write(path, receipt, registry)
    run = tmp_path / 'run'
    if defect == 'ref_hash':  # the registry pin itself changed: fatal, as on the same-target path
        registry['observations'][PIDS[0]]['sha256'] = digest('changed')
        with pytest.raises(ValueError, match='original observation qualification changed'):
            bind(definition, profile, registry, run)
        return
    # The observation is unavailable with its reason; prepare continues.
    bound, files = bind(definition, profile, registry, run)
    assert PIDS[0] not in bound['observations'] and files == {}
    assert bound['observation_rebind_failures'][PIDS[0]].startswith('receipt does not rebind to this target: ')
    assert not (run / 'native_inputs/observation_qualifications').exists()


@pytest.mark.parametrize('legacy', [False, True])
def test_same_target_and_legacy_keep_existing_receipt(target_campaign, tmp_path, legacy):
    definition, profile, registry, receipt, path = setup(target_campaign(), tmp_path)
    if legacy:
        execution = replace(definition.campaign.execution, campaign_goal_profile='target_frame_campaign')
        definition = replace(definition, campaign=replace(definition.campaign, execution=execution))
    else:
        receipt['target_profile_sha256'] = digest(profile)
        write(path, receipt, registry)
    before = path.read_bytes()
    result, files = bind(definition, profile, registry, tmp_path / 'run')
    assert result == registry and files == {} and path.read_bytes() == before
    assert not (tmp_path / 'run').exists()


def test_receipt_outside_the_common_set_never_transfers(target_campaign, tmp_path):
    definition, profile, registry, receipt, path = setup(target_campaign(), tmp_path)
    registry['observations'] = {'protenix_target_comparison': registry['observations'].pop(PIDS[0])}
    definition.template['observations']['protenix_target_comparison'] = {'kind': 'complex_prediction', 'lane': 'optional'}
    result, files = bind(definition, profile, registry, tmp_path / 'run')
    assert result == registry and files == {}


def test_two_preparations_are_independent_and_tamper_still_rejected(target_campaign, tmp_path):
    definition, profile, registry, _, path = setup(target_campaign(), tmp_path)
    a, _ = bind(definition, profile, registry, tmp_path / 'a')
    b, _ = bind(definition, {**profile, 'different_scope': True}, registry, tmp_path / 'b')
    ae, be = [value['observations'][PIDS[0]] for value in (a, b)]
    assert ae['path'] != be['path'] and ae['sha256'] != be['sha256']
    Path(ae['path']).write_text('{}')
    with pytest.raises(ValueError, match='receipt changed'):
        protocols.verify_qualification(SimpleNamespace(target_profile=profile, evaluator=EVALUATOR),
            PIDS[0], {'qualification_receipt': ae['path'], 'qualification_sha256': ae['sha256']})
    assert json.loads(Path(be['path']).read_text())['target_profile_sha256'] != digest(profile)


@pytest.mark.parametrize('wrong_query', [False, True])
def test_boltz_uses_real_msa_validator(target_campaign, tmp_path, wrong_query):
    pid = PIDS[1]
    definition, profile, registry, receipt, path = setup(target_campaign(), tmp_path, pid)
    msa = tmp_path / 'target.csv'; msa.write_text('key,sequence\n-1,' + ('G' if wrong_query else 'A') * 8 + '\n')
    checkpoint = tmp_path / 'checkpoint'; checkpoint.write_text('unit fixture')
    receipt['predictor_runtime'] = {'python': str(checkpoint), 'cache': str(tmp_path),
        'checkpoint': str(checkpoint), 'target_msa': str(msa), 'target_msa_sha256': file_sha256(msa),
        'files': {str(p): file_sha256(p) for p in (msa, checkpoint)}}
    write(path, receipt, registry, pid)
    if wrong_query:  # unavailable with the reason, not a prepare abort
        result, _ = bind(definition, profile, registry, tmp_path / 'run')
        assert pid not in result['observations'] and 'MSA query' in result['observation_rebind_failures'][pid]
    else:
        result, _ = bind(definition, profile, registry, tmp_path / 'run')
        assert json.loads(Path(result['observations'][pid]['path']).read_text())['predictor_runtime'] == receipt['predictor_runtime']


def test_protenix_calls_official_runtime_validator_with_explicit_models(target_campaign, tmp_path, monkeypatch):
    pid = PIDS[2]
    definition, profile, registry, receipt, path = setup(target_campaign(), tmp_path, pid)
    receipt['predictor_runtime'] = {'synthetic': 'validator spy only, native proof is separate'}
    write(path, receipt, registry, pid)
    models = ['protenix-v2', 'protenix_mini_default_v0.5.0']
    registry['observations'][pid]['config'].update(sample_models=models, sample_seeds=[101])
    calls = []
    def validate(runtime, sequence_spec, selected_models, *, protocol_id):
        calls.append((runtime, sequence_spec, selected_models, protocol_id))
    monkeypatch.setattr('trex.observations.protenix.validate_runtime', validate)
    result, _ = bind(definition, profile, registry, tmp_path / 'run')
    assert len(calls) == 1 and calls[0][2:] == (models, pid)
    assert calls[0][1]['chains'][:-1] == [['A', 'AAAAAAAA']]
    assert result['observations'][pid]['config']['sample_models'] == models


def test_runtime_validation_failure_does_not_publish_a_bound_registry(target_campaign, tmp_path, monkeypatch):
    pid = PIDS[2]
    definition, profile, registry, receipt, path = setup(target_campaign(), tmp_path, pid)
    receipt['predictor_runtime'] = {}; write(path, receipt, registry, pid)
    saved = copy.deepcopy(registry)
    def reject(*args, **kwargs):
        raise ValueError('invalid official runtime or target query')
    monkeypatch.setattr('trex.observations.protenix.validate_runtime', reject)
    # No bound reference and no derived receipt; the reason is recorded.
    result, files = bind(definition, profile, registry, tmp_path / 'run')
    assert pid not in result['observations'] and files == {}
    assert 'invalid official runtime' in result['observation_rebind_failures'][pid]
    assert not (tmp_path / 'run' / 'native_inputs/observation_qualifications').exists()
    assert registry == saved


def test_common_mouse_software_proof_reuses_checked_target_inputs(target_campaign, tmp_path):
    from trex.observations.mouse import configured_target
    pid = 'mouse_af2_refold'
    definition, profile, registry, receipt, path = setup(target_campaign(), tmp_path, pid)
    mouse = tmp_path / 'mouse.pdb'
    mouse.write_text(definition.target_pdb.read_text().replace(' A ', ' X '))
    pairs = tmp_path / 'pairs.json'
    pairs.write_text(json.dumps([[f'A{i}', f'X{i}'] for i in range(1, 9)]))
    target_binding = configured_target(human_pdb=definition.target_pdb, target_chains=['A'], config={
        'pdb': str(mouse), 'correspondence': str(pairs), 'scope': 'fixture_mouse',
        'chain_map': {'A': 'X'}, 'endpoint_pH': 7.4, 'max_superposition_rmsd_A': .5})
    definition.template['observations'][pid] = {'kind': 'mouse_refold', 'lane': 'optional',
        'config': {'target_binding': target_binding}}
    receipt['kind'] = 'mouse_refold'
    registry['observations'][pid]['config'] = {}
    write(path, receipt, registry, pid)
    bound, files = bind(definition, profile, registry, tmp_path / 'run')
    assert len(files) == 1
    derived = json.loads(Path(bound['observations'][pid]['path']).read_text())
    assert derived['target_profile_sha256'] == digest(profile)
    assert derived['qualification_input_binding']['mouse_target'] == target_binding
    assert derived['evidence'] == receipt['evidence']  # no new native qualification claim
    configured, status = ce.select_observations(definition, bound, {}, target_profile=profile,
        evaluator={'profile': EVALUATOR}, canonical_evaluation_attempt_cap_s=180)
    assert status[pid]['status'] == 'configured'
    assert configured[pid]['target_binding'] == target_binding
    mouse.write_text(mouse.read_text() + 'REMARK changed\n')
    failed, files = bind(definition, profile, registry, tmp_path / 'changed')
    assert pid not in failed['observations'] and not files
