"""Official-wrapper and five-pose observation contracts; native probes are separate."""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from Bio.PDB import MMCIFIO

pass

from trex.af2_observation import file_sha256
from trex.identity import digest
from trex.observations import protocols, requests, ingest, memory, protenix, protenix_worker
from trex.methods.contracts import read_protein
from trex.tests.fixtures.protenix_method import native  # noqa: F401
from trex.tests.fixtures.observations_request_lifecycle import (obs, campaign, bridge, qualify, reproject,  # noqa: F401
                                                     admit, item, ref_of, RUNTIME)

PID = 'protenix_complex_prediction'
from trex.tests.fixtures.protenix_observation import MINI, V2, protenix_case  # noqa: F401


@pytest.mark.parametrize('targets', [['ACDE'], ['ACDE'] * 3, ['ACDE', 'FGHI']])
def test_official_input_preserves_every_chain_and_its_alignment(tmp_path, targets):
    runtime = {'target_msas': {}}
    for seq in targets:
        path = tmp_path / (seq + '.a3m')
        path.write_text('>query\n' + seq + '\n>homolog\n' + seq + '\n')
        runtime['target_msas'][hashlib.sha256(seq.encode()).hexdigest()] = str(path)
    labels = list('ABCD')[:len(targets) + 1]
    frozen = {'predictor_runtime': runtime, 'binder_chain': labels[-1],
              'sequence_input': {'chains': list(zip(labels, targets + ['KWKW']))}}
    document = json.loads(protenix_worker.prepare_input(tmp_path, frozen).read_text())
    proteins = [entry['proteinChain'] for entry in document[0]['sequences']]
    assert [row['sequence'] for row in proteins] == targets + ['KWKW']
    assert all(row['count'] == 1 for row in proteins)
    assert Path(proteins[-1]['unpairedMsaPath']).read_text() == '>query\nKWKW\n'
    assert not any('pairedMsaPath' in row or 'template' in row for row in proteins)
    for row, seq in zip(proteins, targets):
        assert Path(row['unpairedMsaPath']).read_text().count('>') == 2


@pytest.mark.parametrize('model,cycles,steps', [(V2, 10, 200), (MINI, 4, 5)])
def test_each_official_model_keeps_its_settings_and_five_samples(model, cycles, steps):
    launch = {'protocol_id': PID, 'protocol_spec_sha256': protocols.spec_sha256(PID)}
    args = protenix_worker.predictor_arguments(launch, model)
    assert args[args.index('--model_name') + 1] == model
    assert args[args.index('--model.N_cycle') + 1] == str(cycles)
    assert args[args.index('--sample_diffusion.N_step') + 1] == str(steps)
    assert args[args.index('--sample_diffusion.N_sample') + 1] == '5'
    assert args[args.index('--need_atom_confidence') + 1] == 'true'
    launch['protocol_spec_sha256'] = digest('stale')
    with pytest.raises(ValueError, match='changed'):
        protenix_worker.predictor_arguments(launch, model)


@pytest.mark.parametrize('defect', [None, 'tokens', 'atoms', 'plddt', 'pae', 'cycles', 'pair_shape'])
def test_native_confidence_partition_is_validated(native, defect):
    root, launch, _, folder = native
    cif = folder / 'trex_parent_sample_0.cif'
    confidence = json.loads((folder / 'trex_parent_full_data_sample_0.json').read_text())
    summary = json.loads((folder / 'trex_parent_summary_confidence_sample_0.json').read_text())
    frozen = {'sequence_input': {'chains': [['X', 'AHH'], ['Y', 'KG']]}}
    if defect == 'tokens': confidence['token_asym_id'] = [1, 1, 1, 0, 0]
    elif defect == 'atoms': confidence['atom_to_token_idx'] = [1, 0, 2, 3, 4]
    elif defect == 'plddt': confidence['atom_plddt'] = [80] * 5
    elif defect == 'pae': confidence['token_pair_pae'] = [[1]]
    elif defect == 'cycles': summary['num_recycles'] = 4
    elif defect == 'pair_shape': summary['chain_pair_iptm'] = [[.5]]
    if defect:
        with pytest.raises(ValueError):
            protenix_worker.normalize_output(cif, confidence, summary, frozen, {'cycles': 10}, root / 'out.pdb')
    else:
        fractions, pae = protenix_worker.normalize_output(cif, confidence, summary, frozen,
                                                         {'cycles': 10}, root / 'out.pdb')
        assert fractions.shape == (5,) and pae.shape == (5, 5)
        assert list(read_protein(root / 'out.pdb').child_dict) == ['X', 'Y']


def test_runtime_rejects_unbound_files_and_wrong_target_query(tmp_path):
    fake = {'python': str(tmp_path / 'python'), 'repo': str(tmp_path), 'data_root': str(tmp_path),
            'checkpoints': {V2: str(tmp_path / (V2 + '.pt'))}, 'target_msas': {}, 'files': {'fake': 'bad'}}
    with pytest.raises(ValueError, match='MSA query'):
        protenix.validate_runtime(fake, {'chains': [['A', 'ACDE'], ['B', 'FGHI']]}, [V2])


def test_all_five_poses_have_distinct_keys_and_native_binder_scope_in_feedback(tmp_path):
    record, row = protenix_case(tmp_path)
    body, metrics = ingest._r(None, record, 1, row)
    assert body['status'] == 'complete' and metrics == {'complete_samples': 5., 'planned_samples': 5.}
    assert len(set(body['evaluation_keys'])) == 5
    assert body['canonical_primary'] is False and body['strict_or_SU'] is False
    for sample in body['samples']:
        assert sample['native_iptm_all_chains'] == .95 and sample['native_binder_iptm'] == .3
        assert sample['native_binder_ptm'] == .4 and sample['native_ptm'] == .96
        assert sample['plddt_unit_adapter'] == 'protenix_atom_to_residue_mean_fraction_x100'
    view = memory._r_view(record, body, {})
    assert {s['native_sample_index'] for s in view['samples']} == set(range(5))
    assert all(s['native_binder_iptm'] == .3 for s in view['samples'])
    assert 'support' not in body and body['pose_support'] == 'inconclusive_or_unavailable'


def test_missing_native_pose_is_incomplete_not_a_biological_failure(tmp_path):
    record, row = protenix_case(tmp_path)
    row.artifacts['samples'] = json.dumps(json.loads(row.artifacts['samples'])[:-1])
    body, metrics = ingest._r(None, record, 1, row)
    assert body['status'] == 'incomplete'
    assert metrics == {'complete_samples': 4., 'planned_samples': 5.}
    assert body['samples'][-1]['mapping_status'] == 'missing_sample'
    assert '101:4' in body['incomplete_reason']


@pytest.mark.parametrize('summary', [None, {'ranking_score': .9, 'has_clash': False, 'chain_iptm': []}])
def test_malformed_native_summary_is_local_to_one_pose(tmp_path, summary):
    record, row = protenix_case(tmp_path)
    samples = json.loads(row.artifacts['samples'])
    bad = Path(row.artifacts['output_dir']) / 'malformed.json'
    assessment = json.loads((Path(row.artifacts['output_dir']) / samples[0]['assessment']).read_text())
    assessment['native_summary'] = summary
    bad.write_text(json.dumps(assessment))
    samples[0]['assessment'] = bad.name
    row.artifacts['samples'] = json.dumps(samples)
    body, metrics = ingest._r(None, record, 1, row)
    assert body['samples'][0]['mapping_status'] == 'invalid'
    assert all(s['mapping_status'] == 'complete' for s in body['samples'][1:])
    assert len(body['evaluation_keys']) == 5
    assert body['strict_or_SU'] is False


def test_new_protocols_do_not_change_legacy_plugin_or_existing_sample_plans():
    assert requests._r_sample_plan(protocols.spec(PID), {}) == ([101], [V2])
    assert requests._r_sample_plan(protocols.spec('boltz2_complex_prediction'), {}) == ([0], ['boltz2'])
    assert requests._r_sample_plan(protocols.spec('esmfold2_complex_prediction'), {})[1] == ['esmfold2_full']
    assert {PID, 'protenix_complex_prediction'} <= protocols.registered()
    assert protocols.spec(PID)['chain_policy'] == 'prepared_chain_identity_v1'


def test_official_checkout_guard_rejects_wrong_or_dirty_source(tmp_path, monkeypatch):
    runtime = {'python': 'fixture', 'repo': str(tmp_path), 'data_root': str(tmp_path),
               'checkpoints': {}, 'target_msas': {}, 'files': {'fixture': 'sha'}}
    monkeypatch.setattr(protenix.subprocess, 'check_output', lambda args, **kw: 'wrong\n' if args[-1] == 'HEAD' else '')
    with pytest.raises(ValueError, match='unchanged official'):
        protenix.validate_runtime(runtime, {}, [V2], protocol_id=PID)
    monkeypatch.setattr(protenix.subprocess, 'check_output',
                        lambda args, **kw: protocols.spec(PID)['predictor']['revision'] if args[-1] == 'HEAD' else ' M modified.py')
    with pytest.raises(ValueError, match='unchanged official'):
        protenix.validate_runtime(runtime, {}, [V2], protocol_id=PID)


def test_qualified_request_and_both_roles_keep_five_pose_plan_without_su_credit(obs, tmp_path, monkeypatch):
    from trex.decision_context import core_view, prompt_view
    adapter, evidence = obs
    # Synthetic profile binding for software routing; not a native qualification.
    adapter.observation_profile = 'canonical_af2_binder_aligned'
    # _full_ecd receives the exact native frozen input; the fake runtime below only
    # stubs expensive official assets. Real native probes verify those separately.
    msa = tmp_path / 'target.a3m'
    msa.write_text('>fixture\nACDE\n')
    class MSAPaths(dict):
        def __getitem__(self, key):
            return str(msa)
    runtime = {'target_msas': MSAPaths()}
    monkeypatch.setattr(protenix, 'validate_runtime', lambda value, seq, models, **kw: runtime)
    adapter.config['campaign']['observation_protocols'][PID] = {
        **qualify(adapter, tmp_path, PID, runtime_identity=RUNTIME, predictor_runtime={}),
        'attempt_cap_s': 600, 'sample_models': [V2, MINI], 'sample_seeds': [101]}
    evidence = reproject(adapter, evidence)
    for supervisor in (False, True):
        view = core_view(prompt_view(evidence.task_context), supervisor=supervisor)
        card = view['observation_protocols'][(PID)]['observation_card']
        assert card['sample_plan']['predictions_per_attempt'] == 10
        assert card['sample_plan']['samples_per_seed'] == 5
    before = copy.deepcopy(adapter.ledger.read()['obligations'])
    request = item(ref_of(evidence), pid=PID, sample_models=[V2], sample_seeds=[101])
    assert admit(adapter, evidence, [request], 'protenix', 'd-protenix')['created'] == 1
    state = adapter.ledger.read()
    assert state['obligations'] == before
    observation = next(r for r in state['advisory_observations'].values() if r['protocol_id'] == PID)
    assert observation['canonical_primary'] is False and observation['strict_or_SU'] is False
    assert observation['frozen_input']['sample_models'] == [V2]
    assert observation['frozen_input']['sample_seeds'] == [101]
    assert admit(adapter, reproject(adapter, evidence), [request], 'reuse', 'd-reuse')['created'] == 0
