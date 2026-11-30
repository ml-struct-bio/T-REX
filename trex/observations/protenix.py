"""Scoped official Protenix observations; no canonical AF2 credit or new cutoffs."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

from ..backend_extensions import BackendAdapter, BackendCommand
from ..methods.capability import Capability
from ..identity import digest
from ..schemas import ResultRecord
from .backends import _payload, _write_launch, _read_launch, _sha, verify_runtime_files, LAUNCH_SCHEMA

FAMILY = 'observation_protenix'


def msa_query(path):
    lines = Path(path).read_text().splitlines()
    if not lines or not lines[0].startswith('>'):
        raise ValueError('Protenix target MSA requires an A3M query')
    query = []
    for line in lines[1:]:
        if line.startswith('>'):
            break
        query.append(line.strip())
    return ''.join(c for c in ''.join(query) if not c.islower() and c not in '-.')


def validate_runtime(runtime, sequence_spec, models, *, protocol_id=None):
    required = {'python', 'repo', 'data_root', 'checkpoints', 'target_msas', 'files'}
    if not isinstance(runtime, dict) or required - runtime.keys():
        raise ValueError('Protenix requires a qualified official runtime, checkpoints and target MSAs')
    hashes = runtime['files']
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError('Protenix runtime files must be hash-bound')
    source = Path(runtime['repo'])
    if protocol_id is not None:
        from . import protocols
        expected = protocols.spec(protocol_id)['predictor']['revision']
        try:
            revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
            dirty = subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain'], text=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ValueError('Protenix official checkout identity cannot be verified') from exc
        if revision != expected or dirty:
            raise ValueError('Protenix requires the unchanged official checkout pinned by its protocol')
    required_paths = [runtime['python'], str(source / 'runner/inference.py'),
                      str(source / 'configs/configs_model_type.py'), str(source / 'configs/configs_base.py'),
                      str(source / 'configs/configs_inference.py'),
                      str(Path(runtime['data_root']) / 'common/components.cif'),
                      str(Path(runtime['data_root']) / 'common/components.cif.rdkit_mol.pkl')]
    for model in models:
        path = runtime['checkpoints'].get(model)
        if not path or Path(path).name != model + '.pt':
            raise ValueError('Protenix checkpoint must match the exact official model name')
        required_paths.append(path)
    for _, sequence in sequence_spec['chains'][:-1]:
        path = runtime['target_msas'].get(hashlib.sha256(sequence.encode()).hexdigest())
        if not path or msa_query(path) != sequence:
            raise ValueError('Protenix MSA query differs from a physical target chain')
        required_paths.append(path)
    if any(path not in hashes for path in required_paths):
        raise ValueError('Protenix code/configuration, interpreter, assets or MSA is not hash-bound')
    # Hashed once per stat identity and process, not at every admission in the ledger lock.
    verify_runtime_files(hashes, 'Protenix')
    return runtime


def build(context):
    delta, frozen = _payload(context)
    runtime = validate_runtime(frozen.get('predictor_runtime'), frozen['sequence_input'], frozen['sample_models'],
                               protocol_id=delta['protocol_id'])
    if 'target_panel' in frozen:
        from .target_panel import state_inputs
        for _, state in state_inputs(frozen):
            validate_runtime(runtime, state['sequence_input'], state['sample_models'], protocol_id=delta['protocol_id'])
    output = Path(context.output_root) / 'observation'
    path = _write_launch(output, {'schema': LAUNCH_SCHEMA, 'family': FAMILY,
        'candidate_id': context.candidate.candidate_id, 'observation_id': delta['observation_id'],
        'attempt': delta['attempt'], 'kind': delta['kind'], 'protocol_id': delta['protocol_id'],
        'protocol_spec_sha256': delta['protocol_spec_sha256'], 'frozen': frozen})
    env = {**runtime.get('environment', {}), 'CUDA_VISIBLE_DEVICES': str(context.gpu_id),
           'PROTENIX_ROOT_DIR': runtime['data_root'], 'TORCH_EXTENSIONS_DIR': str(output / 'torch_extensions'),
           'PYTHONPATH': os.pathsep.join([str(Path(__file__).resolve().parents[2]), runtime['repo']])}
    return BackendCommand(argv=[runtime['python'], '-m', 'trex.observations.protenix_worker', str(path)],
                          output_dir=output, env=env)


def parse(directory, context):
    from ..methods.contracts import inside
    from . import protocols
    directory = Path(directory)
    launch = _read_launch(directory, context)
    frozen = launch['frozen']
    validate_runtime(frozen['predictor_runtime'], frozen['sequence_input'], frozen['sample_models'],
                     protocol_id=launch['protocol_id'])
    spec = protocols.spec(launch['protocol_id'])
    if protocols.spec_sha256(launch['protocol_id']) != launch['protocol_spec_sha256']:
        raise ValueError('Protenix observation protocol changed')
    raw = (directory / 'protenix_completed.json').read_bytes()
    result = json.loads(raw)
    panel_artifacts = {}
    if result.get('launch_sha256') != _sha(directory / 'observation_launch.json'):
        raise ValueError('Protenix result belongs to another launch')
    states = [None]
    if 'target_panel' in frozen:
        from .target_panel import state_inputs
        states = []
        for entry, state in state_inputs(frozen):
            validate_runtime(frozen['predictor_runtime'], state['sequence_input'], state['sample_models'],
                             protocol_id=launch['protocol_id'])
            states.append(entry['id'])
    if 'target_panel' in frozen:
        from .target_panel import checked_state_failures
        checked_state_failures(result.get('state_failures', {}), frozen, directory)
        panel_artifacts = {'native_receipt': str((directory / 'protenix_completed.json').resolve()),
                           'native_receipt_sha256': hashlib.sha256(raw).hexdigest()}
    planned = {(state, model, seed, rank) for state in states for model in frozen['sample_models']
               for seed in frozen['sample_seeds'] for rank in range(spec['samples_per_seed'])}
    seen = set()
    for sample in result['samples']:
        key = (sample.get('target_state'), sample['model'], sample['seed'], sample['native_sample_index'])
        if key not in planned or key in seen:
            raise ValueError('Unexpected or duplicate Protenix sample')
        seen.add(key)
        for name in (sample['pdb'], sample['confidence'], sample['assessment']):
            if name not in sample['files']:
                raise ValueError('Unhashed Protenix artifact')
        for name, sha in sample['files'].items():
            if _sha(inside(directory, name)) != sha:
                raise ValueError('Protenix completed artifact changed')
    return [ResultRecord(result_id=FAMILY + '_' + digest(launch)[:24], parent_ids=list(context.parent_ids),
        target_id=context.target_id, method_family=FAMILY, 
        metrics={FAMILY + '_completed_samples': float(len(seen)), FAMILY + '_planned_samples': float(len(planned))},
        gpu_h=0., exit_status='ok', tick_id=context.tick_id,
        bins={'evaluation_status': 'native_complete' if seen == planned else 'native_partial',
              'observation_id': launch['observation_id'], 'observation_kind': launch['kind'],
              'protocol_id': launch['protocol_id'], 'role': 'advisory_observation', 'canonical_primary': 'false'},
        artifacts={**panel_artifacts, 'method_launch': str((directory / 'observation_launch.json').resolve()),
                   'samples': json.dumps(result['samples']), 'output_dir': str(directory.resolve())})]


def protenix_observation():
    return BackendAdapter(capability=Capability(family=FAMILY, default_operator_id=FAMILY,
        default_lane_id='advisory_observation', default_cost_class='diagnostic',
        runtime_bucket_id='rb_observation_protenix_v1', availability='available',
        allowed_params={'num_evaluations': (1, 1)}, integer_params=frozenset({'num_evaluations'}),
        role='refilter', requires_parent_pdb=True, outputs_diagnostic_only=True,
        notes='Official Protenix multichain cross-prediction, all five native samples per seed; '
              'explicit observation requests and raw diagnostics, never strict/SU.'),
        build_command=build, parse_output=parse, budget_parameters=('num_evaluations',),
        budget_defaults={'num_evaluations': 1}, eval_budget_cap=1, hard_ceiling_seconds=7200,
        evidence_kind='independent_evaluation')
