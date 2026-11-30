"""Opt-in, parent-bound official ArcRefine; native scores never mint SU.

Reuse the extension dispatch/parser boundary and common canonical re-evaluation.
Installation paths are operator-owned environment fields, frozen by preparation.
Prepared campaigns freeze explicit native choices; omitted choices use upstream defaults.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from .af2_observation import file_sha256
from .arcrefine_input import build_input, validate_native_parameters
from .arcrefine_output import canonical_pose
from .backend_extensions import BackendAdapter, BackendCommand
from .backends.process_management import isolated_subprocess_environment
from .methods.capability import Capability
from .identity import RecordRef, atomic_json, digest
from .observations.structure import read_chains, sequence
from .schemas import ResultRecord

FAMILY = 'arcrefine'
REVISION = 'ac471a904057defe7f9650705e2366a27b233fb1'
_SEARCH = json.loads((Path(__file__).parent/'data/config/trex/arcrefine_search.json').read_text())


def method_card():
    from .methods.cards import card
    return card(FAMILY, 'extension')


def runtime_paths():
    paths = []
    for suffix in ('REPO', 'PYTHON'):
        path = Path(os.environ.get('TREX_ARCREFINE_' + suffix, ''))
        if not path.is_absolute():
            raise ValueError('Set absolute TREX_ARCREFINE_' + suffix)
        paths.append(path.absolute() if suffix == 'PYTHON' else path.resolve())
    repo, python = paths
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError('ArcRefine interpreter unavailable')
    revision = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True, timeout=15).strip()
    changed = subprocess.check_output(['git', '-C', str(repo), 'diff', 'HEAD', '--name-only'], text=True, timeout=15).strip()
    if revision != REVISION or changed:
        raise ValueError('ArcRefine pinned upstream source changed')
    return repo, python


def preflight():
    try:
        runtime_paths()
        return True, 'Pinned official source/interpreter available; execution qualification is separate'
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return False, str(exc)


def configured_native_parameters():
    """Read the authored, frozen execution choices, or the lower-memory default when unset."""
    raw = os.environ.get('TREX_ARCREFINE_PARAMETERS')
    if raw is None:
        # Callers outside a prepared campaign use the measured lower-memory option.
        return {'num_samples': 1}
    try:
        value = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError('Invalid frozen ArcRefine native parameters') from exc
    if not isinstance(value, dict):
        raise ValueError('Frozen ArcRefine native parameters must be an object')
    return validate_native_parameters(value)



def action_native_parameters(delta):
    from .methods.capability import normalize_category
    params = configured_native_parameters()
    if "phase_effort" in delta:
        name = normalize_category(delta["phase_effort"], list(_SEARCH["phase_effort"]))
        params["phase_steps"] = list(_SEARCH["phase_effort"][name])
    if "gradient_samples" in delta:
        params["num_samples"] = normalize_category(delta["gradient_samples"], _SEARCH["gradient_samples"])
    return validate_native_parameters(params)


def build_command(ctx):
    candidate = ctx.candidate
    if candidate.method_family != FAMILY:
        raise ValueError('ArcRefine candidate family mismatch')
    delta = candidate.config_delta or {}
    # The controller validates/owns the lease; it is not an upstream option.
    count = delta.get('max_outputs', 1)
    if set(delta) - {'max_outputs', 'resource_lease', 'phase_effort', 'gradient_samples'} or isinstance(count, bool) or not isinstance(count, (int, float)) or count != 1:
        raise ValueError('ArcRefine emits one terminal sequence; configure native options in execution.arcrefine')
    contract = candidate.intent_contract or {}
    ref = RecordRef(**(contract.get('execution_parent_ref') or {}))
    frozen = contract.get('frozen_parent') or {}
    if (ref.kind != 'result' or ref.local_id != candidate.parent_result_id
            or ctx.parent_pdb is None or file_sha256(ctx.parent_pdb) != frozen.get('sha256')):
        raise ValueError('ArcRefine frozen execution parent mismatch')
    target = read_chains(ctx.target_pdb)
    chains = list(ctx.target.chain_ids)
    if ctx.target_chains_csv and ctx.target_chains_csv != ','.join(chains):
        raise ValueError('ArcRefine target chain selection mismatch')
    seed = int(digest([candidate.candidate_id, ctx.campaign_seed, FAMILY])[:8], 16)
    request = build_input(parent_ref=ref, parent_pdb=ctx.parent_pdb,
        parent_sha256=frozen['sha256'], binder_chain=ctx.binder_chain,
        target_sequences={c:sequence(target[c]) for c in chains},
        use_target_msa=True, seed=seed, native_parameters=action_native_parameters(delta))
    repo, python = runtime_paths()
    out = ctx.output_root / candidate.candidate_id
    out.mkdir(parents=True, exist_ok=True)
    launch_path = out/'arcrefine_launch.json'
    if launch_path.exists():
        raise ValueError('ArcRefine requires a fresh launch directory')
    config_path = out/'official_config.json'
    atomic_json(config_path, request['official_config'])
    atomic_json(launch_path, {'schema':'trex.arcrefine-launch.v1', 'candidate_id':candidate.candidate_id,
        'request':request, 'config_sha256':file_sha256(config_path), 'runtime_revision':REVISION,
        'explicit_action_overrides':{k:v for k,v in delta.items() if k != 'resource_lease'},
        'python':str(python), 'python_sha256':file_sha256(python)})
    env = isolated_subprocess_environment(python.parent.parent)
    from .native.gpu import physical_gpu
    env.update(PYTHONPATH=str(repo/'src'), CUDA_VISIBLE_DEVICES=physical_gpu(ctx.gpu_id))
    return BackendCommand(argv=(str(python), '-m', 'structural_carryover.cli', str(config_path),
        '--output', str(out/'native')), output_dir=out, cwd=repo, env=env)


def parse_output(directory, ctx):
    directory = Path(directory)
    launch_path = directory/'arcrefine_launch.json'
    launch = json.loads(launch_path.read_text())
    request = launch['request']
    if (launch.get('schema') != 'trex.arcrefine-launch.v1' or launch['candidate_id'] != ctx.candidate_id
            or request['parent_ref']['local_id'] != ctx.parent_result_id
            or not ctx.parent_pdb_path or file_sha256(Path(ctx.parent_pdb_path)) != request['parent_pdb_sha256']):
        raise ValueError('ArcRefine parser parent/candidate identity mismatch')
    if file_sha256(directory/'official_config.json') != launch['config_sha256']:
        raise ValueError('ArcRefine launched config changed')
    parsed = canonical_pose(directory/'native', request, directory/'canonical_child.pdb')
    child = parsed['canonical_pose_path']
    return [ResultRecord(result_id=FAMILY+'_'+digest([ctx.candidate_id, parsed['prediction_sha256']])[:24],
        parent_ids=list(ctx.parent_ids), target_id=ctx.target_id, method_family=FAMILY,
        metrics=parsed['native_metrics'], 
        gpu_h=0., exit_status='ok',  tick_id=ctx.tick_id or None,
        bins={'needs_canonical_score_conversion':'1', 'native_stage':'terminal_optimized_prediction',
              'final_emission_ordinal':'0', 'binder_sequence':parsed['sequence'],
              'experimental_affinity':'unmeasured', 'cost_basis':'worker_receipt_only'},
        artifacts={'pdb_path':child, 'metric_reference_pdb':child,
                   'arcrefine_launch':str(launch_path), 'arcrefine_launch_sha256':file_sha256(launch_path),
                   'arcrefine_result':parsed['native_result_path'],
                   'arcrefine_result_sha256':parsed['native_result_sha256'],
                   'execution_parent_ref':json.dumps(request['parent_ref'], sort_keys=True)})]


def backend():
    params = configured_native_parameters()
    return BackendAdapter(capability=Capability(family=FAMILY, default_operator_id='official_arcrefine',
        default_lane_id='structure_optimization', default_cost_class='standard', runtime_bucket_id='arcrefine_ac471a9',
        availability='available', allowed_params={'max_outputs':(1,1), 'phase_effort':list(_SEARCH['phase_effort']),
                        'gradient_samples':_SEARCH['gradient_samples']}, integer_params=frozenset({'max_outputs'}),
        role='seq_redesign', requires_parent_pdb=True, outputs_diagnostic_only=True, preflight=preflight,
        notes=('Official single-target ArcRefine with target MSA. Native overrides: '
               + json.dumps(params, sort_keys=True) + '; unspecified options use pinned upstream defaults. '
               'Per-call phase_effort selects '+json.dumps(_SEARCH['phase_effort'])+'. '
               'gradient_samples selects Boltz samples per optimization gradient, not output sequences. '
               'Omitting these preserves the authored native settings. ') +
              'Starts from a parent sequence and can change many residues and the pose; not fixed-backbone MPNN. '
              'Independent final prediction is diagnostic. The child requires canonical AF2 before strict/SU; '
              'native ipTM is not measured affinity, pH selectivity or mouse binding.'),
        build_command=build_command, parse_output=parse_output, budget_parameters=('max_outputs',),
        budget_defaults={'max_outputs':1}, eval_budget_cap=1, hard_ceiling_seconds=7200,
        emission_ordinal={'source':'arcrefine_single_terminal_prediction','coverage':'all_finals'})
