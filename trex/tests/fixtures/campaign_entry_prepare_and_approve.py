"""Fixtures and helpers that ``test_campaign_entry_prepare_and_approve.py`` shares with other test modules."""

import argparse
import json
from pathlib import Path
import pytest
import yaml
from trex import campaign_entry as ce
from trex.af2_observation import file_sha256
from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE as L
from trex.identity import digest
from trex.llm.profiles import get_profile
from trex.tests.fixtures.cd45_example import TARGET_ID, copy_example


ROOT = Path(__file__).resolve().parents[3]


EVALUATOR = {'revision_sha256': digest('r'), 'weights_sha256': digest('w'), 'settings_sha256': digest('s')}


CONTROLS = {'stop': True, 'extend_current_process_lease': True, 'checkpoint_resume': False, 'change_running_sample_count': False}


def _req(lo, hi):
    return {'type': 'integer', 'minimum': lo, 'maximum': hi, 'required': True}


def _opt(lo, hi):
    """An optional integer rule: counts are never required (omission runs the initial default)."""
    return {'type': 'integer', 'minimum': lo, 'maximum': hi}


_COMPLEXA = {'nsamples': _opt(1, 8), 'batch_size': _opt(1, 16), 'nsteps': _opt(100, 500), 'reward_i_pae_weight': {'minimum': -2.0, 'maximum': 0.0}, 'reward_af2_model_nums': {'enum': ['0', '0,1,2,3,4']}}


D33_DOMAINS = {'complexa_beam': {**_COMPLEXA, 'beam_width': _opt(2, 16), 'n_branch': _opt(2, 8)}, 'complexa_fk_steering': {**_COMPLEXA, 'beam_width': _opt(2, 16), 'n_branch': _opt(2, 8), 'temperature': {'minimum': 0.05, 'maximum': 0.5}}, 'complexa_best_of_n': {**_COMPLEXA, 'replicas': _opt(1, 8)}, 'complexa_mcts': {**_COMPLEXA, 'n_simulations': _opt(5, 80), 'exploration_prob': {'minimum': 0.1, 'maximum': 0.8}, 'exploration_constant': {'minimum': 0.5, 'maximum': 2.0}, 'reward_plddt_weight': {'minimum': 0.0, 'maximum': 2.0}, 'refinement_algorithm': {'enum': ['', 'sequence_hallucination']}, 'greedy_percentage': {'minimum': 1.0, 'maximum': 10.0}}, 'fake_generator': {'max_trajectories': _opt(2, 100)}, 'bindcraft2': {'number_of_final_designs': _opt(1, 4)}, 'rfdiffusion3': {'num_samples': _opt(1, 64), 'sampler_preset': {'enum': ['binder_recommended', 'step_2p5', 'step_3p5']}}, 'pxdesign': {'num_samples': _opt(1, 500), 'return_topk': {'enum': [1, 2, 3, 4, 5, 8, 10, 16]}, 'binder_length': _req(50, 150)}, 'esmfold2_design': {'num_designs': _opt(1, 4), 'binder_length': _req(50, 150)}, 'proteinmpnn_redesign': {'num_seq_per_target': _opt(1, 32)}}


def _write(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body))
    return {'path': str(path), 'sha256': file_sha256(path)}


def method_receipt(tmp, family, *, target_sha, evaluator=EVALUATOR, status='qualified', sources=None, params=None, extra=None, name=None):
    runtime = tmp / 'runtime' / f'{family}.txt'
    runtime.parent.mkdir(parents=True, exist_ok=True)
    runtime.write_text(f'fixture runtime for {family}\n')
    sources = sources or {'trex/length_policy.py': file_sha256(ROOT / 'trex/length_policy.py')}
    body = {'schema': 'trex.method-qualification.v1', 'status': status, 'method_family': family, 'scope': 'fixture only', 'target_profile_sha256': target_sha, 'evaluator_profile_sha256': digest(evaluator), 'native_sources': sources, 'runtime_files': {str(runtime): file_sha256(runtime)}, 'native_parameters': params or D33_DOMAINS.get(family, {'nsamples': _req(1, 4)}), 'output_bound_semantics': {'kind': 'bounded_initial_tranche', 'initial_unique_limit': 16}, 'control_support': CONTROLS, **(extra or {})}
    length_rules = {'binder_length', 'target_length_min', 'target_length_max'}
    if family not in {'proteinmpnn_redesign', 'proton_pottsmpnn_redesign'} and 'length_domain' not in body and (not length_rules & set(body['native_parameters'])):
        body['length_domain'] = {'minimum': 50, 'maximum': 150}
    return _write(tmp / 'receipts' / f'{name or family}.json', body)


@pytest.fixture
def definition(tmp_path):
    """The CD45 example, copied as its README describes."""
    return ce.load_definition(copy_example(tmp_path / 'cd45'))


def cd45_with(tmp_path, families, name='cd45_methods'):
    """A copy of the CD45 example whose run selects ``families`` (plus the canonical evaluator)."""
    config = copy_example(tmp_path / name)
    raw = yaml.safe_load(config.read_text())
    raw['run']['enabled_families'] = [*families, 'structure_refilter']
    config.write_text(yaml.safe_dump(raw, sort_keys=False))
    return ce.load_definition(config)


LAUNCH = dict(worker_gpus='0,1,2,3', max_wall_h=48.0, worker_budget_gpu_h=150.0, provider_max_attempts=400, seed=7, cpus_per_task=16, mem_gb=256, account='example-account', partition='gpu')


def _registry(tmp_path, definition, **sections):
    body = {'schema': ce.REGISTRY_SCHEMA, 'campaign': definition.template['template_id'], 'target_structure_sha256': definition.template['target']['structure']['sha256'], **sections}
    path = tmp_path / 'registry.json'
    path.write_text(json.dumps(body))
    return path


def scoped_acceptance(tmp_path, config, root=ROOT):
    """Passed acceptance receipts whose tested controller config is ``config`` (sources read from ``root``)."""
    from trex.execution import acceptance_scope as contract
    tested = _write(tmp_path / 'acceptance' / 'tested_controller_config.json', config)
    body = {'status': 'passed', **contract.evidence(tested['path'], root, contract.KINDS)}
    return {k: _write(tmp_path / 'acceptance' / f'{k}.json', body) for k in contract.KINDS}


def scoped_config():
    """The acceptance-scope fields of a resolved CD45 controller config (campaign-authored template)."""
    return {'acceptance_scope_version': 'scoped_v1', 'observation_profile': L, 'target_profile': {'target_id': TARGET_ID},
            'evaluator_profile': EVALUATOR, 'evaluation_tranche_size': 8,
            'campaign': {'llm_profile_sha256': get_profile('opus5_32k_medium').as_record()['profile_sha256']}}


def _prepare_args(run_root, registry, profile, **overrides):
    """``trex prepare --certify --dry-run`` arguments; the caller names the campaign with ``--config``."""
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='cmd')
    ce.add_parsers(commands)
    values = {'--config': None, '--receipts': str(registry), '--installation-profile': str(profile), '--run-id': run_root.name, '--run-root': str(run_root), '--worker-gpus': '0,1,2,3', '--max-wall-h': '48', '--worker-budget-gpu-h': '150', '--provider-max-attempts': '400', '--seed': '7', '--cpus-per-task': '16', '--mem-gb': '256', '--account': 'example-account', '--partition': 'gpu', **overrides}
    argv = ['prepare', '--certify', '--dry-run', '--allow-dirty-checkout']
    for (key, value) in values.items():
        if value is not None:
            argv += [key, value]
    return parser.parse_args(argv)


@pytest.fixture
def prepared_fixture(tmp_path, monkeypatch, definition):
    """Fixture receipts bound to the CD45 target profile; evaluator/verification stubbed."""
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    target_sha = digest(ce.build_target_profile(definition))
    evaluator_ref = _write(tmp_path / 'evaluator' / 'af2_refilter_result.json', {'fixture': True})
    monkeypatch.setattr(ce, 'check_evaluator', lambda ref, defn, **kw: {'report': ref, 'profile': EVALUATOR, 'runtime_wall_seconds': 40.0})
    calls = []

    def fake_verification(run, *, stage, python):
        calls.append(stage)
        if stage == 'draft':
            (run / ce.FILES['resolved_methods']).write_text('{}\n')
        return {'status': 'passed', 'summary': {'stage': stage}}
    monkeypatch.setattr(ce, 'run_verification', fake_verification)
    sections = {'evaluator': {'preflight_report': evaluator_ref}, 'methods': {'complexa_beam': method_receipt(tmp_path, 'complexa_beam', target_sha=target_sha)}}
    profile = tmp_path / 'installation.env'
    native = tmp_path / 'native_generator'
    native_registry = native / 'configs/targets/targets_dict.yaml'
    native_registry.parent.mkdir(parents=True)
    native_registry.write_text('target_dict_cfg: {}\n')
    profile.write_text('TREX_FOLDSEEK_BIN=/opt/foldseek\nTREX_CLAUDE_BINARY=/opt/claude\nTMPDIR=/tmp/trex_test_tmp\n' + f'TREX_COMPLEXA_REPO={native}\n')

    def run(name, extra=None, **overrides):
        registry = _registry(tmp_path, definition, **{**sections, **(extra or {})})
        args = _prepare_args(tmp_path / 'runs' / name, registry, profile, **{'--config': str(definition.yaml_path), **overrides})
        return (ce.prepare(args), tmp_path / 'runs' / name)
    return (run, calls, tmp_path)
