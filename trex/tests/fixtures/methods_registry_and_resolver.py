"""Fixtures and helpers that ``test_methods_registry_and_resolver.py`` shares with other test modules."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from trex import capability_registry
from trex.backend_extensions import clear_backend_adapter_cache
from trex.execution import campaign_runtime as runtime
from trex.identity import digest
from trex.methods.resolve import CampaignMethods
from trex.proton.profiles import FROZEN_SHA256, STRUCTURAL_OFF_PROFILE_ID


ROOT = Path(__file__).resolve().parents[3]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def clean_plugins(monkeypatch):
    """Isolate plugin discovery caches and the budget-table injection."""
    tables = [capability_registry.EVAL_BUDGET_CAP_PER_FAMILY, capability_registry.EVAL_BUDGET_DEFAULTS_PER_FAMILY, capability_registry.EVAL_BUDGET_FORMULA_PER_FAMILY]
    saved = [dict(t) for t in tables]

    def use(plugins='', *, entrypoints=True, **env):
        clear_backend_adapter_cache()
        monkeypatch.setenv('TREX_BACKEND_PLUGINS', plugins)
        monkeypatch.setenv('TREX_DISABLE_ENTRYPOINT_BACKENDS', '0' if entrypoints else '1')
        for (key, value) in env.items():
            monkeypatch.setenv(key, value)
    yield use
    clear_backend_adapter_cache()
    for (table, old) in zip(tables, saved):
        table.clear()
        table.update(old)


CONTROLS = {'stop': True, 'extend_current_process_lease': True, 'checkpoint_resume': False, 'change_running_sample_count': False}


def _int(low, high, required=True):
    return {'type': 'integer', 'minimum': low, 'maximum': high, **({'required': True} if required else {})}


def _exact(parameter, default):
    return {'kind': 'qualified_exact_parameter_bound', 'parameter': parameter, 'default': default}


RECEIPTS = {'complexa_beam': ({'nsamples': _int(1, 1), 'batch_size': _int(1, 1), 'beam_width': _int(2, 2), 'n_branch': _int(2, 2)}, {'kind': 'bounded_initial_tranche', 'initial_unique_limit': 16}), 'complexa_mcts': ({'n_simulations': _int(5, 8)}, {'kind': 'bounded_initial_tranche', 'initial_unique_limit': 16}), 'bindcraft2': ({'number_of_final_designs': _int(1, 2)}, _exact('number_of_final_designs', 1)), 'proteinmpnn_redesign': ({'num_seq_per_target': _int(1, 2, False), 'sampling_temp': {'type': 'number', 'minimum': 0.05, 'maximum': 0.5}}, _exact('num_seq_per_target', 8)), 'rfdiffusion3': ({'num_samples': _int(1, 2), 'sampler_preset': {'enum': ['binder_recommended'], 'required': True}}, _exact('num_samples', 1)), 'pxdesign': ({'num_samples': _int(1, 2)}, _exact('num_samples', 1)), 'esmfold2_design': ({'num_designs': _int(1, 1)}, _exact('num_designs', 1)), 'esmfold2_full': ({'num_evaluations': _int(1, 1)}, {}), 'boltzgen': ({'num_designs': _int(8, 16)}, {}), 'guideflip': ({}, {}), 'proton_pottsmpnn_redesign': ({}, {})}


def write_receipt(tmp_path, family, target, evaluator, *, status='qualified', native=None, bound=None, solver=None, tag=''):
    defaults = RECEIPTS[family]
    runtime_file = tmp_path / f'{family}{tag}_runtime.bin'
    runtime_file.write_text(family)
    body = {'schema': 'trex.method-qualification.v1', 'status': status, 'method_family': family, 'scope': 'wp_g_fixture_scope', 'target_profile_sha256': digest(target), 'evaluator_profile_sha256': digest(evaluator), 'native_sources': {'trex/capability_registry.py': sha(ROOT / 'trex/capability_registry.py')}, 'runtime_files': {str(runtime_file): sha(runtime_file)}, 'native_parameters': defaults[0] if native is None else native, 'output_bound_semantics': defaults[1] if bound is None else bound, 'control_support': CONTROLS}
    if solver:
        body['solver_profile_sha256'] = solver
    path = tmp_path / f'{family}{tag}_qualification.json'
    path.write_text(json.dumps(body))
    return {'qualification_receipt': str(path), 'qualification_sha256': sha(path)}


def make_adapter(tmp_path, *, monkeypatch, modern, families, mode='adaptive_qualification', statuses=None):
    profile = 'canonical_af2_binder_aligned' if modern else 'canonical_af2_target_aligned'
    target = {'target_id': 'wp_g_fixture', 'target_chains': ['A', 'B', 'C'] if modern else ['A']}
    evaluator = {f'{k}_sha256': digest(k) for k in ('revision', 'weights', 'settings')}
    solver = FROZEN_SHA256[STRUCTURAL_OFF_PROFILE_ID] if modern else None
    statuses = statuses or {}
    caps = {family: write_receipt(tmp_path, family, target, evaluator, status=statuses.get(family, 'qualified' if i % 2 else 'qualification_only'), solver=solver if family == runtime.PROTON_FAMILY else None) for (i, family) in enumerate(families)}
    config = {'mode': mode, 'campaign': {'capabilities': caps, 'observation_protocols': {profile: {'kind': 'af2_refold', 'qualified': True}}}}
    if modern and runtime.PROTON_FAMILY in families:
        config['proton'] = {'solver_profile_sha256': solver}
    goals = ([{'id': 'condition', 'description': 'Compare the configured conditions.',
               'tools': [runtime.PROTON_FAMILY]}] if runtime.PROTON_FAMILY in families else [])
    context = {'schema': 'trex.target-context',
        'target': {'sequence': 'A' * 8, 'sequence_sha256': hashlib.sha256(b'AAAAAAAA').hexdigest(), 'residue_start': 1},
        'sources': {}, 'claims': [],
        'objectives': {'allocation': {'profile': 'su_per_worker_gpu_hour'}, 'secondary_goals': goals}}
    path = tmp_path / 'fixture_target_context.json'; path.write_text(json.dumps(context))
    monkeypatch.setenv('TREX_TARGET_CONTEXT', str(path))
    monkeypatch.setenv('TREX_TARGET_CONTEXT_SHA256', hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setenv('TREX_TARGET_CONTEXT_TARGET_ID', target['target_id'])
    return SimpleNamespace(config=config, target=SimpleNamespace(target_id=target['target_id'], chain_ids=target['target_chains']),
        target_profile=target, evaluator=evaluator, observation_profile=profile, archive=SimpleNamespace(root=tmp_path / 'archive'))


def profile_env(monkeypatch, modern):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')


def _campaign(**section):
    return CampaignMethods.from_tranche_config({'mode': 'adaptive_qualification', 'campaign': section}, goal_profile='target_frame_campaign')
