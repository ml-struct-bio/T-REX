"""Execution remains usable without certificates, without inventing valid settings."""
from trex.tests.fixtures.goal_patch import patch_configured
import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex import campaign_entry as ce
from trex.execution import production
from trex.identity import digest
from trex.methods.registry import MethodRegistry
from trex.methods.resolve import CampaignMethods, resolve
from trex.tests.fixtures.production_activation import activation, FAMILY  # noqa: F401
from trex.tests.fixtures.campaign_entry_prepare_and_approve import (CONTROLS, definition, prepared_fixture,
    EVALUATOR, method_receipt)  # noqa: F401

CONTRACT = {'native_parameters': {'num_seq_per_target': {'type': 'integer', 'minimum': 1, 'maximum': 32}},
            'output_bound_semantics': {'kind': 'bounded_initial_tranche', 'initial_unique_limit': 16},
            'control_support': CONTROLS, 'length_domain': {'minimum': 50, 'maximum': 150}}


def developer_activation(activation):
    config, record, source, write, freeze = activation
    config['require_qualification'] = False
    config['campaign']['capabilities'] = {FAMILY: {'execution_contract': copy.deepcopy(CONTRACT)}}
    record.update(status='prepared_unverified', acceptance={})
    freeze()
    return config, record, source, write, freeze


def test_developer_resolution_and_activation_need_no_receipt(activation):
    config, record, source, _, _ = developer_activation(activation)
    assert production.validate_activation(config, source_root=source) == record
    campaign = CampaignMethods.from_tranche_config(config, activation=record)
    resolved = resolve(MethodRegistry.discover(), campaign)
    entry = resolved.methods[FAMILY].snapshot_entry()
    assert entry['executable']
    assert entry['qualification_status'] == 'not_requested'
    assert entry['qualification_sha256'] is None
    assert entry['native_parameters'] == CONTRACT['native_parameters']
    assert resolved.methods[FAMILY].qualification.receipt is None


@pytest.mark.parametrize('change', ['source', 'budget', 'launch'])
def test_developer_mode_keeps_integrity_and_resource_checks(activation, change):
    config, record, source, _, freeze = developer_activation(activation)
    if change == 'source':
        (source/'trex/fixture.py').write_text('# altered after prepare')
    elif change == 'budget':
        config['total_gpu_h'] = -1
        freeze()
    else:
        record['launch']['worker_gpus'] = ['0', '0']
        freeze()
    with pytest.raises(ValueError):
        production.validate_activation(config, source_root=source)


def test_optional_certification_does_not_infer_parameter_ranges(activation):
    config, record, _, _, _ = developer_activation(activation)
    config['campaign']['capabilities'][FAMILY]['execution_contract'].pop('native_parameters')
    with pytest.raises(ValueError, match='Execution contract lacks'):
        CampaignMethods.from_tranche_config(config, activation=record)


def test_explicit_certification_still_requires_receipts(activation):
    config, record, source, _, freeze = developer_activation(activation)
    config['require_qualification'] = True
    record['status'] = production.REVIEWED_STATUS
    freeze()
    with pytest.raises(ValueError, match='qualification_receipt'):
        production.validate_activation(config, source_root=source)


def test_old_method_settings_migrate_without_widening(tmp_path, definition):
    ref = method_receipt(tmp_path, FAMILY, target_sha=digest('other target'))
    old = json.loads(Path(ref['path']).read_text())
    old['status'] = 'unqualified'
    old['native_sources'] = {'trex/nonexistent.py': digest('old source')}
    Path(ref['path']).write_text(json.dumps(old))
    # The registry pins execution bytes; certification fields carry no authority here.
    from trex.af2_observation import file_sha256
    ref['sha256'] = file_sha256(Path(ref['path']))
    rows = ce.select_methods(definition, {'methods': {FAMILY: ref}},
        target_profile={}, evaluator={'profile': EVALUATOR}, source_root=ce.REPO_ROOT,
        require_qualification=False)
    assert rows[FAMILY]['status'] == 'selected'
    contract = rows[FAMILY]['capability']['execution_contract']
    for key in ('native_parameters', 'length_domain', 'output_bound_semantics', 'control_support'):
        if key in old:
            assert contract[key] == old[key]
    assert 'status' not in contract and 'native_sources' not in contract


def test_mouse_requires_input_not_certificate(monkeypatch):
    from trex import campaign_objective
    patch_configured(monkeypatch, lambda *a: {"secondary_goals": [{
        "id": "ortholog", "description": "Compare the ortholog.", "tools": ["mouse_af2_refold"]}]})
    from trex.observations import protocols
    adapter = SimpleNamespace(config={'require_qualification': False, 'canonical_evaluation_attempt_cap_s': 180},
                              observation_profile='canonical_af2_binder_aligned')
    pid = 'mouse_af2_refold'
    cfg = {'kind': 'mouse_refold', 'execution_contract': {}}
    adapter.config['campaign'] = {'observation_protocols': {pid: cfg}}
    monkeypatch.setattr(protocols, 'execution_adapter_problem', lambda family: None)
    assert not protocols.entry(adapter, pid, cfg)['executable']  # target binding still required
    monkeypatch.setattr(protocols, 'package_files', lambda pid, cfg: {})
    entry = protocols.require_executable(adapter, pid, 'mouse_refold')
    assert entry['executable'] and not entry['qualified']
    assert entry['qualification_status'] == 'not_requested'
    from trex.campaign_contract import observation_protocol_view
    from trex.execution.campaign_runtime import observation_action_schema
    from trex.observations.requests import _context_entry
    context = {'observation_protocols': {pid: entry}}
    assert observation_protocol_view(context)[pid]["executable"] is True
    assert pid in observation_action_schema(context['observation_protocols'])['evaluate_more']
    assert _context_entry(adapter, context, {'protocol_id': pid, 'kind': 'mouse_refold'})['executable']
    entry['executable'] = False
    assert observation_protocol_view(context)[pid]["executable"] is False


def test_developer_prepare_writes_launchable_unverified_run(prepared_fixture, monkeypatch):
    from trex import af2_observation
    run_prepare, _, _ = prepared_fixture
    actual_prepare = ce.prepare
    def developer(args):
        args.certify = False
        return actual_prepare(args)
    monkeypatch.setattr(ce, 'prepare', developer)
    # No AF2 or GPU calculation: only the identity returned by filesystem preflight is stubbed.
    monkeypatch.setattr(af2_observation, 'evaluator_provenance', lambda *args: {
        'source_files': {}, 'runner_files': {}, 'weights': {}})
    code, run = run_prepare('development', extra={'acceptance': {}, 'llm_provider': None})
    assert code == 0
    config = json.loads((run/ce.FILES['controller_config']).read_text())
    manifest = json.loads((run/ce.FILES['manifest']).read_text())
    assert config['require_qualification'] is False
    assert not config['evaluator_qualification_report']
    assert manifest['certification'] == 'not_requested' and not manifest['approval_blockers']
    assert ce._check_approval(run, manifest)['approved_by'] is None
    assert not (run/ce.FILES['approval']).exists()
    assert json.loads((run/ce.FILES['activation']).read_text())['status'] == 'prepared_unverified'


def test_development_start_does_not_clear_runtime_outage(tmp_path):
    from trex.execution.tranches import TrancheLedger
    ledger = TrancheLedger(tmp_path)
    ledger.initialize(total_gpu_h=1., L_cap_gpu_h=.05,
        target_profile_sha256=digest('t'), evaluator_profile_sha256=digest('e'))
    ledger.initialize_unverified_evaluator(profile_sha256=digest('e'))
    assert ledger.read()['evaluator_health'] == 'healthy'
    ledger.qualify_evaluator(receipt_sha256=digest('outage'), healthy=False)
    ledger.initialize_unverified_evaluator(profile_sha256=digest('e'))
    assert ledger.read()['evaluator_health'] == 'outage'


def test_preflight_accepts_developer_activation_but_not_in_certified_mode(activation):
    from trex.campaign.preflight import _tranche_config_check
    config, record, source, write, freeze = developer_activation(activation)
    config['schema'] = 'trex.tranche-controller'
    freeze()
    path = write('controller.json', config)['path']
    assert _tranche_config_check(path).status == 'ok'
    config['require_qualification'] = True
    freeze()
    path = write('controller.json', config)['path']
    assert _tranche_config_check(path).status == 'fail'
