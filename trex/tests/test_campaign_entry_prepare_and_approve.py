"""Production entry on the CD45 example: prepare/approve boundaries, method selection, receipts, ordinals.

The example (``examples/publication_campaign``) is copied into the test directory as its README
describes. Fixture receipts below qualify nothing; no GPU, native method or LLM call runs.
"""
from trex.schemas import ActionCandidate
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
from trex.tests.fixtures.fake_generator_plugin import fake_generator  # noqa: F401
import yaml
from trex import campaign_entry as ce
from trex.af2_observation import file_sha256
from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE as L
from trex.execution import production
from trex.identity import digest
from trex.llm.profiles import get_profile
from trex.tests.fixtures.cd45_example import EXAMPLE, TARGET_ID, copy_example
from trex.tests.fixtures.campaign_entry_prepare_and_approve import (  # noqa: F401
    ROOT,
    EVALUATOR,
    CONTROLS,
    _req,
    _opt,
    _COMPLEXA,
    D33_DOMAINS,
    _write,
    method_receipt,
    definition,
    cd45_with,
    LAUNCH,
    _registry,
    scoped_acceptance,
    scoped_config,
    _prepare_args,
    prepared_fixture,
)


def test_definition_rejects_drift_between_yaml_and_template(tmp_path):
    """The structural template holds only the common evaluator limits; a template copy that repeats a
    campaign-owned setting (LLM profile, lengths, MCTS default, target identity) is refused."""
    drifts = {'profile': ('llm', {'profile': 'sonnet55_v1'}),
              'length': ('common', {'binder_length_limits': [60, 150]}),
              'request': ('common', {'binder_length_request': [80, 150]}),
              'mcts_default': ('common', {'complexa_mcts_initial_default': 'paper_app_i4_v1'}),
              'constraint': ('target', {'hotspots': ['A2']})}
    for (change, (section, value)) in drifts.items():
        config = copy_example(tmp_path / change)
        template_path = config.parent / 'common.template.json'
        template = json.loads(template_path.read_text())
        template[section] = {**template.get(section, {}), **value}
        template_path.write_text(json.dumps(template))
        with pytest.raises(ValueError, match='Target identity belongs to campaign.target|Common settings require'):
            ce.load_definition(config)
    config = copy_example(tmp_path / 'unchanged')
    assert ce.load_definition(config).campaign.llm.profile == 'opus5_32k_medium'

def test_claim_scope_vocabulary_is_closed(tmp_path):
    from trex.target_context import load_context
    data = json.loads((EXAMPLE / 'target.context.json').read_text())
    data['claims'][0]['scope'] = 'official_rule'
    path = tmp_path / 'context.json'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='scope'):
        load_context(path)

def test_checked_in_yaml_loads_under_plugins_and_passes_launcher_rules(tmp_path):
    """Real loader in a clean interpreter (plugin imports belong to this checkout)."""
    config = copy_example(tmp_path / 'cd45')
    providers = sorted({spec['provider'] for spec in ce.load_definition(config).template['methods'].values() if spec['provider'] != 'builtin'})
    script = f"import json, sys\nfrom pathlib import Path\nfrom trex.campaign.config import load_campaign\nfrom trex.campaign.preflight import _tranche_config_check\ncampaign = load_campaign(Path({str(config)!r}))\nllm = campaign.config.run.reserved_llm_gpu()\nenv = {{'TREX_LLM_GPU': 'none' if llm is None else str(llm), 'TREX_NUM_GPUS': str(len(campaign.config.run.worker_gpus) + (llm is not None))}}\ncheck = _tranche_config_check(campaign.config.execution.tranche_config_path)\nprint(json.dumps({{'families': sorted(campaign.effective_families), 'llm_gpu': env['TREX_LLM_GPU'], 'gpus': env['TREX_NUM_GPUS'], 'model': campaign.config.llm.model, 'check': check.status, 'detail': check.detail}}))\n"
    env = {**{k: v for (k, v) in os.environ.items() if not k.startswith('TREX_')}, 'PYTHONPATH': str(ROOT), 'PYTHONDONTWRITEBYTECODE': '1', 'TREX_BACKEND_PLUGINS': ','.join(providers), 'TREX_DISABLE_ENTRYPOINT_BACKENDS': '1'}
    result = subprocess.run([sys.executable, '-c', script], cwd=str(ROOT), env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]
    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert out['llm_gpu'] == 'none' and (out['gpus'] == '1')
    assert out['model'] == 'claude-cli/claude-opus-5'
    assert 'structure_refilter' in out['families'] and 'complexa_beam' in out['families']
    assert out['check'] == 'fail' and 'trex prepare' in out['detail']

def test_preflight_requires_frozen_and_reviewed_tranche_config(tmp_path):
    from trex.campaign.preflight import _tranche_config_check
    assert _tranche_config_check(str(EXAMPLE / 'common.template.json')).status == 'fail'
    assert _tranche_config_check(str(tmp_path / 'missing.json')).status == 'fail'
    activation = _write(tmp_path / 'activation.json', {'status': 'draft'})
    config = tmp_path / 'config.json'
    config.write_text(json.dumps({'schema': 'trex.tranche-controller', 'mode': 'campaign_production', 'production_activation': activation}))
    check = _tranche_config_check(str(config))
    assert check.status == 'fail' and 'approve' in check.detail
    reviewed = _write(tmp_path / 'activation.json', {'status': production.REVIEWED_STATUS})
    config.write_text(json.dumps({'schema': 'trex.tranche-controller', 'mode': 'campaign_production', 'production_activation': reviewed}))
    assert _tranche_config_check(str(config)).status == 'ok'
    (tmp_path / 'activation.json').write_text(json.dumps({'status': production.REVIEWED_STATUS, 'x': 1}))
    assert _tranche_config_check(str(config)).status == 'fail'

def test_launch_parameters_are_required_and_bounded():
    launch = ce.parse_launch(**LAUNCH)
    assert launch.worker_gpus == ('0', '1', '2', '3') and launch.as_dict()['llm_gpu'] is None
    for key in ('worker_gpus', 'max_wall_h', 'worker_budget_gpu_h', 'provider_max_attempts', 'seed', 'cpus_per_task'):
        with pytest.raises(ce.PrepareError, match='budget missing'):
            ce.parse_launch(**{**LAUNCH, key: None})
    for (change, match) in [({'worker_budget_gpu_h': 193.0}, 'exceeds'), ({'worker_gpus': '1,2,3,4'}, 'consecutive'), ({'worker_gpus': '0,0'}, 'unique'), ({'max_wall_h': float('inf')}, 'finite'), ({'worker_budget_gpu_h': 0.0}, 'finite'), ({'cpus_per_task': 2}, 'cpus'), ({'provider_max_attempts': 0}, 'provider'), ({'account': 'a b'}, 'account')]:
        with pytest.raises(ce.PrepareError, match=match):
            ce.parse_launch(**{**LAUNCH, **change})

def test_registry_integrity_target_and_candidate_scope(tmp_path, definition):
    receipt = _write(tmp_path / 'm.json', {'x': 1})
    assert ce.load_registry(_registry(tmp_path, definition, methods={'complexa_beam': receipt}), definition)['methods']['complexa_beam'] == receipt
    for (sections, match) in [({'methods': {'complexa_beam': {**receipt, 'sha256': '0' * 64}}}, 'SHA256 mismatch'), ({'methods': {'boltzgen': receipt}}, 'not campaign candidates'), ({'methods': {'complexa_beam': {**receipt, 'path': 'm.json'}}}, 'absolute'), ({'acceptance': {'smoke': receipt}}, 'Unknown acceptance'), ({'proton': {'solver': receipt}}, 'proton registry')]:
        with pytest.raises(ce.PrepareError, match=match):
            ce.load_registry(_registry(tmp_path, definition, **sections), definition)
    path = _registry(tmp_path, definition)
    body = json.loads(path.read_text())
    # A structural target reuses any well-formed qualified target identity, so only a malformed one is refused.
    for (key, value, match) in [('target_structure_sha256', '0' * 63, 'wrong target'), ('budget', 1, 'allowed keys')]:
        path.write_text(json.dumps({**body, key: value}))
        with pytest.raises(ce.PrepareError, match=match):
            ce.load_registry(path, definition)

def test_method_selection_records_reasons_and_fails_closed(tmp_path, fake_generator):
    definition = cd45_with(tmp_path, ['complexa_beam', 'complexa_best_of_n', 'complexa_fk_steering', 'complexa_mcts', 'fake_generator', 'bindcraft2', 'rfdiffusion3', 'pxdesign', 'proteinmpnn_redesign'])
    target = {'fixture': 'target'}
    target_sha = digest(target)
    evaluator = {'profile': EVALUATOR}
    methods = {'complexa_beam': method_receipt(tmp_path, 'complexa_beam', target_sha=target_sha), 'fake_generator': method_receipt(tmp_path, 'fake_generator', target_sha=target_sha, status='qualification_only'), 'rfdiffusion3': method_receipt(tmp_path, 'rfdiffusion3', target_sha=target_sha, evaluator={'other': 'evaluator'}), 'pxdesign': method_receipt(tmp_path, 'pxdesign', target_sha=target_sha, params={'num_samples': _req(1, 2)}), 'proteinmpnn_redesign': method_receipt(tmp_path, 'proteinmpnn_redesign', target_sha=target_sha, sources={'trex/length_policy.py': '0' * 64}), 'complexa_mcts': method_receipt(tmp_path, 'complexa_mcts', target_sha=target_sha, params={**D33_DOMAINS['complexa_mcts'], 'binder_length': _req(260, 300)}), 'complexa_fk_steering': method_receipt(tmp_path, 'complexa_fk_steering', target_sha=target_sha, extra={'length_domain': {'minimum': 80, 'maximum': 150}}), 'complexa_best_of_n': method_receipt(tmp_path, 'complexa_best_of_n', target_sha=target_sha, params={**D33_DOMAINS['complexa_best_of_n'], 'nsamples': _req(1, 1)})}
    registry = {'methods': methods}
    rows = ce.select_methods(definition, registry, target_profile=target, evaluator=evaluator, source_root=ROOT)
    assert rows['complexa_beam']['status'] == 'selected', rows['complexa_beam']['reason']
    assert 'qualification_only' in rows['fake_generator']['reason'] and 'fake_generator.' not in rows['fake_generator']['reason']
    assert 'evaluator profile' in rows['rfdiffusion3']['reason']
    assert 'is required, which removes its initial default' in rows['pxdesign']['reason']
    assert 'stale receipt' in rows['proteinmpnn_redesign']['reason']
    assert 'does not meet the campaign search domain' in rows['complexa_mcts']['reason']
    assert 'qualified length domain does not meet the campaign search domain' in rows['complexa_mcts']['reason']
    assert rows['complexa_fk_steering']['status'] == 'unavailable'
    assert rows['complexa_fk_steering']['reason'].startswith('complexa_fk_steering qualified length domain') and '[50, 120]' in rows['complexa_fk_steering']['reason']
    assert rows['complexa_best_of_n']['status'] == 'unavailable'
    assert 'is required, which removes its initial default' in rows['complexa_best_of_n']['reason'] and 'required' in rows['complexa_best_of_n']['reason']
    assert rows['bindcraft2']['reason'] == 'no method qualification receipt in the registry'
    ce.require_selection(rows)
    with pytest.raises(ce.PrepareError, match='required method fake_generator'):
        ce.require_selection(rows, ('fake_generator',))
    with pytest.raises(ce.PrepareError, match='no receipt-backed core method'):
        ce.require_selection({f: {**r, 'status': 'unavailable', 'reason': 'x'} for (f, r) in rows.items()})
    # A structural target reuses any well-formed qualified target identity; a malformed one is refused.
    registry['methods']['complexa_beam'] = method_receipt(tmp_path, 'complexa_beam', target_sha='0' * 63, name='wrong_target')
    with pytest.raises(ce.PrepareError, match='wrong target'):
        ce.select_methods(definition, registry, target_profile=target, evaluator=evaluator, source_root=ROOT)
    registry['methods']['complexa_beam'] = method_receipt(tmp_path, 'complexa_mcts', target_sha=target_sha, name='wrong_family')
    with pytest.raises(ce.PrepareError, match='not a trex.method-qualification.v1 receipt for complexa_beam'):
        ce.select_methods(definition, registry, target_profile=target, evaluator=evaluator, source_root=ROOT)

def test_exact_length_receipt_with_required_binder_length_is_selected(tmp_path):
    definition = cd45_with(tmp_path, ['complexa_beam', 'pxdesign'])
    target = {'fixture': 'target'}
    receipt = method_receipt(tmp_path, 'pxdesign', target_sha=digest(target), params={'num_samples': _opt(1, 500), 'binder_length': _req(50, 120)})
    rows = ce.select_methods(definition, {'methods': {'pxdesign': receipt}}, target_profile=target, evaluator={'profile': EVALUATOR}, source_root=ROOT)
    assert rows['pxdesign']['status'] == 'selected', rows['pxdesign']['reason']
    for (name, params, expected) in [('required_count', {'num_samples': _req(1, 500), 'binder_length': _req(50, 120)}, 'required'), ('smoke_cap', {'num_samples': _opt(1, 16), 'binder_length': _req(50, 120)}, 'official default 500'), ('d28_length', {'num_samples': _opt(1, 500), 'binder_length': _req(80, 120)}, 'does not contain the initial length range')]:
        receipt = method_receipt(tmp_path, 'pxdesign', target_sha=digest(target), params=params, name=name)
        rows = ce.select_methods(definition, {'methods': {'pxdesign': receipt}}, target_profile=target, evaluator={'profile': EVALUATOR}, source_root=ROOT)
        assert rows['pxdesign']['status'] == 'unavailable' and expected in rows['pxdesign']['reason'], name

def test_provider_and_acceptance_are_approval_blockers(tmp_path, definition):
    (acceptance, blockers) = ce.check_provider_and_acceptance(definition, {'acceptance': {}})
    assert not acceptance and len(blockers) == 4
    # The CD45 template is campaign-authored, so acceptance is checked against a resolved controller config.
    config = scoped_config()
    passed = scoped_acceptance(tmp_path, config)
    profile = get_profile('opus5_32k_medium')
    for (requested, resolved, ok) in [('claude-opus-5', 'claude-opus-5', True), ('claude-opus-5', 'claude-opus-5-20261001', True), ('claude-opus-5', 'claude-sonnet-5-5', False), ('claude-opus-5', 'claude-opus-5x', False), ('claude-sonnet-5-5', 'claude-sonnet-5-5', False)]:
        provider = _write(tmp_path / 'provider.json', {'schema': ce.PROVIDER_RECEIPT_SCHEMA, 'status': 'complete', 'requested_model': requested, 'resolved_model': resolved, 'requested_effort': profile.effort, 'llm_profile': profile.name, 'llm_profile_sha256': profile.as_record()['profile_sha256']})
        (acceptance, blockers) = ce.check_provider_and_acceptance(definition, {'acceptance': passed, 'llm_provider': provider}, config=config, source_root=ROOT)
        assert (blockers == []) is ok and acceptance == passed
    failed = {**passed, 'tranche_restart': _write(tmp_path / 'failed.json', {'status': 'failed'})}
    (_, blockers) = ce.check_provider_and_acceptance(definition, {'acceptance': failed, 'llm_provider': provider}, config=config, source_root=ROOT)
    assert any(('tranche_restart' in b for b in blockers))

def test_evaluator_preflight_must_be_this_target_and_runner(tmp_path, definition, monkeypatch):
    from trex import af2_observation
    from trex.af2_chain_identity import _chain_residues, _sequence_hash
    from trex.execution.tranche_controller import TrancheController
    with pytest.raises(ce.PrepareError, match='evaluator.preflight_report'):
        ce.check_evaluator(None, definition, source_root=ROOT, canonical_evaluation_attempt_cap_s=180.0)
    monkeypatch.setattr(af2_observation, 'verify_observation', lambda report, root: {})
    monkeypatch.setattr(TrancheController, '_verify_evaluator', staticmethod(lambda self, report, **kw: None))
    chains = _chain_residues(definition.target_pdb)
    runner = {name: file_sha256(ROOT / 'trex' / name) for name in ('af2_refilter_runner.py', 'af2_protocol.py')}
    report = {'evaluator_provenance': {'source_files': {}, 'runner_files': runner, 'weights': {}}, 'scoring_protocol': {'fixture': 1}, 'runtime_wall_seconds': 60.0, 'prediction_chains': {'target_chains': ['A'], 'binder_chain': 'B', 'sequence_sha256': {c: _sequence_hash(chains[c]) for c in 'A'}}}
    models = {f'model_{k}_multimer_v3': _write(tmp_path / f'model_{k}.json', report) for k in range(2, 6)}
    ref = {**_write(tmp_path / 'report.json', report), 'model_reports': models}
    assert ce.check_evaluator(ref, definition, source_root=ROOT, canonical_evaluation_attempt_cap_s=180.0)['runtime_wall_seconds'] == 60.0
    # A structural target's input is bound separately, so the preflight's own chain set is not compared here.
    for (change, match) in [({'runtime_wall_seconds': 200.0}, 'canonical_evaluation_attempt_cap_s'), ({'evaluator_provenance': {**report['evaluator_provenance'], 'runner_files': {'af2_protocol.py': '0' * 64}}}, 'runner source')]:
        ref = {**_write(tmp_path / 'report.json', {**report, **change}), 'model_reports': models}
        with pytest.raises(ce.PrepareError, match=match):
            ce.check_evaluator(ref, definition, source_root=ROOT, canonical_evaluation_attempt_cap_s=180.0)

def test_exact_length_choice_is_required_inside_every_domain_and_never_clipped(monkeypatch):
    from trex.length_policy import LengthDomain, LengthPolicyError, launch_config_delta, resolve_request
    monkeypatch.setenv('TREX_BINDER_LENGTH_REQUEST', json.dumps([80, 150]))
    layers = dict(native=LengthDomain(10, 250, 'native'), qualified=LengthDomain(80, 120, 'qualified'), campaign=LengthDomain(80, 150, 'campaign'))
    request = resolve_request('pxdesign', target_id='T', config_delta={'num_samples': 2, 'binder_length': 95}, **layers)
    assert request.requested == (95, 95) and request.receipt['request_source'] == 'candidate_exact'
    assert request.receipt['exact_choice'] == {'rule': 'candidate_exact_request', 'parameter': 'binder_length', 'from': [80, 120], 'chosen': 95}
    assert launch_config_delta({'num_samples': 2, 'binder_length': 95}, request) == {'num_samples': 2}
    for (value, match) in [(130, 'never clipped'), (60, 'never clipped'), (95.0, 'integer'), (True, 'integer')]:
        with pytest.raises(LengthPolicyError, match=match):
            resolve_request('pxdesign', target_id='T', config_delta={'binder_length': value}, **layers)
    with pytest.raises(LengthPolicyError, match='binder_length'):
        resolve_request('pxdesign', target_id='T', config_delta={'num_samples': 2}, **layers)
    request = resolve_request('rfdiffusion3', target_id='T', config_delta={'binder_length': 95}, **layers)
    assert request.requested == (80, 120)
    assert launch_config_delta({'binder_length': 95}, request) == {'binder_length': 95}

def test_exact_length_is_part_of_the_pxdesign_native_api(monkeypatch):
    from trex.backend_extensions import clear_backend_adapter_cache
    from trex.methods.registry import MethodRegistry
    from trex.methods.resolve import _check_qualified_domain
    clear_backend_adapter_cache()
    monkeypatch.setenv('TREX_BACKEND_PLUGINS', 'trex_pxdesign.adapter:create_adapter')
    monkeypatch.setenv('TREX_DISABLE_ENTRYPOINT_BACKENDS', '1')
    try:
        spec = MethodRegistry.discover().get('pxdesign')
    finally:
        clear_backend_adapter_cache()
    domain = spec.parameters.native_api['binder_length']
    assert (domain.kind, domain.low, domain.high, domain.integer) == ('range', 10, 250, True)
    assert 'binder_length' in spec.parameters.native_api_source
    assert _check_qualified_domain('pxdesign', spec, {'num_samples': _req(1, 4), 'binder_length': _req(80, 150)})
    with pytest.raises(ValueError, match='exceeds native API'):
        _check_qualified_domain('pxdesign', spec, {'binder_length': _req(80, 300)})

def test_builtin_emission_ordinals_carry_the_parser_labels():
    from trex.methods.registry import MethodRegistry
    from trex.output_parsers import complexa
    registry = MethodRegistry.discover()
    for family in ('complexa_beam', 'complexa_best_of_n', 'complexa_fk_steering', 'complexa_mcts'):
        outputs = registry.get(family).outputs
        assert (outputs.emission_ordinal_supported, outputs.emission_ordinal_source, outputs.emission_ordinal_coverage) == (True, complexa.EMISSION_SOURCE, 'all_finals')
    assert registry.get('proteinmpnn_redesign').outputs.emission_ordinal_coverage == 'all_finals'
    assert registry.get('structure_refilter').outputs.emission_ordinal_supported is None

def test_bindcraft2_declares_its_refolded_csv_order_and_bad_declarations_fail():
    script = "import json\nfrom trex.methods.catalog import import_plugin\nadapter = import_plugin('trex_bindcraft2.adapter').create_adapter()\nparser = import_plugin('trex_bindcraft2.parser')\nprint(json.dumps({'decl': dict(adapter.emission_ordinal), 'label': parser.EMISSION_SOURCE}))\n"
    env = {**{k: v for (k, v) in os.environ.items() if not k.startswith('TREX_')}, 'PYTHONPATH': str(ROOT), 'PYTHONDONTWRITEBYTECODE': '1'}
    result = subprocess.run([sys.executable, '-c', script], cwd=str(ROOT), env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]
    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert out['decl'] == {'source': out['label'], 'coverage': 'finals_with_native_row'}
    assert out['label'] == 'bindcraft2_refolded_csv_row_order'
    from trex.methods.registry import _emission_fields
    from trex.methods.spec import MethodSpecError
    for bad in (True, {'source': 'x'}, {'source': '', 'coverage': 'all_finals'}, {'source': 'x', 'coverage': 'some'}):
        with pytest.raises(MethodSpecError):
            _emission_fields(bad)

def test_operator_stop_generation_cancels_unstarted_and_is_idempotent(tmp_path, bridge):
    (controller, candidate, _) = bridge
    ledger = controller.ledger
    batch_id = next(iter(ledger.read()['batches']))
    assert ledger.read()['batches'][batch_id]['dispatch_state'] == 'reserved'
    response = ledger.stop_generation(request_id='operator_stop_generation:x', evidence_sha256=digest('x'))
    state = ledger.read()
    assert state['scientific_stop_requested'] and response['cancelled_unstarted'] == [batch_id]
    assert state['batches'][batch_id]['dispatch_state'] == 'cancelled' and state['batches'][batch_id]['batch_sealed']
    revision = state['revision']
    assert ledger.stop_generation(request_id='operator_stop_generation:x', evidence_sha256=digest('x')) == response
    assert ledger.read()['revision'] == revision
    with pytest.raises(ValueError, match='reused'):
        ledger.stop_generation(request_id='operator_stop_generation:x', evidence_sha256=digest('y'))
    assert not ledger.barrier()['blocks_planning']

def test_tranche_operator_stop_generation_writes_a_receipt(bridge, capsys):
    import importlib.util
    (controller, _, _) = bridge
    spec = importlib.util.spec_from_file_location('tranche_operator', ROOT / 'scripts/tranche_operator.py')
    operator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(operator)
    root = controller.archive.root
    assert operator.main(['--archive-root', str(root), 'stop-generation', '--note', 'POST test']) == 0
    status = json.loads(capsys.readouterr().out)
    assert status['generation_stopped'] is True
    assert len(list((root / 'operator_receipts').glob('stop_generation_*.json'))) == 1
    assert operator.main(['--archive-root', str(root), 'stop-generation', '--note', 'again']) == 0
    assert len(list((root / 'operator_receipts').glob('stop_generation_*.json'))) == 1

@pytest.fixture
def bridge(tmp_path):
    return _bridge(tmp_path)

def _bridge(tmp_path):
    import time
    from trex.archive import Archive
    from trex.execution.tranche_controller import TrancheController
    from trex.output_identity import chain_sequences
    from trex.schemas import ActionCandidate, TargetConstraint
    from trex.tests.fixtures.tranche_controller import write_pdb
    pdb = tmp_path / 'parent.pdb'
    write_pdb(pdb)
    target_pdb = tmp_path / 'target.pdb'
    target_pdb.write_text(''.join((l for l in pdb.read_text().splitlines(True) if l.startswith('ATOM') and l[21] == 'A')) + 'END\n')
    target = TargetConstraint('target_frame_test', 'receptor', chain_ids=['A'])
    mapping = [{'pdb': ['A', n, '', aa], 'canonical': n} for (n, aa) in enumerate(['ALA', 'GLY', 'CYS'], 1)]
    config = {'schema': 'trex.tranche-controller', 'mode': 'fixed_qualification', 'total_gpu_h': 10.0, 'canonical_evaluation_attempt_cap_s': 60, 'target_profile': {'target_id': target.target_id, 'target_chains': ['A'], 'scope': 'fixture', 'structure_sha256': file_sha256(target_pdb), 'sequence_sha256': digest({'A': list(chain_sequences(target_pdb)['A'])}), 'residue_mapping': mapping, 'mapping_sha256': digest(mapping)}, 'evaluator_profile': {f'{k}_sha256': digest(k) for k in ['revision', 'weights', 'settings']}}
    archive = Archive(tmp_path / 'archive')
    controller = TrancheController(archive, target=target, target_pdb=target_pdb, config=config)
    controller.ledger.qualify_evaluator(receipt_sha256=digest('fixture_only'), healthy=True)
    candidate = ActionCandidate(candidate_id='g', parent_result_id=None, method_family='complexa_beam', config_delta={'resource_lease': {'max_worker_gpu_h': 0.1, 'lease_expires_at': time.time() + 600}}, hypothesis_refs=[])
    archive.append(candidate)
    controller.reserve_candidates([candidate], request_id='wave')
    return (controller, candidate, pdb)

@pytest.fixture
def staged_activation(tmp_path, monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    source = tmp_path / 'source'
    (source / 'trex').mkdir(parents=True)
    (source / 'trex' / 'fixture.py').write_text('# fixture only\n')
    method = _write(tmp_path / 'method.json', {'status': 'qualified', 'method_family': 'proteinmpnn_redesign', 'native_sources': {'trex/fixture.py': 'f'}, 'runtime_files': {'f': 'f'}})
    config = {'mode': production.PRODUCTION_MODE, 'total_gpu_h': 1.0, 'canonical_evaluation_attempt_cap_s': 90, 'campaign': {'capabilities': {'proteinmpnn_redesign': {'qualification_receipt': method['path'], 'qualification_sha256': method['sha256']}}, 'observation_protocols': {'L': {'kind': 'af2_refold'}}}}
    activation = {'schema': production.ACTIVATION_SCHEMA, 'status': 'draft', 'config_sha256': digest(config), 'runtime_source_profile': production.RUNTIME_SOURCE_PROFILE, 'source_files': production.source_files(source), 'launch': {'worker_gpus': ['0'], 'max_wall_h': 1.0, 'llm_model': 'm', 'enabled_families': ['proteinmpnn_redesign', 'structure_refilter']}, 'acceptance': {}}

    def freeze():
        config['production_activation'] = _write(tmp_path / 'activation.json', activation)
    freeze()
    return (config, activation, source, freeze)

def test_draft_activation_stage_never_authorizes_a_run(staged_activation, tmp_path):
    (config, activation, source, freeze) = staged_activation
    assert production.activation_report(config, source_root=source, stage='draft')['activation'] == activation
    with pytest.raises(ValueError, match='Missing reviewed production activation'):
        production.validate_activation(config, source_root=source)
    activation['status'] = production.REVIEWED_STATUS
    freeze()
    with pytest.raises(ValueError, match='draft'):
        production.activation_report(config, source_root=source, stage='draft')
    with pytest.raises(KeyError):
        production.validate_activation(config, source_root=source)
    activation['status'] = 'draft'
    activation['acceptance'] = {'af2_refold': _write(tmp_path / 'failed.json', {'status': 'failed'})}
    freeze()
    with pytest.raises(ValueError, match='Incomplete core acceptance'):
        production.activation_report(config, source_root=source, stage='draft')
    with pytest.raises(ValueError, match='stage'):
        production.activation_report(config, source_root=source, stage='approved')

def test_prepare_writes_a_frozen_draft_run_and_records_unavailable_methods(prepared_fixture):
    (run_prepare, calls, tmp_path) = prepared_fixture
    (code, run) = run_prepare('blocked_run')
    assert code == 3 and calls == ['draft']
    manifest = json.loads((run / 'run_manifest.json').read_text())
    assert manifest['status'] == 'draft_blocked' and len(manifest['approval_blockers']) == 4
    config = json.loads((run / 'controller_config.draft.json').read_text())
    assert config['mode'] == 'campaign_production' and config['total_gpu_h'] == 150.0
    assert config['evaluator_outage_consecutive_failures'] == 2
    assert config['campaign']['provider_limits'] == {'max_attempts': 400, 'max_output_tokens_per_call': 32768, 'max_prompt_bytes': 270000}
    assert set(config['campaign']['capabilities']) == {'complexa_beam'}
    assert 'no method qualification receipt' in config['campaign']['disabled_methods']['proteinmpnn_redesign']
    assert config['campaign']['observation_protocols'] == {'canonical_af2_structural_target_aligned': {'kind': 'af2_refold', 'qualified': True}}
    assert config['target_profile']['target_id'] == TARGET_ID
    activation = json.loads((run / 'activation.draft.json').read_text())
    assert activation['status'] == 'draft' and activation['acceptance'] == {}
    assert activation['config_sha256'] == digest({k: v for (k, v) in config.items() if k != 'production_activation'})
    assert activation['launch'] == {'worker_gpus': ['0', '1', '2', '3'], 'max_wall_h': 48.0, 'llm_model': 'claude-cli/claude-opus-5', 'enabled_families': ['complexa_beam', 'structure_refilter']}
    assert activation['source_files'] == production.source_files(run / 'source')
    assert not (run / 'controller_config.json').exists() and (not (run / 'activation.json').exists())
    launch = (run / 'launch.sbatch').read_text()
    assert not (run / 'post_export.sh').exists()
    assert 'module load "$TREX_CLAUDE_PROXY_MODULE"' in launch and '#SBATCH --gres=gpu:h100:4' in launch
    assert 'proxy/default' not in launch
    assert (run / 'logs').is_dir()
    assert '#SBATCH --time=2-00:00:00' in launch and f'--output={run}/logs/' in launch
    assert launch.index('verify-run') < launch.index('trex.cli design')
    runtime = (run / 'runtime.env').read_text()
    assert f"TREX_REPO_ROOT={run / 'source'}" in runtime
    campaign = yaml.safe_load((run / 'campaign.yaml').read_text().split('\n', 2)[2])
    assert campaign['run']['worker_gpus'] == ['0', '1', '2', '3'] and campaign['run']['max_wall_hours'] == 48.0
    assert campaign['llm']['binary'] == '/opt/claude' and campaign['backends']['repo_root'] == str(run / 'source')
    assert campaign['execution']['tranche_config_path'] == str(run / 'controller_config.json')
    values = json.loads((run / 'operational_values.json').read_text())['values']
    assert values['evaluator_outage_consecutive_failures'] == 2
    assert values['provider_limits'] == config['campaign']['provider_limits']
    assert values['evaluation_tranche_size'] == 1 and values['optional_proton'] is None
    report = production.activation_report(config, source_root=run / 'source', stage='draft')
    assert report['core_methods'] == ['complexa_beam']
    with pytest.raises(ce.PrepareError, match='draft_blocked'):
        ce.approve(SimpleNamespace(run=run, reviewer='fixture-reviewer', note=None))

def test_prepare_then_explicit_review_activates_only_that_run(prepared_fixture):
    (run_prepare, calls, tmp_path) = prepared_fixture
    # Acceptance receipts are bound to a tested controller config: a first draft of the same campaign.
    (code, draft) = run_prepare('tested_run')
    assert code == 3
    calls.clear()
    passed = scoped_acceptance(tmp_path, json.loads((draft / 'controller_config.draft.json').read_text()), root=draft / 'source')
    profile = get_profile('opus5_32k_medium')
    provider = _write(tmp_path / 'provider.json', {'schema': ce.PROVIDER_RECEIPT_SCHEMA, 'status': 'complete', 'requested_model': 'claude-opus-5', 'resolved_model': 'claude-opus-5', 'requested_effort': profile.effort, 'llm_profile': profile.name, 'llm_profile_sha256': profile.as_record()['profile_sha256']})
    (code, run) = run_prepare('ready_run', extra={'acceptance': passed, 'llm_provider': provider})
    assert code == 0
    with pytest.raises(ValueError, match='not approved'):
        ce.drain(SimpleNamespace(run=run, worker_gpus='0', max_wall_h=1.0))
    for reviewer in ('', 'auto', 'a b'):
        with pytest.raises(ce.PrepareError, match='reviewer'):
            ce.approve(SimpleNamespace(run=run, reviewer=reviewer, note=None))
    assert ce.approve(SimpleNamespace(run=run, reviewer='fixture-reviewer', note='fixture run')) == 0
    assert calls == ['draft', 'approved', 'launch']
    activation = json.loads((run / 'activation.json').read_text())
    assert activation['status'] == production.REVIEWED_STATUS and activation['review']['reviewer'] == 'fixture-reviewer'
    config = json.loads((run / 'controller_config.json').read_text())
    draft = json.loads((run / 'controller_config.draft.json').read_text())
    assert {k: v for (k, v) in config.items() if k != 'production_activation'} == {k: v for (k, v) in draft.items() if k != 'production_activation'}
    assert production.validate_activation(config, source_root=run / 'source')['status'] == production.REVIEWED_STATUS
    approval = ce._check_approval(run, json.loads((run / 'run_manifest.json').read_text()))
    assert approval['approved_by'] == 'fixture-reviewer'
    with pytest.raises(ce.PrepareError, match='already approved'):
        ce.approve(SimpleNamespace(run=run, reviewer='fixture-reviewer', note=None))
    (run / 'campaign.yaml').write_text((run / 'campaign.yaml').read_text() + '# edited\n')
    with pytest.raises(ValueError, match='changed'):
        ce._check_approval(run, json.loads((run / 'run_manifest.json').read_text()))

@pytest.mark.slow
def test_prepare_fails_closed_before_writing(prepared_fixture, tmp_path, definition):
    (run_prepare, _, _) = prepared_fixture
    # The CD45 YAML supplies the run shape and derives the worker budget; the provider ceiling stays a required launch parameter.
    with pytest.raises(ce.PrepareError, match='budget missing'):
        run_prepare('no_budget', **{'--provider-max-attempts': None})
    assert not (tmp_path / 'runs' / 'no_budget').exists()
    with pytest.raises(ce.PrepareError, match='no receipt-backed core method'):
        run_prepare('no_core', extra={'methods': {}})
    assert json.loads((tmp_path / 'runs/no_core/prepare_report.json').read_text())['status'] == 'failed'
    assert not (tmp_path / 'runs/no_core/launch.sbatch').exists()
    (code, run) = run_prepare('existing')
    with pytest.raises(ce.PrepareError, match='already exists'):
        run_prepare('existing')
    profile = tmp_path / 'bad.env'
    profile.write_text('TREX_CAMPAIGN_GOAL_PROFILE=structural_campaign\n')
    registry = _registry(tmp_path, definition, methods={})
    config = {'--config': str(definition.yaml_path)}
    with pytest.raises(ce.PrepareError, match='run-owned'):
        ce.prepare(_prepare_args(tmp_path / 'runs' / 'bad_profile', registry, profile, **config))
    with pytest.raises(ce.PrepareError, match='production runs live under'):
        args = _prepare_args(tmp_path / 'runs' / 'not_dry', registry, profile, **config)
        args.dry_run = False
        ce.prepare(args)

@pytest.mark.slow
def test_method_receipt_binds_campaign_identities_and_campaign_length(tmp_path, monkeypatch):
    definition = cd45_with(tmp_path, ['complexa_beam', 'pxdesign'])
    monkeypatch.setattr(ce, 'check_evaluator', lambda ref, defn, **kw: {'report': ref, 'profile': EVALUATOR})
    report = _write(tmp_path / 'report.json', {'fixture': True})
    passed = _write(tmp_path / 'run_result.json', {'status': 'passed'})
    params_px = _write(tmp_path / 'params_px.json', {'num_samples': _opt(1, 500), 'binder_length': _req(50, 150)})
    bound = _write(tmp_path / 'bound.json', {'kind': 'qualified_exact_parameter_bound', 'parameter': 'return_topk', 'default': 5})
    runtime = _write(tmp_path / 'runtime.json', {'runtime': 1})

    def run(**overrides):
        values = dict(config=definition.yaml_path, family='pxdesign', evaluator_report=report['path'], status='qualified', native_parameters=params_px['path'], output_bound=bound['path'], control_support=None, length_domain=None, evidence=[passed['path']], runtime_file=[runtime['path']], scope=None, reviewer='fixture-reviewer', rationale='fixture evidence only', out=tmp_path / 'out' / f"{len(list(tmp_path.glob('out/*')))}.json")
        values.update(overrides)
        assert ce.method_receipt(SimpleNamespace(**values)) == 0
        return json.loads(Path(values['out']).read_text())
    receipt = run()
    assert receipt['official_default_containment'] == {'status': 'contained', 'problems': []}
    assert receipt['target_profile_sha256'] == digest(ce.build_target_profile(definition))
    assert receipt['evaluator_profile_sha256'] == digest(EVALUATOR) and receipt['status'] == 'qualified'
    assert any((n.startswith('plugins/trex-pxdesign/') for n in receipt['native_sources']))
    assert not any((n.startswith('plugins/trex-bindcraft2/') for n in receipt['native_sources']))
    assert receipt['source_closure']['algorithm'] == 'trex.closure.v1'
    for name in ('trex/native/launch.py', 'trex/methods/adapters.py', 'trex/methods/worker.py'):
        assert receipt['native_sources'][name] == file_sha256(ROOT / name)
    assert 'trex/controller.py' not in receipt['native_sources']
    rows = ce.select_methods(definition, {'methods': {'pxdesign': _write(tmp_path / 'r.json', receipt)}}, target_profile=ce.build_target_profile(definition), evaluator={'profile': EVALUATOR}, source_root=ROOT)
    assert rows['pxdesign']['status'] == 'selected', rows['pxdesign']['reason']
    with pytest.raises(ce.PrepareError, match='evidence'):
        run(evidence=[])
    with pytest.raises(ce.PrepareError, match='passed'):
        run(evidence=[_write(tmp_path / 'failed.json', {'status': 'failed'})['path']])
    with pytest.raises(ce.PrepareError, match='reviewer'):
        run(reviewer='')
    with pytest.raises(ce.PrepareError, match='not a candidate'):
        run(family='boltzgen')
    narrow = _write(tmp_path / 'narrow_beam.json', {'batch_size': _opt(1, 4)})['path']
    only = run(family='complexa_beam', status='qualification_only', evidence=[], native_parameters=narrow)
    assert only['status'] == 'qualification_only' and only['evidence'] == []
    assert only['official_default_containment']['status'] == 'not_contained'
    with pytest.raises(ce.PrepareError, match="qualified receipt's domain must contain"):
        run(family='complexa_beam', native_parameters=narrow)
