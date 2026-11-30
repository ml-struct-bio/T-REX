"""CPU contract fixtures, never production GPU qualification evidence."""
from dataclasses import replace
import importlib
import json
from pathlib import Path
import subprocess
import sys
import types

import pytest

from trex.archive import Archive
from trex.backend_contracts import digest, file_hash, qualification_checks
from trex.backend_extensions import (backend_extension_provenance, clear_backend_adapter_cache,
                                     load_backend_adapters, validate_backend_adapter)
from trex.backend_manifest import adapter_from_manifest, load_manifest
from trex.capability_registry import default_registry
from trex.methods.catalog import definition_for, load_definition, LEGACY_PROVIDERS
from trex.methods.evidence import evaluation_feedback
from trex.output_parsers import ParserContext
from trex.scaffold import main
from trex.schemas import ResultRecord
from trex.tests.fixtures.backend_manifest import context, hooks
from trex.tests.fixtures.evidence_methods import record

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def registry_isolation(monkeypatch):
    monkeypatch.setenv('TREX_DISABLE_ENTRYPOINT_BACKENDS', '1')
    monkeypatch.setenv('TREX_BACKEND_PLUGINS', '')
    clear_backend_adapter_cache()
    yield
    clear_backend_adapter_cache()


@pytest.fixture
def definition(tmp_path):
    package = tmp_path / 'plugins' / 'trex-demo-method'
    assert main(['init', '--family', 'demo_method', '--executable', 'native-tool',
                 '--out-dir', str(package), '--package', '--qualified']) == 0
    return package / 'src' / 'trex_demo_method' / 'method.json'


def identity(_setup):
    return {'unit_test_fixture_only': True, 'runtime_pin': 'synthetic-v1'}


def qualified_adapter(definition):
    return adapter_from_manifest(definition, **hooks(), runtime_identity=identity)


def receipt(adapter, tmp_path, monkeypatch):
    evidence = tmp_path / 'fixture-evidence.txt'
    evidence.write_text('Synthetic CPU contract fixture, not a model run.\n')
    path = tmp_path / 'fixture-qualification.json'
    path.write_text(json.dumps({
        'schema': 'trex.backend-qualification.v1', 'status': 'passed',
        'family': 'demo_method', 'identity_sha256': digest(adapter.qualification_identity()),
        'checks': dict.fromkeys(qualification_checks(adapter.capability.role), True),
        'evidence_files': {str(evidence): file_hash(evidence)},
    }))
    monkeypatch.setenv('TREX_DEMO_METHOD_QUALIFICATION', str(path))
    return path, evidence


def test_package_scaffold_is_importable_and_fails_closed(definition, monkeypatch):
    assert (definition.parents[2] / 'pyproject.toml').is_file()
    assert load_manifest(definition)[0]['schema'] == 'trex.backend-manifest.v2'
    monkeypatch.syspath_prepend(str(definition.parents[1]))
    monkeypatch.setenv('TREX_BACKEND_PLUGINS', 'trex_demo_method.adapter:ADAPTER')
    try:
        adapter = load_backend_adapters(refresh=True)['demo_method']
        assert adapter.capability.preflight()[0] is False
        assert adapter.prepare_qualification is not None
        assert default_registry().get('demo_method').allowed_params == {'num_designs': (1, 4)}
    finally:
        sys.modules.pop('trex_demo_method.adapter', None)
        sys.modules.pop('trex_demo_method', None)


def test_default_package_scaffold_runs_uncertified_and_copies_the_license(tmp_path):
    package = tmp_path / 'plugins' / 'trex-demo-method'
    assert main(['init', '--family', 'demo_method', '--executable', 'native-tool',
                 '--out-dir', str(package), '--package']) == 0
    manifest = package / 'src' / 'trex_demo_method' / 'method.json'
    data = load_manifest(manifest)[0]
    assert data['schema'] == 'trex.backend-manifest.v1' and 'qualification' not in data
    assert (package / 'LICENSE').read_bytes() == (ROOT / 'LICENSE').read_bytes()
    assert 'runtime_identity' not in (manifest.parent / 'adapter.py').read_text()
    adapter = adapter_from_manifest(manifest, **hooks())
    assert adapter.prepare_qualification is None and adapter.qualification_identity is None
    ctx = context(tmp_path)
    adapter.build_command(ctx)  # no qualification receipt needed in an ordinary campaign


def test_qualified_option_requires_package(tmp_path, capsys):
    assert main(['init', '--family', 'plain_method', '--executable', 'native-tool',
                 '--out-dir', str(tmp_path / 'x'), '--qualified']) != 0
    assert '--qualified applies only with --package' in capsys.readouterr().err


def test_missing_receipt_blocks_production_not_operator_preparation(definition, tmp_path):
    adapter = qualified_adapter(definition)
    ctx = context(tmp_path)
    assert adapter.capability.preflight()[0] is False
    with pytest.raises(ValueError, match='qualification receipt'):
        adapter.build_command(ctx)
    assert not ctx.output_root.exists()
    command = adapter.prepare_qualification(ctx)
    snapshot = json.loads((command.output_dir / 'trex_method_manifest.json').read_text())
    assert snapshot['qualification']['status'] == 'qualification_smoke'
    # LLM settings cannot activate the operator-only preparation path.
    ctx = replace(ctx, output_root=tmp_path / 'bad', candidate=replace(
        ctx.candidate, config_delta={'qualification_smoke': True}))
    with pytest.raises(ValueError, match='settings'):
        adapter.prepare_qualification(ctx)


def test_receipt_is_bound_to_runtime_and_retained_evidence(definition, tmp_path, monkeypatch):
    adapter = qualified_adapter(definition)
    path, evidence = receipt(adapter, tmp_path, monkeypatch)
    assert adapter.capability.preflight()[0] is True
    ctx = context(tmp_path)
    command = adapter.build_command(ctx)
    snapshot = json.loads((command.output_dir / 'trex_method_manifest.json').read_text())
    assert snapshot['qualification']['receipt_sha256'] == file_hash(path)
    evidence.write_text('changed')
    assert adapter.capability.preflight()[0] is False
    with pytest.raises(ValueError, match='evidence changed'):
        adapter.build_command(replace(ctx, output_root=tmp_path / 'second'))


@pytest.mark.parametrize('defect', ['identity', 'checks', 'family'])
def test_invalid_receipt_never_qualifies(definition, tmp_path, monkeypatch, defect):
    adapter = qualified_adapter(definition)
    path, _ = receipt(adapter, tmp_path, monkeypatch)
    data = json.loads(path.read_text())
    if defect == 'identity':
        data['identity_sha256'] = '0' * 64
    elif defect == 'checks':
        data['checks']['archive_replay'] = False
    else:
        data['family'] = 'another_method'
    path.write_text(json.dumps(data))
    assert adapter.capability.preflight()[0] is False


def test_support_limits_and_helper_source_changes_fail_closed(definition, tmp_path, monkeypatch):
    helper = definition.parent / 'native_helpers.py'
    helper.write_text('PROTOCOL = 1\n')
    adapter = qualified_adapter(definition)
    receipt(adapter, tmp_path, monkeypatch)
    ctx = context(tmp_path)
    with pytest.raises(ValueError, match='chain count'):
        adapter.build_command(replace(ctx, target=replace(ctx.target, chain_ids=['A', 'B'])))
    assert not ctx.output_root.exists()
    helper.write_text('PROTOCOL = 2\n')
    assert adapter.capability.preflight()[0] is False
    with pytest.raises(ValueError, match='changed'):
        adapter.prepare_qualification(ctx)


def test_new_evaluator_enters_registry_archive_and_evidence_without_core_names(definition, tmp_path, monkeypatch):
    data = json.loads(definition.read_text())
    data.update(role='refilter', evidence_kind='independent_evaluation')
    definition.write_text(json.dumps(data))
    adapter = qualified_adapter(definition)
    validate_backend_adapter(adapter)
    module = types.ModuleType('fixture_evaluation_backend')
    module.ADAPTER = adapter
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv('TREX_BACKEND_PLUGINS', module.__name__ + ':ADAPTER')
    assert default_registry().get('demo_method').requires_parent_pdb
    source = record('one', method_family='demo_method', metrics={'demo_method_score': .7},
                    parent_ids=['launch1', 'parent1'])
    archive = Archive(tmp_path / 'archive')
    archive.append(source)
    rows = list(archive.iter_records(ResultRecord))
    result = evaluation_feedback(rows)
    assert result['protocols'][0]['family'] == 'demo_method'
    assert result['protocols'][0]['verified_sequence_count'] == 1
    assert result['protocols'][0]['recorded_gpu_h'] == source.gpu_h
    assert 'allocation_credit' not in result


@pytest.mark.parametrize('family', LEGACY_PROVIDERS)
def test_bundled_metadata_and_legacy_factories_agree(family):
    from trex.methods import adapters
    definition = definition_for(family)
    adapter = adapters.create_adapter(definition)
    legacy = getattr(adapters, family)()
    validate_backend_adapter(adapter)
    assert adapter.capability.allowed_params == legacy.capability.allowed_params
    assert definition.manifest.resolve().is_relative_to((ROOT / 'plugins').resolve())
    assert load_definition(definition.provider, family).source_hash() == definition.source_hash()
    assert adapter.capability.role == definition.spec['role']
    assert adapter.target_support == definition.spec['target_support']
    assert adapter.prepare_qualification is not None


def test_native_worker_no_longer_dispatches_by_family_name():
    source = (ROOT / 'trex/methods/worker.py').read_text()
    main_source = source[source.index('def main('):]
    assert 'definition.run(root, launch)' in main_source
    assert 'elif stage ==' not in main_source


def test_guideflip_objective_profiles_are_explicit_and_keep_target_frame_input(tmp_path):
    from trex.methods.catalog import import_plugin
    native = import_plugin('trex_guideflip.native')
    definition = definition_for('guideflip')
    assert definition.spec['work_budget']['parameters'] == ['num_designs']
    assert set(definition.spec['parameters']['objective_profile']['values']) == set(native.OBJECTIVE_PROFILES)
    (tmp_path / 'target.pdb').write_text('fixture')
    base = {'target': {'file': 'target.pdb', 'chain': 'A'},
            'hotspots_author': ['A370', 'A433'], 'length_range': [80, 80],
            'count': 1, 'runtime': {'guideflip_validation_protocol': 'af2_esmfold2_v1'}}
    for profile, overrides in native.OBJECTIVE_PROFILES.items():
        launch = {**base, 'search_parameters': {'objective_profile': profile},
                  'protocol': {'search_parameters': {'objective_profile': profile}}}
        settings = native.guideflip_settings(tmp_path, launch)
        assert settings['config'] == overrides
        assert settings['hotspot'] == 'A370,A433'
        assert settings['rm_target'] is False
        assert settings['filters']['af2']['enabled'] is True
        assert settings['filters']['af3']['enabled'] is False
    with pytest.raises(ValueError, match='differs'):
        native.guideflip_settings(tmp_path, {**launch,
            'protocol': {'search_parameters': {'objective_profile': 'native_v1'}}})
    with pytest.raises(ValueError, match='Unknown'):
        native.guideflip_settings(tmp_path, {**launch,
            'search_parameters': {'objective_profile': 'unreviewed'}})


def test_guideflip_objective_profiles_require_matching_gpu_receipts(tmp_path):
    from trex.methods.catalog import import_plugin
    plugin = import_plugin('trex_guideflip.adapter')
    base = {key: 'same-pin' for key in ('plugin_source_sha256', 'integration_sha256',
            'environment_sha256', 'asset_digest', 'adapter_sha256', 'worker_sha256')}
    baseline = tmp_path / 'base.json'
    baseline.write_text(json.dumps(base))
    runtime = {'gpu_qualification': str(baseline)}
    with pytest.raises(ValueError, match='individual GPU qualifications'):
        plugin.validate_dependencies(runtime, True)
    receipts = {}
    for profile in plugin.OBJECTIVE_PROFILES:
        path = tmp_path / f'{profile}.json'
        report_path = tmp_path / f'{profile}.report.json'
        report_path.write_text(json.dumps({
            'status': 'passed', 'config_delta': {'objective_profile': profile},
            'stages': [{}, {}, {}], 'route': {'qualified_lineages': 1},
            'independent_result_ids': ['independent'],
        }))
        path.write_text(json.dumps({**base, 'status': 'passed', 'family': 'guideflip',
                                    'objective_profile': profile,
                                    'evidence_report': str(report_path),
                                    'evidence_report_sha256': file_hash(report_path)}))
        receipts[profile] = str(path)
    runtime['guideflip_profile_qualifications'] = receipts
    plugin.validate_dependencies(runtime, True)
    path = tmp_path / 'prior_favored_v1.json'
    altered = json.loads(path.read_text())
    altered['plugin_source_sha256'] = 'changed'
    path.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match='lacks matching'):
        plugin.validate_dependencies(runtime, True)


def test_guideflip_profile_reaches_hashed_launch_without_changing_hotspots(tmp_path, monkeypatch):
    from trex.methods import adapters
    from trex.methods.contracts import digest
    from trex.tests.fixtures.evidence_methods import candidate
    monkeypatch.setattr(adapters, 'check_runtime', lambda *a, **k: (
        {'repo': str(tmp_path), 'python': sys.executable,
         'revision': '6fbb2fd48af208e2adc92901c90a97cbcd9cf252',
         'guideflip_validation_protocol': 'af2_esmfold2_v1'}, 'fixture-assets'))
    monkeypatch.setattr(adapters, 'environment_hash', lambda _: 'fixture-env')
    monkeypatch.setattr(adapters, 'integration_hash', lambda: 'fixture-integration')
    adapter = adapters.guideflip()
    protocols = []
    for profile in ('native_v1', 'interface_confidence_v1', 'prior_favored_v1'):
        folder = tmp_path / profile
        folder.mkdir()
        ctx = context(folder)
        ctx = replace(ctx, candidate=candidate('guideflip', candidate_id=profile,
            config_delta={'objective_profile': profile}))
        command = adapter.prepare_qualification(ctx)
        launch = json.loads((command.output_dir / 'launch.json').read_text())
        assert launch['hotspots_author'] == ['A370', 'A433']
        assert launch['search_parameters'] == {'objective_profile': profile}
        assert launch['protocol']['search_parameters'] == launch['search_parameters']
        assert launch['protocol_sha256'] == digest(launch['protocol'])
        protocols.append(launch['protocol_sha256'])
    assert len(set(protocols)) == 3
    invalid = tmp_path / 'invalid'
    invalid.mkdir()
    ctx = replace(context(invalid), candidate=candidate('guideflip',
        config_delta={'objective_profile': 'unreviewed'}))
    with pytest.raises(ValueError, match='Unreviewed method setting'):
        adapter.prepare_qualification(ctx)


def test_plugin_registration_does_not_import_model_libraries(monkeypatch):
    code = '''
import sys
from trex.methods.adapters import esmfold2_full, esmfold2_fast, esmfold2_design, guideflip, protenix_v2
for factory in (esmfold2_full, esmfold2_fast, esmfold2_design, guideflip, protenix_v2):
    factory()
assert not ({'torch', 'jax', 'esm', 'protenix', 'guideflip'} & sys.modules.keys())
'''
    subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True)


def test_provenance_handles_partial_command_callbacks(monkeypatch):
    monkeypatch.setenv('TREX_BACKEND_PLUGINS', 'trex.methods.adapters:esmfold2_full')
    rows = backend_extension_provenance()
    assert rows[0]['family'] == 'esmfold2_full'
    assert rows[0]['plugin_source_sha256'] == definition_for('esmfold2_full').source_hash()


def test_methods_check_reports_an_uninstalled_provider_package(monkeypatch, capsys):
    """An installed wheel has no checkout plugins/ tree; `trex-methods check` stays structured."""
    from trex.methods import catalog, cli

    def not_installed(module):
        package = module.split('.')[0]
        raise ModuleNotFoundError(f"No module named '{package}'", name=package)

    monkeypatch.setattr(catalog, 'import_plugin', not_installed)
    assert cli.main(['check', 'esmfold2_full']) == 1
    assert json.loads(capsys.readouterr().out) == {
        'family': 'esmfold2_full', 'ok': False, 'message': "ModuleNotFoundError: No module named 'trex_esmfold2'"}
