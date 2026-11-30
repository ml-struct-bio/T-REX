"""Preparation regressions; these CPU fixtures do not qualify native/provider work."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from trex import campaign_entry as ce
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa: F401


def test_generic_output_root_is_explicit_and_legacy_root_is_unchanged(tmp_path):
    root = tmp_path / 'GLP1R' / '02_campaigns'
    root.mkdir(parents=True)
    run = root / 'glp-core3'
    assert ce._run_directory(run.name, runs_root=root, run_root=None,
                             dry_run=False, production_root=root) == run
    for wrong in (tmp_path / run.name, root / 'wrong-id'):
        with pytest.raises(ce.PrepareError):
            ce._run_directory(run.name, runs_root=None, run_root=wrong,
                              dry_run=False, production_root=root)
    with pytest.raises(ce.PrepareError, match='production runs live'):
        ce._run_directory(run.name, runs_root=root, run_root=None, dry_run=False)
    run.mkdir()
    with pytest.raises(ce.PrepareError, match='already exists'):
        ce._run_directory(run.name, runs_root=root, run_root=None,
                          dry_run=False, production_root=root)


def test_root_symlink_cannot_redirect_outside_configured_root(tmp_path):
    root = tmp_path / 'declared'; root.mkdir()
    elsewhere = tmp_path / 'elsewhere'; elsewhere.mkdir()
    (root / 'redirect').symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(ce.PrepareError, match='production runs live'):
        ce._run_directory('run-id', runs_root=root / 'redirect', run_root=None,
                          dry_run=False, production_root=root)


def test_external_legacy_context_is_frozen_and_hash_checked(target_campaign, tmp_path):
    from dataclasses import replace
    from trex.campaign.definition_resolution import launch_values
    from trex.tests.fixtures.campaign_definition_resolution import args
    definition = ce.load_definition(target_campaign())
    # Exercise the writer on an external authoring context (no resolved_parts);
    # a generic controller is neither relabelled nor activated.
    template = dict(definition.template); template.pop('resolved_parts')
    definition = replace(definition, template=template)
    run = tmp_path / 'run'; run.mkdir()
    (run / ce.FILES['target_constraint']).write_text(definition.constraint_path.read_text())
    launch = ce.parse_launch(**launch_values(definition, args())[0])
    path = ce.write_run_campaign(definition, run, source_root=ce.REPO_ROOT,
        launch=launch, families=['complexa_beam', 'structure_refilter'], claude_binary='/opt/claude')
    frozen = Path(yaml.safe_load(path.read_text())['memory']['target_context_path'])
    assert frozen == run / ce.FILES['target_context']
    assert frozen.read_bytes() == definition.context_path.read_bytes()
    manifest = {'files': {'target_context': ce._ref(frozen)}}
    frozen.write_text('{}')
    assert ce._manifest_files_unchanged(run, manifest)


def test_generic_observation_preserves_evaluator_registration_not_method_selection(tmp_path, monkeypatch):
    from trex.methods.registry import MethodRegistry
    family = 'test_evaluator'
    protocol = 'test_observation'
    provider = SimpleNamespace(kind='backend', provider='trex_test.adapter:full',
                               plugin_package='trex-test')
    registry = SimpleNamespace(observations={protocol: SimpleNamespace(
        evaluation=SimpleNamespace(evaluator_family=family, execution_family='test_observation_backend'))},
        require=lambda key: SimpleNamespace(provider=provider) if key == family else None)
    monkeypatch.setattr(MethodRegistry, 'discover', lambda: registry)
    (tmp_path / 'plugins' / 'trex-test' / 'src').mkdir(parents=True)
    definition = SimpleNamespace(methods={}, template={'resolved_parts': {}, 'observations': {
        protocol: {'provider': 'trex_test.observation:backend', 'plugin_packages': ['trex-test']}}})
    rows = {}
    env = ce.plugin_environment(definition, rows, {protocol: {'status': 'configured'}}, tmp_path)
    assert env['TREX_BACKEND_PLUGINS'].split(',') == [
        'trex_test.observation:backend', 'trex_test.adapter:full']
    assert rows == {} and definition.methods == {}  # not a generator-selection change
    disabled = ce.plugin_environment(definition, rows, {protocol: {'status': 'unavailable'}}, tmp_path)
    assert disabled['TREX_BACKEND_PLUGINS'] == ''
    definition.template.pop('resolved_parts')
    legacy = ce.plugin_environment(definition, rows, {protocol: {'status': 'configured'}}, tmp_path)
    assert legacy['TREX_BACKEND_PLUGINS'] == 'trex_test.observation:backend'
