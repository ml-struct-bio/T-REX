"""Current method registry, resolver, receipt, and timeout contracts.

Synthetic receipts and plugins do not qualify native methods or provider calls.
"""
from trex.decision_rule_profiles import a5x_decision_rules
import copy
import hashlib
import json
import os
import pickle
import subprocess
import sys
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace
import pytest
from trex import capability_registry, campaign_contract
from trex.backend_extensions import clear_backend_adapter_cache
from trex.capability_registry import compute_eval_budget, default_registry, eval_budget_cap
from trex.tests.fixtures.capability_views import family_eval_budget_schema_for_prompt, family_params_schema_for_prompt
from trex.execution import campaign_runtime as runtime
from trex.execution import production
from trex.identity import digest
from trex.methods import resolve as resolve_module
from trex.tests.fixtures.method_views import l_reservation_quota
from trex.methods.registry import MethodRegistry, method_card_catalog
from trex.methods.resolve import CampaignMethods, MethodAllowlistError, RESOLVED_METHODS_FILE, ReceiptVerifier, effective_timeout, resolve
from trex.methods.spec import DuplicateMethodError, FrozenMap, MethodCollisionError, MethodSpecError, ParameterDomain, UnknownMethodError, canonical_digest, freeze, thaw
from trex.proton.profiles import FROZEN_SHA256
from trex.tests.fixtures.methods_registry_and_resolver import (  # noqa: F401
    ROOT,
    sha,
    clean_plugins,
    CONTROLS,
    _int,
    _exact,
    RECEIPTS,
    write_receipt,
    make_adapter,
    profile_env,
    _campaign,
)


PLUGIN = 'trex.tests.fixtures.wp_g_dummy_plugin'
PLUGINS = 'trex.proton.adapter:backend,trex_rfdiffusion3.adapter:create_adapter,trex_pxdesign.adapter:create_adapter,trex_esmfold2.adapter:design'
HEAVY = {'torch', 'jax', 'jaxlib', 'tensorflow', 'cupy', 'pycuda', 'numba'}

@pytest.mark.parametrize('env', [{}, {'TREX_CAMPAIGN_GOAL_PROFILE': 'target_frame_campaign'}, {'TREX_CAMPAIGN_GOAL_PROFILE': 'structural_campaign'}, {'TREX_OFFICIAL_BINDER_DEFAULTS': '1'}, {'TREX_OFFICIAL_BINDER_DEFAULTS': '1', 'plugins': PLUGINS}, {'TREX_METHOD_SEARCH_PROFILE': 'core_method_search', 'plugins': PLUGINS}, {'TREX_ADAPTIVE_TIMEOUT': '1'}, {'TREX_WORKER_TIMEOUT_S': '{"complexa_mcts": 2400, "rfdiffusion3": 600}', 'plugins': PLUGINS}])
def test_registry_views_match_legacy_tables(monkeypatch, clean_plugins, env):
    env = dict(env)
    plugins = env.pop('plugins', '')
    monkeypatch.delenv('TREX_CAMPAIGN_GOAL_PROFILE', raising=False)
    clean_plugins(plugins, entrypoints=not plugins, **env)
    from trex import controller
    legacy = default_registry()
    registry = MethodRegistry.discover()
    view = registry.capability_registry()
    assert view.capabilities == legacy.capabilities and list(view.capabilities) == list(legacy.capabilities)
    (params, budgets) = (family_params_schema_for_prompt(legacy), family_eval_budget_schema_for_prompt(legacy))
    for (family, spec) in registry.specs.items():
        bounds = {k: list(d.to_legacy()) if d.kind == 'range' else d.to_legacy() for (k, d) in spec.parameters.search_bounds.items()}
        assert bounds == params[family]
        assert spec.budget.cap == eval_budget_cap(family)
        assert spec.budget.default_budget == compute_eval_budget(family, {})
        if family in budgets:
            assert budgets[family]['formula'] == spec.budget.formula
            assert budgets[family]['cap'] == spec.budget.cap
            assert budgets[family]['defaults_when_key_omitted'] == thaw(spec.budget.defaults)
            assert budgets[family]['default_budget'] == spec.budget.default_budget
        timeout = effective_timeout(family, spec)
        assert timeout['effective_s'] == controller._resolve_worker_hard_ceiling_seconds(family)
        if family == 'complexa_mcts' and 'TREX_WORKER_TIMEOUT_S' in env:
            assert timeout == {'effective_s': 2400.0, 'default_s': 9000, 'origin': 'campaign_override:TREX_WORKER_TIMEOUT_S'}
    assert registry.fingerprint == MethodRegistry.discover().fingerprint
    assert len({spec.fingerprint for spec in registry.specs.values()}) == len(registry.specs)

def test_native_manifest_and_adapter_metadata_are_absorbed_not_copied(clean_plugins):
    from trex.backend_manifest import load_manifest
    from trex.backend_extensions import load_backend_adapters
    clean_plugins(PLUGINS, entrypoints=False)
    registry = MethodRegistry.discover()
    adapters = load_backend_adapters()
    rfd3 = registry.get('rfdiffusion3')
    (_, ranges, defaults, integers) = load_manifest(adapters['rfdiffusion3'].native_definition.manifest)
    assert {k: d.to_legacy() for (k, d) in rfd3.parameters.native_api.items()} == ranges
    assert thaw(rfd3.parameters.start_values) == defaults and rfd3.parameters.integer_params == integers
    assert rfd3.provider.native_revision == '0932f1cb165ae7d413c11b1a7acc04ee31758817'
    assert rfd3.provider.native_provider == 'trex_rfdiffusion3.adapter:definition'
    assert rfd3.inputs.length_range == (10, 250) and rfd3.outputs.evidence_kind == 'native_diagnostic'
    assert rfd3.resources.hard_ceiling_s == adapters['rfdiffusion3'].hard_ceiling_seconds
    assert rfd3.card.card_sha256 == registry.card('rfdiffusion3').card_sha256
    proton = registry.get('proton_pottsmpnn_redesign')
    assert proton.role == 'seq_redesign' and proton.inputs.requires_parent_pdb
    assert proton.provider.package_root == 'trex/proton' and proton.provider.plugin_package is None
    boltzgen = registry.get('boltzgen')
    assert boltzgen is None
    assert registry.require('canonical_af2_binder_aligned').role == 'observation'
    assert registry.require('canonical_af2_binder_aligned').evaluation.rmsd_definition == 'binder_cofold_self_aligned_CA_RMSD_A'
    assert registry.legacy_aliases['guideflip'] == 'trex_guideflip.adapter:definition'

def test_registry_import_and_discovery_pull_no_heavy_dependencies():
    code = f"import json, sys\nfrom trex.methods.registry import MethodRegistry\nfrom trex.methods.resolve import CampaignMethods, resolve\nregistry = MethodRegistry.discover()\nresolve(registry, CampaignMethods.from_tranche_config({{'campaign': {{'capabilities': {{'complexa_beam': {{'qualification_receipt': 'r', 'qualification_sha256': 's'}}}}}}}}, goal_profile='target_frame_campaign')).document()\naliases = sorted({{'trex_guideflip', 'trex_protenix'}} & set(sys.modules))\nprint(json.dumps([sorted({{m.split('.')[0] for m in sys.modules}} & set({sorted(HEAVY)!r})), aliases]))\n"
    env = {**os.environ, 'PYTHONPATH': str(ROOT), 'PYTHONDONTWRITEBYTECODE': '1', 'TREX_BACKEND_PLUGINS': PLUGINS, 'TREX_DISABLE_ENTRYPOINT_BACKENDS': '1'}
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env, timeout=300, cwd=str(ROOT))
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == [[], []]

def test_specs_and_nested_metadata_are_immutable_and_fingerprints_canonical(clean_plugins):
    clean_plugins('')
    spec = MethodRegistry.discover().get('complexa_beam')
    with pytest.raises(FrozenInstanceError):
        spec.role = 'refilter'
    with pytest.raises(TypeError):
        spec.parameters.search_bounds['beam_width'] = ParameterDomain('range', low=1, high=2)
    with pytest.raises(TypeError):
        spec.budget.defaults.extra = 1
    assert isinstance(spec.parameters.search_bounds['refinement_algorithm'].values, tuple)
    exported = spec.to_json()
    exported['parameters']['search_bounds'].clear()
    assert spec.parameters.search_bounds and spec.to_json() != exported
    (left, right) = (FrozenMap({'a': 1, 'b': [1, {'c': 2}]}), FrozenMap({'b': [1, {'c': 2}], 'a': 1}))
    assert left == right and hash(left) == hash(right) and (canonical_digest(left) == canonical_digest(right))
    assert list(left) == ['a', 'b'] and left.thaw() == {'a': 1, 'b': [1, {'c': 2}]}
    assert spec.fingerprint == replace(spec, legacy_capability=None).fingerprint
    assert spec.fingerprint != replace(spec, capability=replace(spec.capability, notes='other')).fingerprint
    with pytest.raises(MethodSpecError):
        freeze({'hook': print})
    with pytest.raises(MethodSpecError):
        freeze(float('nan'))
    with pytest.raises(MethodSpecError):
        replace(spec, role='critic')
    with pytest.raises(MethodSpecError):
        freeze({'capability': spec.legacy_capability})
    bare = replace(spec, legacy_capability=None)
    assert copy.deepcopy(bare) == bare and pickle.loads(pickle.dumps(bare)) == bare
    assert pickle.loads(pickle.dumps(left)) == left and copy.copy(left) == left

def test_builtin_plugin_collision_is_an_error_in_both_views(clean_plugins):
    clean_plugins(f'{PLUGIN}:colliding_adapter', entrypoints=False)
    with pytest.raises(MethodCollisionError, match='collides with a built-in family'):
        MethodRegistry.discover()
    with pytest.raises(ValueError, match='collides with a built-in family'):
        default_registry()

def test_duplicate_provider_and_alias_conflict_are_errors(clean_plugins):
    clean_plugins(f'{PLUGIN}:create_adapter,{PLUGIN}:create_adapter', entrypoints=False)
    with pytest.raises(ValueError, match="duplicate backend family 'dummy_designer'.*already provided by env:"):
        MethodRegistry.discover()
    clean_plugins(f'{PLUGIN}:alias_conflict_adapter', entrypoints=False)
    with pytest.raises(MethodCollisionError, match='legacy alias trex_esmfold2.adapter:full_definition'):
        MethodRegistry.discover()

def test_unknown_methods_and_duplicate_cards(clean_plugins, monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    clean_plugins('', entrypoints=False)
    registry = MethodRegistry.discover()
    with pytest.raises(UnknownMethodError, match="unknown method family 'nope'"):
        registry.require('nope')
    with pytest.raises(UnknownMethodError, match='legacy alias'):
        registry.require('guideflip')
    spec = campaign_contract.specification()
    spec['method_context']['cards'].append(copy.deepcopy(spec['method_context']['cards'][0]))
    monkeypatch.setattr(campaign_contract, 'specification', lambda : spec)
    with pytest.raises(DuplicateMethodError, match='duplicate method card for complexa_beam'):
        method_card_catalog()

def test_changed_card_bytes_fail_frozen_hash_validation(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    spec = campaign_contract.specification()
    spec['method_context']['cards'][0]['mechanism'] += ' '
    monkeypatch.setattr(campaign_contract, 'specification', lambda : spec)
    with pytest.raises(ValueError, match='differs from its frozen hash'):
        campaign_contract.method_cards(['complexa_beam'])
    assert [c['method_family'] for c in campaign_contract.method_cards(['pxdesign'])] == ['pxdesign']

@pytest.mark.parametrize('modern,family', [(False, 'guideflip')])
def test_campaign_allowlist_is_enforced_intentional_difference(tmp_path, monkeypatch, clean_plugins, modern, family):
    profile_env(monkeypatch, modern)
    clean_plugins('', entrypoints=False)
    monkeypatch.setitem(RECEIPTS, 'esmfold2_fast', ({}, {}))
    adapter = make_adapter(tmp_path, monkeypatch=monkeypatch, modern=modern, families=['complexa_beam', family], statuses={family: 'qualified', 'complexa_beam': 'qualified'})
    assert family in adapter.config['campaign']['capabilities']
    with pytest.raises(MethodAllowlistError, match='outside the .* allowlist'):
        runtime.capabilities(adapter)
    assert not (tmp_path / 'archive' / RESOLVED_METHODS_FILE).exists()

def test_campaign_snapshot_refuses_the_removed_legacy_goal_profile(tmp_path, monkeypatch, clean_plugins):
    """With the unsupported ``legacy`` goal profile in the environment the capability snapshot
    raises the explicit ``LEGACY_GOAL_PROFILE_REMOVED`` message."""
    import re
    from trex.campaign_profiles import LEGACY_GOAL_PROFILE_REMOVED
    profile_env(monkeypatch, False)
    clean_plugins('', entrypoints=False)
    adapter = make_adapter(tmp_path, monkeypatch=monkeypatch, modern=False, families=['complexa_beam'])
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'legacy')
    with pytest.raises(ValueError, match=re.escape(LEGACY_GOAL_PROFILE_REMOVED)):
        runtime.capabilities(adapter)
    assert not (tmp_path / 'archive' / RESOLVED_METHODS_FILE).exists()

def test_omitted_explicit_disabled_unavailable_are_distinct(clean_plugins):
    clean_plugins('', entrypoints=False)
    registry = MethodRegistry.discover()
    binding = {'qualification_receipt': '/fixture/receipt.json', 'qualification_sha256': '0' * 64}
    resolved = resolve(registry, _campaign(capabilities={'complexa_beam': binding, 'esmfold2_full': binding}, disabled_methods={'complexa_fk_steering': 'not part of this run'}))
    states = {f: m.state for (f, m) in resolved.methods.items()}
    assert states['complexa_beam'] == 'enabled' and states['complexa_fk_steering'] == 'disabled'
    assert states['esmfold2_full'] == 'unavailable'
    assert resolved.methods['esmfold2_full'].reasons[0].startswith('provider_not_discovered: legacy alias')
    assert states['structure_refilter'] == 'enabled'
    assert resolved.methods['structure_refilter'].origin == ('evaluator_closure',)
    assert 'boltzgen' not in states and registry.get('boltzgen') is None
    assert states['complexa_mcts'] == 'omitted'
    assert resolved.methods['complexa_fk_steering'].reasons == ('not part of this run',)
    assert resolved.enabled_families() == ['complexa_beam', 'esmfold2_full', 'structure_refilter']
    document = resolved.document()
    assert 'boltzgen' not in resolved.omitted() and 'boltzgen' not in document['methods']
    assert document['methods']['complexa_fk_steering'] == {**{'state': 'disabled', 'origin': ['campaign.disabled_methods'], 'reasons': ['not part of this run']}, 'fingerprint': document['methods']['complexa_fk_steering']['fingerprint']}
    assert document['methods']['complexa_beam']['effective']['timeout']['origin'] == 'builtin:HARD_CEILING_S'
    empty = resolve(registry, _campaign())
    assert {m.state for m in empty.methods.values()} == {'omitted'}

def test_override_conflicts_are_errors_not_last_wins(clean_plugins):
    clean_plugins('', entrypoints=False)
    registry = MethodRegistry.discover()
    binding = {'qualification_receipt': '/fixture/receipt.json', 'qualification_sha256': '0' * 64}
    with pytest.raises(ValueError, match='both configured and disabled'):
        resolve(registry, _campaign(capabilities={'complexa_beam': binding}, disabled_methods={'complexa_beam': 'x'}))
    with pytest.raises(UnknownMethodError, match='nope'):
        resolve(registry, _campaign(disabled_methods={'nope': 'typo'}))
    with pytest.raises(ValueError, match='evaluator closure'):
        resolve(registry, _campaign(capabilities={'complexa_beam': binding}, disabled_methods={'structure_refilter': 'no L'}))
    with pytest.raises(ValueError, match='exactly qualification_receipt and qualification_sha256'):
        _campaign(capabilities={'complexa_beam': {**binding, 'enabled': False}})
    with pytest.raises(ValueError, match='explicit reason'):
        _campaign(disabled_methods={'complexa_mcts': ' '})
    with pytest.raises(ValueError, match="kind 'mouse_refold' differs"):
        resolve(registry, _campaign(observation_protocols={'canonical_af2_target_aligned': {'kind': 'mouse_refold'}}))
    other = resolve(registry, _campaign(observation_protocols={'mouse_v0': {'kind': 'mouse_refold'}}))
    assert other.observations['mouse_v0']['state'] == 'unregistered_protocol'

def test_qualified_domain_narrows_native_api_and_s8_stays_advisory(tmp_path, monkeypatch, clean_plugins):
    profile_env(monkeypatch, False)
    clean_plugins('trex_rfdiffusion3.adapter:create_adapter,trex_proteinmpnn.adapter:create_adapter', entrypoints=False)
    registry = MethodRegistry.discover()
    (target, evaluator) = ({'t': 1}, {'e': 1})
    verifier = ReceiptVerifier(digest(target), digest(evaluator), 'adaptive_qualification')

    def run(family, **receipt):
        binding = write_receipt(tmp_path, family, target, evaluator, tag=str(len(receipt)) + family, **receipt)
        return resolve(registry, _campaign(capabilities={family: binding}), verifier=verifier).methods[family]
    native_max = registry.get('rfdiffusion3').parameters.native_api['num_samples'].high
    assert native_max == 64
    wide = {'num_samples': _int(1, int(native_max) + 1), 'sampler_preset': {'enum': ['binder_recommended']}}
    with pytest.raises(ValueError, match='exceeds native API validity: num_samples'):
        run('rfdiffusion3', native=wide)
    run('rfdiffusion3', native={**wide, 'num_samples': _int(1, int(native_max), False)})
    with pytest.raises(ValueError, match='not a declared native API parameter'):
        run('rfdiffusion3', native={'guidance': _int(1, 2)})
    with pytest.raises(ValueError, match='exceeds native API validity: sampler_preset'):
        run('rfdiffusion3', native={'sampler_preset': {'enum': ['made_up']}})
    ok = run('rfdiffusion3')
    assert ok.effective['parameters']['qualified_domain_check'] == 'qualified_domain_within_native_api'
    assert l_reservation_quota(ok, {}) == 1 and l_reservation_quota(ok, {'num_samples': 2}) == 2
    beyond = {'beam_width': _int(2, 64)}
    beam = run('complexa_beam', native=beyond)
    assert beam.effective['parameters']['qualified_domain_check'] == 'native_api_undeclared'
    assert beam.snapshot_entry()['native_parameters'] == beyond
    assert thaw(beam.effective['parameters']['advisory']['search_bounds']['beam_width'])['high'] == 16.0
    assert l_reservation_quota(beam, {'beam_width': 64}) == 16
    with pytest.raises(ValueError, match='exact output bound default'):
        run('proteinmpnn_redesign', bound=_exact('num_seq_per_target', 0))
    with pytest.raises(ValueError, match='bounded initial tranche limit'):
        run('complexa_beam', bound={'kind': 'bounded_initial_tranche', 'initial_unique_limit': 32})

def test_resolved_methods_are_frozen_per_run(tmp_path, monkeypatch, clean_plugins):
    profile_env(monkeypatch, False)
    clean_plugins('', entrypoints=False)
    (tmp_path / 'archive').mkdir()
    adapter = make_adapter(tmp_path, monkeypatch=monkeypatch, modern=False, families=['complexa_beam', 'complexa_mcts'])
    first = runtime.capabilities(adapter)
    assert runtime.capabilities(adapter) == first
    frozen = json.loads((tmp_path / 'archive' / RESOLVED_METHODS_FILE).read_text())
    assert frozen['schema'] == 'trex.resolved-methods.v1' and frozen['allowlist']['profile'] == 'structural_campaign'
    beam = frozen['methods']['complexa_beam']
    assert beam['spec_fingerprint'] and beam['spec']['provider']['kind'] == 'builtin'
    assert 'omitted' not in frozen and 'discovery_inputs' not in frozen
    assert beam['qualification']['receipt'] == adapter.config['campaign']['capabilities']['complexa_beam']
    assert beam['spec']['card']['card_sha256'] == next(card.body['card_sha256'] for card in method_card_catalog() if card.family == 'complexa_beam')
    # The structural allowlist is the run's registered MethodSpecs: a plugin registered
    # mid-run changes it and fails explicitly instead of silently widening the run.
    clean_plugins(f'{PLUGIN}:create_adapter', entrypoints=False)
    with pytest.raises(ValueError, match=r"Resolved methods changed within this run.*allowlist"):
        runtime.capabilities(adapter)
    clean_plugins('', entrypoints=False)
    assert runtime.capabilities(adapter) == first
    adapter.config['campaign']['disabled_methods'] = {'proteinmpnn_redesign': 'not used'}
    with pytest.raises(ValueError, match='Resolved methods changed within this run.*proteinmpnn_redesign'):
        runtime.capabilities(adapter)
    adapter.config['campaign'].pop('disabled_methods')
    monkeypatch.setenv('TREX_WORKER_TIMEOUT_S', '{"complexa_mcts": 600}')
    with pytest.raises(ValueError, match='Resolved methods changed within this run'):
        runtime.capabilities(adapter)

@pytest.mark.parametrize('modern', [False])
def test_proton_lane_stays_lane_level_through_the_resolver(tmp_path, monkeypatch, clean_plugins, modern):
    """Drift or a malformed lane binding never fails the snapshot or the freeze. The structural
    allowlist is the run's registered MethodSpecs, so losing a configured plugin method there fails
    explicitly (fail-closed)."""
    profile_env(monkeypatch, modern)
    clean_plugins('trex.proton.adapter:backend', entrypoints=False)
    (tmp_path / 'archive').mkdir()
    adapter = make_adapter(tmp_path, monkeypatch=monkeypatch, modern=modern, families=['complexa_beam', runtime.PROTON_FAMILY], statuses={'complexa_beam': 'qualified', runtime.PROTON_FAMILY: 'qualified'})
    first = runtime.capabilities(adapter)
    assert first[runtime.PROTON_FAMILY]['executable'] is True
    clean_plugins('', entrypoints=False)
    with pytest.raises(MethodAllowlistError, match=runtime.PROTON_FAMILY):
        runtime.capabilities(adapter)
    clean_plugins('trex.proton.adapter:backend', entrypoints=False)
    receipt = Path(adapter.config['campaign']['capabilities'][runtime.PROTON_FAMILY]['qualification_receipt'])
    receipt.write_text(receipt.read_text() + ' ')
    drifted = runtime.capabilities(adapter)
    assert drifted[runtime.PROTON_FAMILY]['unavailable_reason'].startswith('qualification_or_runtime_drift')
    adapter.archive = SimpleNamespace(root=tmp_path / 'malformed')
    (tmp_path / 'malformed').mkdir()
    adapter.config['campaign']['capabilities'][runtime.PROTON_FAMILY] = {'qualification_receipt': str(receipt)}
    malformed = runtime.capabilities(adapter)
    assert malformed[runtime.PROTON_FAMILY]['availability'] == 'unavailable'
from trex.tests.fixtures.production_activation import ENABLED, FAMILY, activation

def test_production_enabled_families_come_from_resolution(activation, monkeypatch):
    (config, receipt, source, write, freeze_activation) = activation
    resolved = production.resolved_methods(config, receipt)
    assert resolved.enabled_families() == sorted(ENABLED)
    assert resolved.methods['structure_refilter'].origin == ('evaluator_closure', 'production.launch.enabled_families')
    for (enabled, message) in (([FAMILY], "missing=\\['structure_refilter'\\]"), (ENABLED + ['complexa_beam'], "unexpected=\\['complexa_beam'\\]"), (ENABLED + [FAMILY], 'duplicates'), (ENABLED + ['boltzgen'], 'enabled_families outside the .* allowlist: ')):
        receipt['launch']['enabled_families'] = enabled
        freeze_activation()
        with pytest.raises(ValueError, match=message):
            production.validate_activation(config, source_root=source)
    receipt['launch']['enabled_families'] = list(ENABLED)
    config['campaign']['disabled_methods'] = {FAMILY: 'conflict'}
    freeze_activation()
    with pytest.raises(ValueError, match='both configured and disabled'):
        production.validate_activation(config, source_root=source)
    config['campaign'].pop('disabled_methods')
    freeze_activation()
    assert production.validate_activation(config, source_root=source) == receipt

def test_production_plugin_must_be_inside_reviewed_runtime_closure(activation, clean_plugins):
    (config, receipt, source, write, freeze_activation) = activation
    clean_plugins('trex_rfdiffusion3.adapter:create_adapter', entrypoints=False)
    ref = write('rfd3.json', {'status': 'qualified', 'method_family': 'rfdiffusion3', 'native_sources': {'trex/fixture.py': 'fixture'}, 'runtime_files': {'x': 'x'}})
    config['campaign']['capabilities'] = {'rfdiffusion3': {'qualification_receipt': ref['path'], 'qualification_sha256': ref['sha256']}}
    (source / 'plugins' / 'selected').mkdir(parents=True)
    (source / 'plugins' / 'selected' / 'adapter.py').write_text('# fixture\n')
    receipt['launch']['enabled_families'] = ['rfdiffusion3', 'structure_refilter']
    receipt['runtime_plugin_packages'] = ['selected']
    receipt['source_files'] = production.source_files(source, plugin_packages=['selected'])
    freeze_activation()
    with pytest.raises(ValueError, match='plugin outside the reviewed runtime closure'):
        production.validate_activation(config, source_root=source)
    receipt['runtime_plugin_packages'] = None
    receipt['source_files'] = production.source_files(source)
    freeze_activation()
    assert production.validate_activation(config, source_root=source) == receipt
    clean_plugins('', entrypoints=False)
    with pytest.raises(ValueError, match='Enabled production method is not discovered: rfdiffusion3'):
        production.validate_activation(config, source_root=source)

def test_production_plugin_from_a_nonruntime_tree_is_rejected(activation, clean_plugins, monkeypatch):
    """A provider under trex/tests (excluded from runtime_closure_v2) cannot run in production."""
    (config, receipt, source, write, freeze_activation) = activation
    clean_plugins(f'{PLUGIN}:create_adapter', entrypoints=False)
    monkeypatch.setitem(resolve_module.CAMPAIGN_ALLOWLISTS, 'target_frame_campaign', resolve_module.CAMPAIGN_ALLOWLISTS['target_frame_campaign'] | {'dummy_designer'})
    ref = write('dummy.json', {'status': 'qualified', 'method_family': 'dummy_designer', 'native_sources': {'trex/fixture.py': 'fixture'}, 'runtime_files': {'x': 'x'}})
    config['campaign']['capabilities'] = {'dummy_designer': {'qualification_receipt': ref['path'], 'qualification_sha256': ref['sha256']}}
    receipt['launch']['enabled_families'] = ['dummy_designer', 'structure_refilter']
    freeze_activation()
    with pytest.raises(ValueError, match='outside the reviewed runtime closure: trex/tests/fixtures'):
        production.validate_activation(config, source_root=source)

def test_launch_cli_must_match_resolved_families(activation, monkeypatch):
    (config, receipt, _, _, _) = activation
    monkeypatch.setattr(production, 'validate_activation', lambda config: receipt)
    adapter = SimpleNamespace(config=config)
    args = SimpleNamespace(worker_gpus='0', max_wall_h=1.0, llm_model='fixture-model', enabled_families='structure_refilter,' + FAMILY)
    production.validate_launch(adapter, args)
    with pytest.raises(ValueError, match='launch differs'):
        production.validate_launch(adapter, replace_args(args, enabled_families=FAMILY))

def replace_args(args, **changes):
    return SimpleNamespace(**{**vars(args), **changes})
from trex.tests.fixtures.tranche_controller import add_final, bridge

def test_new_plugin_method_needs_no_controller_selector_or_planner_edit(bridge, monkeypatch, clean_plugins):
    """A plugin provider + campaign allowlist entry + receipt are the whole addition."""
    from trex.execution.control_actions import apply_actions
    from trex.planner import _materialize_cards, _validate_schema
    from trex.schemas import LaunchDecision
    from trex.tests.fixtures.campaign_control import action
    from trex.tests.fixtures.planner_parsing import _empty_evidence
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    clean_plugins(f'{PLUGIN}:create_adapter', entrypoints=False)
    (adapter, _, _) = bridge
    adapter.ledger.charge_generation('g', cumulative_gpu_h=0, final=True, full_launch_evaluation=a5x_decision_rules())
    add_final(bridge)
    family = 'dummy_designer'
    assert default_registry().is_available(family)
    tmp = adapter.archive.root.parent
    monkeypatch.setitem(RECEIPTS, family, ({'num_designs': _int(1, 4)}, _exact('num_designs', 2)))
    adapter.config['campaign'] = {'capabilities': {family: write_receipt(tmp, family, adapter.target_profile, adapter.evaluator)}, 'observation_protocols': {'canonical_af2_target_aligned': {'kind': 'af2_refold', 'qualified': True}}}
    with pytest.raises(MethodAllowlistError, match='dummy_designer'):
        runtime.capabilities(adapter)
    monkeypatch.setitem(resolve_module.CAMPAIGN_ALLOWLISTS, 'target_frame_campaign', resolve_module.CAMPAIGN_ALLOWLISTS['target_frame_campaign'] | {family})
    evidence = replace(_empty_evidence(), target_id=adapter.target.target_id, tick_id='wp_g_tick')
    context = runtime.project(adapter, evidence, slots=1)
    assert context['capabilities'][family]['executable'] is True
    assert context['capabilities'][family]['operator_id'] == 'dummy_designer_operator'
    assert context['method_cards'] == []
    evidence = replace(evidence, task_context=context)
    card = {'intent': 'evidence_acquisition', 'evidence_refs': ['evidence'], 'comparison_refs': [], 'requested_observations': [{'request_id': 'q1', 'kind': 'af2_refold', 'protocol_id': 'canonical_af2_target_aligned', 'input_role': 'generated_descendants'}], 'description': '\n'.join([text for text in ['Probe an untested generator', 'There are no prior samples and the yield is unknown. A small probe asks whether the method yields canonical L; first L observations inform the next allocation. If no valid finals arrive, or observations remain pending, reassess the route.'] if text]), 'proposals': [{'method_family': family, 'config_delta': {family: {'num_designs': 2}}.get(family, {})} for family in [family]]}
    obj = {'abstain': False, 'confidence': 0.5, 'cards': [card], 'rationale': 'fixture'}
    assert _validate_schema(obj, allowed_evidence_refs={'evidence'}) == (True, '')
    hypothesis = _materialize_cards(obj, target_id=evidence.target_id, tick_id=1)[0]
    [candidate] = campaign_contract.build_candidates([hypothesis], evidence)
    assert (candidate.method_family, candidate.config_delta) == (family, {'num_designs': 2})
    assert not hasattr(candidate, 'lane_id')
    result = apply_actions(adapter, context, [action(evidence, candidate)], [candidate], decision_id='wp_g', selected_launches=[LaunchDecision('l:' + candidate.candidate_id, 't', candidate.candidate_id, 'selected', None, 'fixture')])
    quota = next(iter(result.responses.values()))['initial_quota']
    resolved = resolve_module.resolve_campaign(adapter)
    assert quota == l_reservation_quota(resolved.methods[family], candidate.config_delta) == 2
    frozen = json.loads((adapter.archive.root / RESOLVED_METHODS_FILE).read_text())
    provider = frozen['methods'][family]['spec']['provider']
    assert provider['origin'] == f'env:{PLUGIN}:create_adapter' and provider['package_root'] == 'trex/tests/fixtures'
