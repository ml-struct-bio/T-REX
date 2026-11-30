import json
from dataclasses import replace
import pytest
from test_plugin import case, candidate
from trex.backend_extensions import clear_backend_adapter_cache, load_backend_adapters
from trex.capability_registry import default_registry, validate_config_delta
from trex.tests.fixtures.component_routing import _evidence
from trex_bindcraft2 import adapter

@pytest.mark.parametrize('delta', [{'sequence_candidates': 2}, {'design_recycles': 1}, {'max_trajectories': 1}])
def test_official_profile_rejects_scientific_override_or_attempt_cap(case, monkeypatch, delta):
    monkeypatch.setenv('TREX_OFFICIAL_BINDER_DEFAULTS', '1')
    (launch, _) = case
    with pytest.raises(ValueError, match='official_binder_defaults'):
        adapter.build_command(replace(launch, candidate=candidate(delta)))
    assert not launch.output_root.exists()

def test_official_profile_keeps_native_defaults(case, monkeypatch):
    monkeypatch.setenv('TREX_OFFICIAL_BINDER_DEFAULTS', '1')
    (launch, _) = case
    out = adapter.build_command(launch).output_dir
    settings = json.loads((out / 'settings.json').read_text())
    assert not {'autotune', 'desperation', 'sequence_candidates', 'max_trajectories', 'design_recycles'} & set(settings)
    assert json.loads((out / adapter.MANIFEST).read_text())['settings_policy'] == 'upstream-defaults-locked'

def test_adaptive_bc2_scoped_switch_and_native_defaults(case, monkeypatch):
    monkeypatch.setenv('TREX_OFFICIAL_BINDER_DEFAULTS', '1')
    monkeypatch.setenv('TREX_BINDCRAFT2_SETTINGS_MODE', 'adaptive')
    (launch, _) = case
    out = adapter.build_command(launch).output_dir
    settings = json.loads((out / 'settings.json').read_text())
    assert not {'autotune', 'desperation', 'sequence_candidates', 'max_trajectories', 'design_recycles', 'forced_targeting'} & set(settings)
    assert adapter.create_adapter().capability.allowed_params['sequence_candidates'] == (1, 128)
    assert json.loads((out / adapter.MANIFEST).read_text())['settings_mode'] == 'adaptive'

def test_adaptive_bc2_overrides_reach_native_settings(case, monkeypatch):
    monkeypatch.setenv('TREX_OFFICIAL_BINDER_DEFAULTS', '1')
    monkeypatch.setenv('TREX_BINDCRAFT2_SETTINGS_MODE', 'adaptive')
    (launch, _) = case
    changes = {'sequence_candidates': 24, 'design_recycles': 3, 'weights_interface_pae': 0.0, 'weights_compactness': 0.7, 'weights_binder_helicity': 0.2, 'forced_targeting': 0}
    out = adapter.build_command(replace(launch, candidate=candidate(changes))).output_dir
    settings = json.loads((out / 'settings.json').read_text())
    assert all((settings[k] == v for (k, v) in changes.items()))
    assert settings['forced_targeting'] is False
    assert not {'filters', 'autotune', 'desperation'} & set(settings)

def test_scoped_mode_refreshes_adapter_cache(monkeypatch):
    monkeypatch.setenv('TREX_BACKEND_PLUGINS', 'trex_bindcraft2.adapter:create_adapter')
    monkeypatch.setenv('TREX_DISABLE_ENTRYPOINT_BACKENDS', '1')
    monkeypatch.setenv('TREX_OFFICIAL_BINDER_DEFAULTS', '1')
    clear_backend_adapter_cache()
    try:
        for (mode, unlocked) in [('locked', False), ('adaptive', True), ('inherit', False)]:
            monkeypatch.setenv('TREX_BINDCRAFT2_SETTINGS_MODE', mode)
            cap = load_backend_adapters()['bindcraft2'].capability
            assert ('design_recycles' in cap.allowed_params) == unlocked
    finally:
        clear_backend_adapter_cache()
