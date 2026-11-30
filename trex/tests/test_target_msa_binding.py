"""Input ownership/prepare contracts, not GPU or biological qualification."""
import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import yaml

from trex.identity import digest
from trex.af2_observation import file_sha256
from trex.campaign import target_assets as assets
from trex.campaign.models import TargetInput
from trex.methods.catalog import import_plugin
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa: F401
from trex.tests.fixtures.tranche_controller import bridge  # noqa: F401
from trex.tests.fixtures.methods_registry_and_resolver import clean_plugins  # noqa: F401


from trex.tests.fixtures.target_msa_binding import msa, definition, px_runtime  # noqa: F401


@pytest.mark.parametrize('bad', [[], {}, {'A': {}}, {'A': {'unpaired': 3}}, {'A': {'unpaired': 'a', 'extra': 'b'}}])
def test_target_msa_shape_is_explicit(tmp_path, bad):
    with pytest.raises(ValueError, match='target.msa'):
        assets.parse_msa(bad, tmp_path)


def test_msa_home_and_relative_paths_follow_campaign_path_rules(tmp_path):
    value = assets.parse_msa({'A': {'unpaired': '~/target.a3m', 'paired': 'paired.a3m'}}, tmp_path)
    assert value['A']['unpaired'] == (Path.home() / 'target.a3m').resolve()
    assert value['A']['paired'] == (tmp_path / 'paired.a3m').resolve()


def test_single_yaml_owner_resolves_paths_and_does_not_change_legacy(target_campaign, tmp_path):
    from trex.campaign_entry import load_definition
    path = target_campaign('SYNTHETIC_MSA')
    assert load_definition(path).campaign.target.msa == {}
    value = yaml.safe_load(path.read_text())
    alignment = msa(path.parent, 'AAAAAAAA')
    value['target']['msa'] = {'A': {'unpaired': alignment.name}}
    path.write_text(yaml.safe_dump(value))
    parsed = load_definition(path)
    assert parsed.campaign.target.msa['A']['unpaired'] == alignment
    assert assets.resolved_msa(parsed.campaign.target, parsed.target_pdb, ['A'])['AAAAAAAA']['authored_chain'] == 'A'


def test_wrong_query_refused_before_any_native_inputs(bridge, tmp_path):
    d = definition(bridge, tmp_path, 'AAA')
    with pytest.raises(ValueError, match='query differs'):
        assets.bind_registry(d, {}, tmp_path / 'run')
    assert not (tmp_path / 'run').exists()


def test_prepared_msa_formats_preserve_rows_and_state_absent_pairing(bridge, tmp_path):
    d = definition(bridge, tmp_path)
    original = d.campaign.target.msa['A']['unpaired'].read_bytes()
    _, files, generated = assets.bind_registry(d, {}, tmp_path / 'run')
    paths = next(iter(generated.values()))
    assert Path(paths['unpaired']).read_bytes() == original
    assert assets.a3m_rows(paths['paired']) == ['AGC']
    import csv
    with Path(paths['boltz_csv']).open() as handle:
        assert list(csv.DictReader(handle)) == [{'key': '-1', 'sequence': 'AGC'}] * 2
    assert len(files) == 4
    assert all(file_sha256(Path(row['path'])) == row['sha256'] for row in files.values())


def test_px_target_projection_replaces_modern_input_and_preserves_original(bridge, tmp_path):
    d = definition(bridge, tmp_path)
    d.methods = {'pxdesign': {}}
    runtime_path = px_runtime(tmp_path)
    before = runtime_path.read_bytes()
    registry = {'methods': {'pxdesign': {}}, 'methods_runtime': assets._ref(runtime_path)}
    bound, files, generated = assets.bind_registry(d, registry, tmp_path / 'run')
    assert runtime_path.read_bytes() == before
    assert registry['methods_runtime']['path'] == str(runtime_path)
    runtime = json.loads(Path(bound['methods_runtime']['path']).read_text())['methods']['pxdesign']
    record = next(iter(runtime['target_msas'].values()))
    assert record['sequence'] == 'AGC' and record['msa_mode'] == 'searched'
    assert 'target_sequence' not in runtime
    assert all('old_msa' not in key for key in runtime['assets'])
    assert all(file_sha256(Path(key)) == sha for key, sha in runtime['assets'].items())
    binding = json.loads(Path(runtime['gpu_qualification']).read_text())
    assert binding['previous_qualification']['path'].endswith('old_gpu.json')
    assert 'not new GPU' in binding['target_input_binding']['scope']
    assert any(key.endswith('methods_runtime.json') for key in files)


def test_existing_px_alignment_can_differ_without_changing_cross_predictor_input(bridge, tmp_path):
    d = definition(bridge, tmp_path)
    px = tmp_path / 'px.a3m'; px.write_text('>query\nAGC\n>different_homolog\nA-C\n')
    d.campaign.target.msa['A']['pxdesign_unpaired'] = px
    _, _, generated = assets.bind_registry(d, {}, tmp_path / 'run')
    item = next(iter(generated.values()))
    assert assets.a3m_rows(item['unpaired']) == ['AGC', 'AGC']
    assert assets.a3m_rows(Path(item['directory']) / 'non_pairing.a3m') == ['AGC', 'A-C']
    assert px.read_text() == '>query\nAGC\n>different_homolog\nA-C\n'


def test_missing_msa_owner_cannot_hide_foreign_px_runtime(bridge, tmp_path):
    d = definition(bridge, tmp_path)
    d.campaign.target = TargetInput('legacy')
    d.methods = {'pxdesign': {}}
    registry = {'methods': {'pxdesign': {}}, 'methods_runtime': assets._ref(px_runtime(tmp_path))}
    with pytest.raises(ValueError, match='runtime target differs'):
        assets.bind_registry(d, registry, tmp_path / 'run')


def test_target_rebinding_cannot_upgrade_failed_native_evidence(bridge, tmp_path):
    d = definition(bridge, tmp_path)
    d.methods = {'pxdesign': {}}
    path = px_runtime(tmp_path)
    q = tmp_path / 'old_gpu.json'
    value = json.loads(q.read_text()); value['status'] = 'failed'; q.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='original native GPU evidence'):
        assets.bind_registry(d, {'methods_runtime': assets._ref(path)}, tmp_path / 'run')


@pytest.mark.parametrize('certified', [True, False])
@pytest.mark.parametrize('pid, family', [('protenix_complex_prediction', 'protenix'), ('boltz2_complex_prediction', 'boltz')])
def test_optional_predictors_share_the_authored_target_msa(bridge, tmp_path, pid, family, certified):
    d = definition(bridge, tmp_path)
    d.template['observations'] = {pid: {}}
    previous = tmp_path / 'previous.a3m'; previous.write_text('>query\nTTT\n')
    runtime = ({'target_msas': {'old': str(previous)}, 'files': {str(previous): file_sha256(previous)}}
               if family == 'protenix' else {'target_msa': str(previous), 'files': {str(previous): file_sha256(previous)}})
    receipt = tmp_path / 'qualification.json'
    receipt.write_text(json.dumps({'status': 'qualification_only', 'predictor_runtime': runtime}))
    registry = {'observations': {pid: {**assets._ref(receipt), 'config': {'attempt_cap_s': 360}}}}
    bound, _, generated = assets.bind_registry(d, registry, tmp_path / 'run', require_qualification=certified)
    entry = bound['observations'][pid]
    assert entry['config']['attempt_cap_s'] == 360
    if certified:
        result = json.loads(Path(entry['path']).read_text())
        assert result['status'] == 'qualification_only'  # input translation never upgrades status
    else:
        result = entry['execution_contract']
        assert 'status' not in result and 'path' not in entry
    runtime = result['predictor_runtime']
    path = next(iter(runtime['target_msas'].values())) if family == 'protenix' else runtime['target_msa']
    assert file_sha256(Path(path)) == runtime['files'][path]
    assert str(previous) not in runtime['files']


@pytest.mark.parametrize('pid, executor', [('protenix_complex_prediction', 'observation_protenix'),
                                         ('boltz2_complex_prediction', 'observation_boltz2')])
def test_generic_prepare_registers_direct_observation_not_nonexistent_legacy_family(tmp_path, pid, executor):
    from trex.campaign_entry import plugin_environment
    from trex.observations.protocols import EXECUTION_ADAPTERS
    d = NS(methods={}, template={'resolved_parts': {}, 'observations': {pid: {}}})
    env = plugin_environment(d, {}, {pid: {'status': 'configured'}}, Path(__file__).resolve().parents[2])
    assert EXECUTION_ADAPTERS[executor] in env['TREX_BACKEND_PLUGINS'].split(',')


@pytest.mark.parametrize('pid,family,provider', [
    ('protenix_complex_prediction', 'protenix', 'trex.observations.protenix:protenix_observation'),
    ('boltz2_complex_prediction', 'boltz2', 'trex.observations.boltz2:boltz2_observation')])
def test_common_observation_resolves_its_executable_without_a_legacy_generator(clean_plugins, pid, family, provider):
    from trex.methods.registry import MethodRegistry
    from trex.methods.resolve import CampaignMethods, resolve_observations, MethodAllowlistError
    clean_plugins(provider, entrypoints=False)
    registry = MethodRegistry.discover()
    campaign = CampaignMethods.from_tranche_config({'mode': 'adaptive_qualification',
        'campaign': {'observation_protocols': {pid: {'kind': 'complex_prediction'}}}},
        goal_profile='structural_campaign')
    assert family not in registry.specs  # no generator was enabled to admit the observation
    resolved = resolve_observations(registry.observations, campaign)
    assert resolved[pid]['state'] == 'registered' and resolved[pid]['evaluator_family'] == family
    clean_plugins('', entrypoints=False)
    with pytest.raises(MethodAllowlistError):
        resolve_observations(MethodRegistry.discover().observations, campaign)


@pytest.mark.parametrize('wrong', [None, 'hash', 'query'])
def test_panel_preparation_preserves_and_freezes_counter_target_msa(bridge, tmp_path, monkeypatch, wrong):
    from trex.observations import target_panel
    d = definition(bridge, tmp_path)
    pid = target_panel.PID
    panel = {'states': [{'chains': [['A', 'AGC']]}, {'chains': [['A', 'AAC']]}]}
    monkeypatch.setattr(target_panel, 'validate_panel', lambda p: p)
    d.template['observations'] = {pid: {'config': {'target_panel': panel}}}
    path = msa(tmp_path, 'TTT' if wrong == 'query' else 'AAC', 'counter.a3m')
    key = hashlib.sha256(b'AAC').hexdigest()
    runtime = {'target_msas': {key: str(path)},
               'files': {str(path): digest('changed') if wrong == 'hash' else file_sha256(path)}}
    registry = {'observations': {pid: {'execution_contract': {'predictor_runtime': runtime}}}}
    if wrong:
        with pytest.raises(ValueError, match='counter-target MSA'):
            assets.bind_registry(d, registry, tmp_path/'run', require_qualification=False)
        return
    bound, files, generated = assets.bind_registry(d, registry, tmp_path/'run', require_qualification=False)
    got = bound['observations'][pid]['execution_contract']['predictor_runtime']
    assert len(got['target_msas']) == 2
    copied = Path(got['target_msas'][key])
    assert copied != path and copied.is_relative_to(tmp_path/'run')
    assert copied.read_bytes() == path.read_bytes()
    assert got['files'][str(copied)] == file_sha256(path)
    assert str(path) not in got['files']
    assert registry['observations'][pid]['execution_contract']['predictor_runtime'] == runtime
    assert any(value['path'] == str(copied) for value in files.values())

def test_query_only_choice_survives_frozen_campaign(target_campaign,tmp_path):
    from trex import campaign_entry as ce
    from trex.campaign.definition_resolution import launch_values
    from trex.tests.fixtures.campaign_definition_resolution import args
    path=target_campaign("QUERY_ONLY_INPUT")
    alignment=path.parent/"query.a3m"
    alignment.write_text(">query\nAAAAAAAA\n")
    raw=yaml.safe_load(path.read_text())
    raw["target"]["msa"]={"A":{"unpaired":str(alignment),"pxdesign_msa_mode":"query_only_fallback"}}
    path.write_text(yaml.safe_dump(raw))
    definition=ce.load_definition(path)
    run=tmp_path/"frozen";run.mkdir()
    assets.bind_registry(definition,{},run,require_qualification=False)
    (run/ce.FILES["target_constraint"]).write_text(definition.constraint_path.read_text())
    launch=ce.parse_launch(**launch_values(definition,args())[0])
    frozen=ce.write_run_campaign(definition,run,source_root=Path(ce.__file__).resolve().parents[1],
        launch=launch,families=["complexa_beam","structure_refilter"],claude_binary="/opt/claude")
    value=yaml.safe_load(frozen.read_text())["target"]["msa"]
    assert value["A"]["pxdesign_msa_mode"]=="query_only_fallback"
    rebound=TargetInput("query",msa=assets.parse_msa(value,frozen.parent))
    assert assets.resolved_msa(rebound,definition.target_pdb,["A"])["AAAAAAAA"]["pxdesign_msa_mode"]=="query_only_fallback"
