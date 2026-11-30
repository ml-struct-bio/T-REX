"""Preset equivalence through actual prepare; no provider/GPU qualification."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import pytest
import yaml
from trex import campaign_entry as ce
from trex.campaign.execution_policy import ExecutionConfig
from trex.context_profiles import PRESENTATION_FIELDS, PRESETS, preset_record
from trex.identity import digest
from trex.tests.fixtures.campaign_definition_resolution import changed
from trex.tests.fixtures.campaign_entry_prepare_and_approve import prepared_fixture  # noqa: F401


@pytest.mark.parametrize('name',list(PRESETS))
def test_resolved_fields_environment_and_authoring_roundtrip(name):
    path = str(Path(__file__).resolve().parents[2] / 'config/campaigns/structural.template.json')
    preset=ExecutionConfig.parse({'context_preset':name, 'tranche_config_path':path})
    explicit=ExecutionConfig.parse({**dict(zip(PRESENTATION_FIELDS,PRESETS[name])), 'tranche_config_path':path})
    assert {k:v for k,v in asdict(preset).items() if k!='context_preset'} == {
        k:v for k,v in asdict(explicit).items() if k!='context_preset'}
    assert preset.environment()==explicit.environment()
    assert ExecutionConfig.parse(preset.authored())==preset
    assert ExecutionConfig.parse(explicit.authored())==explicit
    assert preset_record(preset)['resolved_sha256']==preset_record(explicit)['resolved_sha256']
    assert preset_record(explicit)['kind']=='custom'


@pytest.mark.parametrize('field',PRESENTATION_FIELDS)
def test_even_matching_individual_field_is_an_authoring_conflict(field):
    with pytest.raises(ValueError,match='cannot be combined'):
        ExecutionConfig.parse({'context_preset':'core',field:dict(zip(PRESENTATION_FIELDS,PRESETS['core']))[field]})


@pytest.mark.parametrize('name',['v5',False,[],{}])
def test_unknown_presets_fail(name):
    with pytest.raises(ValueError,match='Unknown execution.context_preset'):
        ExecutionConfig.parse({'context_preset':name})


def test_programmatic_override_cannot_keep_preset_identity():
    cfg=ExecutionConfig.parse({'context_preset':'core', 'tranche_config_path':str(Path(__file__).resolve().parents[2] / 'config/campaigns/structural.template.json')})
    altered=replace(cfg,assessment_profile='advisory')
    with pytest.raises(ValueError,match='no longer match'): altered.environment()
    assert preset_record(replace(altered,context_preset=None))['kind']=='custom'


@pytest.fixture
def definition(tmp_path):
    definition=changed(tmp_path,context=False)
    raw=yaml.safe_load(definition.yaml_path.read_text())
    for key in PRESENTATION_FIELDS: raw['execution'].pop(key,None)
    raw['execution']['context_preset']='core'
    definition.yaml_path.write_text(yaml.safe_dump(raw,sort_keys=False))
    return ce.load_definition(definition.yaml_path)


def test_actual_prepare_binds_preset_consumers_and_manifest(prepared_fixture,definition):
    prepare,_,_=prepared_fixture
    code,run=prepare('preset',extra={'campaign':definition.template['template_id']},
        **{'--config':str(definition.yaml_path)})
    assert code==3  # actual provider/native acceptance intentionally mocked/missing
    manifest=json.loads((run/ce.FILES['manifest']).read_text())
    tc=json.loads((run/ce.FILES['controller_config_draft']).read_text())
    raw=yaml.safe_load((run/ce.FILES['campaign']).read_text())
    configured=ExecutionConfig.parse(raw['execution'])
    record=manifest['configuration_resolution']['context']
    assert record['authored_preset']=='core'
    assert record['resolved']=={k:tc['campaign'][k] for k in PRESENTATION_FIELDS}
    assert record['resolved_sha256']==digest(record['resolved'])
    assert record['llm_profile_sha256']==manifest['llm']['profile_sha256']
    assert manifest['llm']['effort']=='medium'
    assert set(raw['execution']).isdisjoint(PRESENTATION_FIELDS)
    env=configured.environment()
    assert env['TREX_ASSESSMENT_PROFILE']=='legacy'
    assert 'TREX_STATE_LABEL_PROFILE' not in env
    # Runtime presentation comes from ResolvedCampaign.environment(), not runtime.env
    # (which carries installation/plugin paths). Exercise that actual consumer.
    from trex.campaign.config import load_campaign
    runtime=load_campaign(run/ce.FILES['campaign']).environment()
    assert runtime['TREX_ASSESSMENT_PROFILE']=='legacy'
    assert 'TREX_STATE_LABEL_PROFILE' not in runtime
    assert ce._manifest_files_unchanged(run,manifest)==[]
    # Existing frozen-file enforcement owns resume integrity, not another preset gate.
    path=run/ce.FILES['controller_config_draft']
    tc['campaign']['assessment_profile']='advisory'
    path.write_text(json.dumps(tc))
    assert ce._manifest_files_unchanged(run,manifest)


@pytest.mark.parametrize('name', ['core', 'goals'])
def test_new_presets_use_full_refs_with_explicit_alias_transport_available(name):
    path = str(Path(__file__).resolve().parents[2] / 'config/campaigns/structural.template.json')
    cfg = ExecutionConfig.parse({'context_preset': name, 'tranche_config_path': path})
    assert cfg.reference_profile == 'full_refs'
    assert preset_record(cfg)['resolved']['reference_profile'] == 'full_refs'
    explicit = {**dict(zip(PRESENTATION_FIELDS, PRESETS[name])), 'reference_profile': 'aliases',
                'tranche_config_path': path}
    aliases = ExecutionConfig.parse(explicit)
    assert aliases.reference_profile == 'aliases' and aliases.context_preset is None
    assert ExecutionConfig.parse(aliases.authored()) == aliases
