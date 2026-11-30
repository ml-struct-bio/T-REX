"""Current publication document contracts preserve data and reject unsupported kinds."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import pytest
import yaml
from trex.analysis import validate_archive
from trex.archive import Archive
from trex.campaign.config import ConfigError,parse_campaign
from trex.campaign.status import _latest_resolved_input,collect_campaign_status
from trex.document_formats import document_schema
from trex.execution.progress_checkpoint import read_controller_checkpoint,write_controller_checkpoint
from trex.provenance import build_model_manifest,verify_model_manifest
from trex.tick.evidence import _tick_to_int
from trex.targets import load_target_registry
from trex.tests.fixtures.campaign_interface import _campaign_file
ROOT=Path(__file__).resolve().parents[2]


def test_kind_reader_uses_only_current_key_without_converting_retired_headers():
    assert document_schema({'schema':'trex.model-manifest'})=='trex.model-manifest'
    assert document_schema({'schema_version':'retired_model_manifest_v1'}) is None
    with pytest.raises(ValueError,match='string'):
        document_schema({'schema':['trex.model-manifest']})


def test_model_manifest_current_roundtrip_preserves_content_identity_and_rejects_old_kind(tmp_path):
    weights=tmp_path/'weights';weights.mkdir();(weights/'weights.bin').write_bytes(b'fixed model weights')
    current=build_model_manifest(weights);before=deepcopy(current)
    expected=current['content_sha256']
    assert current['schema']=='trex.model-manifest' and 'schema_version' not in current
    assert verify_model_manifest(weights,current,verify_content=True)==expected
    assert current==before
    for bad in [{**current,'schema':'trex.model-manifest.future'},
                {k:v for k,v in {**current,'schema_version':'retired_model_manifest_v1'}.items() if k!='schema'}]:
        with pytest.raises(ValueError,match='unsupported model manifest'):
            verify_model_manifest(weights,bad)
    (weights/'weights.bin').write_bytes(b'changed model weights')
    with pytest.raises(ValueError):verify_model_manifest(weights,current,verify_content=True)


def test_current_campaign_header_parses_execution_and_rejects_old_or_unknown_header(tmp_path):
    path=_campaign_file(tmp_path);raw=yaml.safe_load(path.read_text())
    current=parse_campaign(path)
    assert current.run.max_wall_hours==raw['run']['max_wall_hours']
    for key,value in [('schema','trex.campaign.future'),('schema_version','trex.campaign.v1')]:
        bad={**raw};bad.pop('schema',None);bad[key]=value
        path.write_text(yaml.safe_dump(bad))
        with pytest.raises(ConfigError,match='schema'):parse_campaign(path)


def test_current_provenance_reader_requires_prompt_roles_without_rewriting_bytes(tmp_path):
    payload={'schema':'trex.run-provenance','source':{'tree_sha256':'source'},'target':{'pdb_sha256':'target'},'model':{'content_sha256':'model'}}
    path=tmp_path/'run_provenance.json';path.write_text(json.dumps(payload));before=path.read_bytes()
    assert any('prompts.roles' in error for error in validate_archive(tmp_path)['errors'])
    assert path.read_bytes()==before
    payload['prompts']={'roles':{role:{'system_prompt_sha256':'a'*64} for role in ['planner','supervisor','critic']}}
    path.write_text(json.dumps(payload))
    assert not any('prompts.roles' in error for error in validate_archive(tmp_path)['errors'])


def test_unknown_provenance_kind_remains_a_validation_error(tmp_path):
    payload={'schema':'trex.run-provenance.future','source':{'tree_sha256':'source'},'target':{'pdb_sha256':'target'},'model':{'content_sha256':'model'}}
    (tmp_path/'run_provenance.json').write_text(json.dumps(payload))
    assert any('unsupported provenance schema' in error for error in validate_archive(tmp_path)['errors'])


def test_status_reads_current_resolved_input_without_changing_values(tmp_path):
    raw={'schema':'trex.resolved-campaign','campaign':{'name':'test'},'target':{'name':'custom','target_id':'T'},'run':{'max_wall_hours':12}}
    path=tmp_path/'campaign_resolved.json';path.write_text(json.dumps(raw));before=path.read_bytes()
    now,error=_latest_resolved_input(tmp_path)
    assert error is None and now['max_wall_hours']==raw['run']['max_wall_hours']
    assert now['name']==raw['campaign']['name'] and now['target_id']==raw['target']['target_id']
    assert path.read_bytes()==before


def test_current_checkpoint_preserves_round_status_and_raw_bytes(tmp_path):
    archive=Archive(tmp_path/'archive')
    path=write_controller_checkpoint(archive,target_id='T',round_id=7,elapsed_wall_h=1.5,remaining_wall_h=10.5,evidence={})
    raw=json.loads(path.read_text());before=path.read_bytes()
    assert raw['schema']=='trex.controller-checkpoint' and 'schema_version' not in raw
    assert raw['tick_id']=='checkpoint007' and _tick_to_int(raw['tick_id'])==7
    assert read_controller_checkpoint(archive)==raw
    assert collect_campaign_status(archive.root).runtime_checkpoint is not None
    assert path.read_bytes()==before


def test_installed_smoke_checks_current_kind_and_rejects_wrong_output():
    spec=importlib.util.spec_from_file_location('publication_wheel_smoke',ROOT/'scripts/installed_wheel_smoke.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module._expect_schema({'schema':'trex.analysis-summary'},'trex.analysis-summary')
    for payload in [{'schema':'trex.decision-trace'},{'schema_version':'trex.analysis-summary.v1'},{}]:
        with pytest.raises(RuntimeError):module._expect_schema(payload,'trex.analysis-summary')


def test_current_target_registry_keeps_path_and_kind_validation(tmp_path):
    path=tmp_path/'config'/'targets'/'registry.json';path.parent.mkdir(parents=True)
    entry={'config':'config/targets/test.json','pdb':'data/test.pdb','target_id':'T'}
    current={'schema':'trex.target-registry','targets':{'test':entry}}
    path.write_text(json.dumps(current));assert load_target_registry(tmp_path)=={'test':entry}
    current['targets']['test']['pdb']='../unsafe.pdb';path.write_text(json.dumps(current))
    with pytest.raises(ValueError,match='unsafe pdb'):load_target_registry(tmp_path)
    current['schema']='trex.target-registry.future';path.write_text(json.dumps(current))
    with pytest.raises(ValueError,match='unsupported target registry'):load_target_registry(tmp_path)
