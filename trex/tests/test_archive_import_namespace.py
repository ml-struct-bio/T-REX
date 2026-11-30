"""Current recorded archive identities survive copies; paths never supply identity."""
import hashlib
import json
import shutil
from types import SimpleNamespace
import pytest
from trex.archive import Archive
from trex.archive_import import resolve_import_namespace
from trex.identity import RecordRef,archive_uuid,digest
from trex.proton.registry import load_parent
from trex.schemas import ResultRecord,to_jsonable


def snapshot(tmp_path,registered=True):
    archive=Archive(tmp_path/'source')
    row=ResultRecord('r1',[],'target','rfd4_proteina',{}, .1,'ok')
    archive.append(row)
    origin=archive_uuid(archive.root,create=True) if registered else None
    return archive.root,row,hashlib.sha256((archive.root/'result_records.jsonl').read_bytes()).hexdigest(),origin


def test_current_native_origins_separate_same_id_and_survive_copy_without_writes(tmp_path):
    source,row,sha,origin=snapshot(tmp_path)
    clone=tmp_path/'clone';shutil.copytree(source,clone)
    before={path.name:path.read_bytes() for path in source.iterdir() if path.is_file()}
    assert resolve_import_namespace(source,result_records_sha256=sha)==resolve_import_namespace(clone,result_records_sha256=sha)=={'archive_id':origin,'kind':'native_archive_uuid'}
    independent=tmp_path/'other';independent.mkdir();other=archive_uuid(independent,create=True)
    assert RecordRef(origin,'result','r1',digest(to_jsonable(row))).key!=RecordRef(other,'result','r1',digest(to_jsonable(row))).key
    assert {path.name:path.read_bytes() for path in source.iterdir() if path.is_file()}==before


def test_current_import_refuses_unregistered_source_without_creating_identity(tmp_path):
    source,row,sha,_=snapshot(tmp_path,registered=False)
    before=(source/'result_records.jsonl').read_bytes()
    with pytest.raises(ValueError,match='not registered'):resolve_import_namespace(source,result_records_sha256=sha)
    assert not (source/'archive_identity.json').exists()
    assert (source/'result_records.jsonl').read_bytes()==before


@pytest.mark.parametrize('value',[None,'bad',True,{},[]])
def test_current_import_requires_explicit_valid_snapshot_digest(tmp_path,value):
    source,_,_,_=snapshot(tmp_path)
    with pytest.raises(ValueError):resolve_import_namespace(source,result_records_sha256=value)


def test_retired_migration_keyword_is_not_a_current_import_api(tmp_path):
    source,_,sha,_=snapshot(tmp_path)
    with pytest.raises(TypeError):resolve_import_namespace(source,result_records_sha256=sha,migration={})


def test_path_derived_registration_is_not_parent_execution_authority(tmp_path):
    payload={'namespace_kind':'registered_legacy_locator_uuid'};parent_id=digest(payload)
    directory=tmp_path/'proton_registry'/'parents';directory.mkdir(parents=True)
    (directory/(parent_id+'.json')).write_text(json.dumps({**payload,'registration_id':parent_id}))
    adapter=SimpleNamespace(archive=SimpleNamespace(root=tmp_path))
    with pytest.raises(ValueError,match='recorded archive UUID'):load_parent(adapter,parent_id)
