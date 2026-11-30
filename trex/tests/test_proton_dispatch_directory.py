"""Actual controller metadata must not occupy the runner's native directory."""
import json
import sys
from types import SimpleNamespace
from pathlib import Path

import pytest

from trex.af2_observation import file_sha256
from trex.proton import adapter


def test_controller_state_and_native_output_have_separate_directories(tmp_path):
    parent=tmp_path/'parent.pdb';parent.write_text('fixture')
    request={'parent_sha256':file_sha256(parent),'cpu_threads':4}
    ctx=SimpleNamespace(parent_pdb=parent,output_root=tmp_path/'workers',candidate=SimpleNamespace(
        candidate_id='one',parent_result_id='parent',intent_contract={'proton_execution':{
            'parent_ref':{'local_id':'parent'},'request':request,'python':sys.executable}}))
    cmd=adapter.build_command(ctx)
    # Real controller creates its output directory and worker-state file before Popen.
    cmd.output_dir.mkdir(parents=True,exist_ok=True)
    (cmd.output_dir/'trex_worker_state.json').write_text('{}')
    native=Path(cmd.argv[-1])
    assert native==cmd.output_dir/'native' and not native.exists()
    assert json.loads((cmd.output_dir/'proton_request.json').read_text())==request
    native.mkdir()
    with pytest.raises(ValueError,match='fresh native attempt'):
        adapter.build_command(ctx)


@pytest.mark.parametrize('wrapper',[False,True])
def test_failed_worker_missing_output_is_local_parse_error(tmp_path,wrapper):
    if wrapper:(tmp_path/'proton_request.json').write_text('{}')
    with pytest.raises(ValueError,match='Incomplete Proton native output'):
        adapter.parse_output(tmp_path,SimpleNamespace())


@pytest.mark.parametrize('wrapper',[False,True])
def test_legacy_and_wrapper_resolve_exact_native_directory(tmp_path,monkeypatch,wrapper):
    native=tmp_path/'native' if wrapper else tmp_path
    native.mkdir(exist_ok=True)
    if wrapper:(tmp_path/'proton_request.json').write_text('{}')
    (native/'request.json').write_text(json.dumps({'mode':'qualification_only'}))
    seen=[]
    monkeypatch.setattr(adapter,'read_outputs',lambda p:seen.append(p) or {})
    with pytest.raises(ValueError,match='Standalone control smoke'):
        adapter.parse_output(tmp_path,SimpleNamespace())
    assert seen==[native]
