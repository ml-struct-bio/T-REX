"""Exact-launch native failure evidence and unscored-file durability."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex.execution.failure_evidence import classify_worker_failure


def slot(tmp_path):
    return SimpleNamespace(out_dir=tmp_path, launched_at=100.,
        cand=SimpleNamespace(candidate_id="candidate"), interruption_reason="",
        proc=SimpleNamespace(_trex_progress_path=tmp_path / "events.jsonl",
                             _trex_progress_protocol_id="protocol"))


from trex.tests.fixtures.failure_evidence_native_launch_errors import event  # noqa: F401


def test_native_cuda_error_precedes_missing_csv(tmp_path):
    s=slot(tmp_path); line=json.dumps(event())
    s.proc._trex_progress_path.write_text(line+"\n")
    bins, artifacts=classify_worker_failure(s, return_code=1, parser_error="No rewards CSV")
    assert bins['failure_category']=='runtime_cuda'
    assert bins['failure_phase']=='af2_score'
    assert bins['failure_certainty']=='native_error_event'
    assert bins['secondary_parser_error']=='No rewards CSV'
    assert artifacts['native_error_event_sha256']==hashlib.sha256(line.encode()).hexdigest()


@pytest.mark.parametrize('changes',[
    {'candidate_id':'other'}, {'protocol_id':'other'}, {'timestamp':99.},
    {'timestamp':1e30}, {'schema_version':2}, {'event':'complete'}, {'phase':'heartbeat'},
])
def test_foreign_or_stale_error_is_not_used(tmp_path, changes):
    s=slot(tmp_path);s.proc._trex_progress_path.write_text(json.dumps(event(**changes)))
    bins,_=classify_worker_failure(s,return_code=1,parser_error="No rewards CSV")
    assert bins['failure_category']=='parser'


def test_interrupted_worker_keeps_resource_authority(tmp_path):
    s=slot(tmp_path);s.interruption_reason='resource_lease_expired:resource_watch'
    s.proc._trex_progress_path.write_text(json.dumps(event()))
    bins,_=classify_worker_failure(s,return_code=-15)
    assert bins['failure_category']=='resource_limit'


def test_recovered_native_error_is_not_claimed_as_terminal(tmp_path):
    s = slot(tmp_path)
    s.proc._trex_progress_path.write_text('\n'.join([
        json.dumps(event()), json.dumps(event(event='complete', timestamp=102.)),
    ]))
    bins, artifacts = classify_worker_failure(s, return_code=1, parser_error='No CSV')
    assert bins['failure_category'] == 'parser'
    assert 'native_error_event_path' not in artifacts


def test_cuda_signature_without_receipt_is_not_guessed_as_oom(tmp_path):
    (tmp_path/'worker.log').write_text(event()['error_message'])
    bins,_=classify_worker_failure(slot(tmp_path),return_code=1,parser_error='No CSV')
    assert bins['failure_category']=='runtime_cuda'
    assert bins['failure_certainty']=='observed_signature'


def test_explicit_oom_keeps_oom_label(tmp_path):
    s=slot(tmp_path);s.proc._trex_progress_path.write_text(json.dumps(event(error_message='CUDA out of memory')))
    bins,_=classify_worker_failure(s,return_code=1)
    assert bins['failure_category']=='oom'


def test_unknown_native_af2_error_keeps_phase_and_raw_cause(tmp_path):
    s=slot(tmp_path);s.proc._trex_progress_path.write_text(json.dumps(event(error_message='Invalid AF2 result'))+'\n{')
    bins,_=classify_worker_failure(s,return_code=1,parser_error='No CSV')
    assert bins['failure_category']=='af2_evaluation'
    assert bins['failure_phase']=='af2_score'


def checkpoint_module():
    path=Path(__file__).parents[1]/'data/external/helpers/native_final_checkpoints.py'
    spec=importlib.util.spec_from_file_location('checkpoint_fixture',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def enable(monkeypatch,tmp_path):
    for key,value in {'TREX_AF2_STRICT_VERIFICATION':'1','TREX_AF2_PROGRESS_JSONL':str(tmp_path/'events.jsonl'),
                      'TREX_CANDIDATE_ID':'candidate','TREX_AF2_PROGRESS_PROTOCOL_ID':'protocol'}.items():
        monkeypatch.setenv(key,value)


def test_checkpoint_preserves_exact_bytes_and_never_claims_evaluation(tmp_path,monkeypatch):
    enable(monkeypatch,tmp_path); source=tmp_path/'native.pdb';source.write_bytes(b'EXACT\nPDB\n')
    fn=checkpoint_module().checkpoint_final_pdbs
    p=fn([source],target_chain='A,B,C',binder_chain='D',metadata_tags=['bon_orig0_r0'])
    manifest=json.loads(p.read_text());source.unlink()
    item=manifest['structures'][0]; saved=p.parent/item['path']
    assert saved.read_bytes()==b'EXACT\nPDB\n'
    assert hashlib.sha256(saved.read_bytes()).hexdigest()==item['sha256']
    assert manifest['metric_status']=='unmeasured' and 'metrics' not in manifest
    assert manifest['target_chain']=='A,B,C' and manifest['binder_chain']=='D'
    assert item['metadata_tag']=='bon_orig0_r0'
    bins,artifacts=classify_worker_failure(slot(tmp_path),return_code=1,parser_error='No CSV')
    assert artifacts['native_final_checkpoints']==str(p.parent.parent)


def test_legacy_call_has_no_extra_files(tmp_path,monkeypatch):
    enable(monkeypatch,tmp_path);monkeypatch.setenv('TREX_AF2_STRICT_VERIFICATION','0')
    assert checkpoint_module().checkpoint_final_pdbs([],target_chain='A',binder_chain='B') is None
    assert not list(tmp_path.iterdir())


def test_retry_checkpoints_do_not_overwrite(tmp_path,monkeypatch):
    enable(monkeypatch,tmp_path);source=tmp_path/'native.pdb';source.write_text('PDB')
    fn=checkpoint_module().checkpoint_final_pdbs
    one=fn([source],target_chain='A',binder_chain='B')
    two=fn([source],target_chain='A',binder_chain='B')
    assert one!=two and one.exists() and two.exists()


def test_storage_failure_cannot_publish_complete_manifest(tmp_path,monkeypatch):
    enable(monkeypatch,tmp_path)
    with pytest.raises(FileNotFoundError):
        checkpoint_module().checkpoint_final_pdbs([tmp_path/'missing.pdb'],target_chain='A',binder_chain='B')
    assert not list((tmp_path/'native_final_checkpoints').glob('*/manifest.json'))
