import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from scripts import qualify_native_receipt as q


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setattr(q.adapters, 'check_runtime', lambda *a, **k: ({}, 'assets'))
    monkeypatch.setattr(q.adapters, 'integration_hash', lambda: 'integration')
    monkeypatch.setattr(q.adapters, 'environment_hash', lambda _: 'environment')
    monkeypatch.setattr(q, 'definition_for', lambda _: NS(source_hash=lambda: 'plugin'))
    family = 'esmfold2_design'
    manifest = tmp_path / 'manifest.json'
    write(manifest, {'native_family': family, 'native_output_count': 1, 'binder_length': 50})
    batch = {'final_rows': 1, 'pool_evaluation_complete': True, 'incomplete': 0, 'valid_canonical_evaluation_complete': 1}
    result = tmp_path / 'run_result.json'
    write(result, {'status': 'passed', 'native_family': family, 'controller_reopened': True,
        'source_manifest_sha256': q.file_sha256(manifest),
        'ledger': {'batches': {'native': batch}, 'reserved_gpu_h': 0, 'archive_id': 'archive'}})
    raw = tmp_path / 'raw.json'
    write(raw, {'scope': 'test fixture only'})
    audit = tmp_path / 'audit.json'
    write(audit, {'status': 'passed', 'result_sha256': q.file_sha256(result),
        'manifest_sha256': q.file_sha256(manifest), 'coverage': batch, 'requested_outputs': 1,
        'archive_id': 'archive', 'raw_reports': [{'path': str(raw), 'sha256': q.file_sha256(raw)}]})
    launch = tmp_path / 'archive/worker_outputs/native/results/launch.json'
    write(launch, {'candidate_id': 'native', 'family': family, 'protocol': {
        'asset_digest': 'assets', 'integration_sha256': 'integration', 'environment_sha256': 'environment',
        'worker_sha256': q.file_sha256(Path(q.adapters.__file__).with_name('worker.py')),
        'plugin_source_sha256': 'plugin'}})
    marker = launch.parent / 'completed_0000.json'
    write(marker, {'launch_sha256': q.file_sha256(launch)})
    return tmp_path, family, audit, tmp_path / 'derived.json'


def test_bridge_preserves_measured_scope_and_cannot_overwrite(case):
    result = q.derive_tranche_plugin_receipt(*case)
    assert result['audit']['executed_count'] == 1
    assert result['audit']['executed_length'] == 50
    assert result['audit']['production_qualified'] is False
    assert 'native_parameters' not in result and 'acceptance_kinds' not in result
    with pytest.raises(ValueError, match='already exists'):
        q.derive_tranche_plugin_receipt(*case)


@pytest.mark.parametrize('filename', ['manifest.json', 'run_result.json', 'raw.json',
    'archive/worker_outputs/native/results/launch.json'])
def test_changed_linked_artifact_is_rejected(case, filename):
    folder, *_ = case
    path = folder / filename
    path.write_text(path.read_text() + ' ')
    with pytest.raises(ValueError):
        q.derive_tranche_plugin_receipt(*case)
    assert not case[-1].exists()


@pytest.mark.parametrize('field,value', [('status', 'failed'), ('requested_outputs', 2),
    ('archive_id', 'other'), ('raw_reports', [])])
def test_wrong_or_incomplete_audit_is_rejected(case, field, value):
    audit = json.loads(case[2].read_text())
    audit[field] = value
    write(case[2], audit)
    with pytest.raises(ValueError):
        q.derive_tranche_plugin_receipt(*case)


def test_wrong_family_or_current_protocol_cannot_reuse_receipt(case, monkeypatch):
    with pytest.raises(ValueError):
        q.derive_tranche_plugin_receipt(case[0], 'rfdiffusion3', case[2], case[3])
    monkeypatch.setattr(q, 'definition_for', lambda _: NS(source_hash=lambda: 'changed'))
    with pytest.raises(ValueError, match='protocol differs'):
        q.derive_tranche_plugin_receipt(*case)
