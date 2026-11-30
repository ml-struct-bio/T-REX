"""Exact execution file references, with no candidate-only attribution."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace
from urllib.parse import unquote

import pytest

from trex.execution.worker_accounting import launch_key
from trex.reporting.execution_files import collect_execution_files, render_execution_files
from trex.reporting import view
from trex.tests.fixtures.live_campaign_view import archive, rows  # noqa: F401


from trex.tests.fixtures.execution_files_report import execution, collect  # noqa: F401


def test_repeat_candidate_has_exact_separate_results_and_costs(tmp_path):
    cases = [execution(tmp_path), execution(tmp_path, 'two')]
    before = deepcopy(cases)
    value = collect(tmp_path, cases)
    assert [r['results'][0]['result_record']['result_id'] for r in value['rows']] == ['R-one', 'R-two']
    assert all(r['receipt']['status'] == 'validated' for r in value['rows'])
    assert all(r['result_link'] == 'exact_worker_key_validated_receipt' for r in value['rows'])
    assert value['rows'][0]['results'][0]['result_record']['gpu_h'] == 0.25
    assert value['rows'][0]['receipt']['record']['elapsed_gpu_h'] == 1.0
    assert cases == before and not value['unassigned_results']
    assert [r['dispatch_id'] for r in collect(tmp_path, cases, tick='selection-one')['rows']] == ['D-one']


@pytest.mark.parametrize('damage,reason', [('missing', 'missing_launch_id'), ('unknown', 'unknown_launch_id'),
    ('duplicate', 'ambiguous_launch_id'), ('rejected', 'launch_not_selected'), ('candidate', 'candidate_mismatch')])
def test_bad_selection_does_not_erase_exact_observed_execution(tmp_path, damage, reason):
    dispatch, launch, result, path = execution(tmp_path)
    launches = [launch]
    if damage == 'missing':
        dispatch.pop('launch_id')
    elif damage == 'unknown':
        dispatch['launch_id'] = 'missing'
    elif damage == 'duplicate':
        launches.append({**launch, 'tick_id': 'other'})
    elif damage == 'rejected':
        launch['status'] = 'rejected'
    else:
        launch['candidate_id'] = 'foreign'
    receipt = json.loads(path.read_text())
    receipt['dispatch_record'] = deepcopy(dispatch)
    path.write_text(json.dumps(receipt))
    row = collect_execution_files(tmp_path, [dispatch], launches, [result], [])['rows'][0]
    assert row['launch_link'] == reason and row['launch_record'] is None
    assert row['input_references'] == []
    assert row['results'][0]['result_record'] == result


@pytest.mark.parametrize('damage,reason', [('no_key', 'unrecorded_worker_launch_key'),
    ('foreign_key', 'unknown_worker_launch_key'), ('duplicate_start', 'ambiguous_worker_identity'),
    ('duplicate_result', 'ambiguous_result_id'), ('candidate', 'conflict_candidate_id'),
    ('receipt_key', 'conflict_worker_identity'), ('receipt_dispatch', 'conflict_dispatch_record')])
def test_unresolved_results_never_use_candidate_fallback(tmp_path, damage, reason):
    dispatch, launch, result, path = execution(tmp_path)
    dispatches, results = [dispatch], [result]
    if damage == 'no_key':
        result['bins'].pop('worker_launch_key')
    elif damage == 'foreign_key':
        result['bins']['worker_launch_key'] = 'foreign'
    elif damage == 'duplicate_start':
        dispatches.append(deepcopy(dispatch))
    elif damage == 'duplicate_result':
        results.append(deepcopy(result))
    elif damage == 'candidate':
        result['parent_ids'] = ['other-candidate']
    else:
        receipt = json.loads(path.read_text())
        if damage == 'receipt_key':
            receipt['worker_launch_key'] = 'other'
        else:
            receipt['dispatch_record']['launch_id'] = 'other'
        path.write_text(json.dumps(receipt))
    value = collect_execution_files(tmp_path, dispatches, [launch], results, [])
    assert all(not row['results'] for row in value['rows'])
    assert all(item['reason'] == reason for item in value['unassigned_results'])
    assert value['unassigned_results'][0]['result_record'] == result


@pytest.mark.parametrize('state,expected', [('missing', 'missing'), ('oversized', 'unresolved_oversized'),
                                          ('malformed', 'unresolved_unreadable_receipt')])
def test_receipt_unavailable_is_not_fabricated_validation(tmp_path, state, expected):
    case = execution(tmp_path)
    if state == 'missing':
        case[3].unlink()
    else:
        case[3].write_text('x' * 65537 if state == 'oversized' else '{')
    row = collect(tmp_path, [case])['rows'][0]
    assert row['receipt']['status'] == expected
    assert row['result_link'] == 'exact_worker_key_receipt_unverified'


def test_old_output_spelling_and_retained_hashes_survive(tmp_path):
    old = tmp_path / 'historical-backend' / 'inference' / 'native'
    case = execution(tmp_path, output=str(old.parent / '..' / 'inference' / 'native'))
    preserved, checkpoint = tmp_path / 'final.pdb', tmp_path / 'checkpoint.pdb'
    preserved.write_text('not rehashed')
    checkpoint.write_text('retained unscored')
    case[2]['artifacts'] = {'pdb_path': str(preserved), 'pdb_sha256': 'recorded-final-hash',
        'native_source_pdb_path': str(old / 'missing-original.pdb'),
        'refinement_checkpoint_manifests': json.dumps([{'manifest': str(tmp_path / 'sample.json'),
            'manifest_sha256': 'manifest-hash', 'artifact': str(checkpoint), 'artifact_sha256': 'checkpoint-hash'}])}
    row = collect(tmp_path, [case])['rows'][0]
    assert row['receipt']['status'] == 'validated'
    assert row['dispatch_record']['output_dir'] == str(old.parent / '..' / 'inference' / 'native')
    refs = {r['role']: r for r in row['results'][0]['files']}
    assert refs['native_original']['status'] == 'missing'
    assert refs['native_original']['recorded_sha256'] is None
    assert refs['preserved_structure']['recorded_sha256'] == 'recorded-final-hash'
    assert refs['retained_checkpoint_artifact']['recorded_sha256'] == 'checkpoint-hash'
    assert all(r['hash_check'] == 'not_performed' for r in refs.values())


def test_absent_null_relative_and_missing_paths_differ(tmp_path):
    dispatch = {'dispatch_id': 'D', 'candidate_id': 'C', 'status': 'dispatch_deferred',
                'worker_log_path': None, 'progress_path': 'old/relative.jsonl',
                'parent_pdb_path': str(tmp_path / 'absent.pdb')}
    row = collect_execution_files(tmp_path, [dispatch], [], [], [])['rows'][0]
    assert [r['status'] for r in row['files'][:4]] == ['unrecorded', 'unrecorded', 'unresolved_relative_base', 'missing']
    assert [r['presence'] for r in row['files'][:2]] == ['missing', 'null']
    assert row['worker_launch_key'] is None


def test_no_native_content_reads_or_recursive_scans(tmp_path, monkeypatch):
    case = execution(tmp_path)
    case[2]['artifacts']['pdb_path'] = str(tmp_path / 'large.pdb')
    Path(case[2]['artifacts']['pdb_path']).write_text('native content')
    original = Path.open
    def receipts_only(path, *args, **kwargs):
        assert path.name == 'trex_worker_state.json'
        return original(path, *args, **kwargs)
    def no_scan(*args, **kwargs):
        raise AssertionError('no native scans')
    monkeypatch.setattr(Path, 'open', receipts_only)
    monkeypatch.setattr(Path, 'glob', no_scan)
    monkeypatch.setattr(Path, 'rglob', no_scan)
    assert collect(tmp_path, [case])['rows'][0]['results']


def test_exact_selection_inputs_and_historical_snapshots(tmp_path):
    case = execution(tmp_path)
    snapshot = 'a' * 64
    case[1]['snapshot_id'] = snapshot
    (tmp_path / 'evidence_snapshots').mkdir()
    (tmp_path / 'evidence_snapshots' / (snapshot + '.json')).write_text('{}')
    calls = [{'call_id': 'exact', 'tick_id': case[1]['tick_id'], 'role': 'supervisor',
              'provider_usage': {'context_calls': [{'snapshot_id': snapshot,
                                  'input_artifact': {'path': 'input.json', 'sha256': 'recorded-hash'}}]}},
             {'call_id': 'newer', 'tick_id': 'newer', 'provider_usage': {'context_calls': [{}]}}]
    refs = collect_execution_files(tmp_path, [case[0]], [case[1]], [case[2]], calls)['rows'][0]['input_references']
    assert len(refs) == 2 and refs[0]['call_id'] == 'exact'
    assert refs[0]['input_artifact']['resolved_path'] == str(tmp_path / 'input.json')
    assert refs[0]['input_artifact']['recorded_sha256'] == 'recorded-hash'
    assert refs[0]['evidence_snapshot']['status'] == 'present'
    assert refs[1]['source'] == 'historical_launch'


def test_html_escaping_and_links_relative_to_emitted_report(tmp_path):
    case = execution(tmp_path)
    artifact = tmp_path / 'final # <script> "Ωμ".pdb'
    artifact.write_text('structure')
    case[2]['artifacts']['pdb_path'] = str(artifact)
    output = tmp_path / 'run' / 'reports' / 'capture'
    value = collect(tmp_path, [case])
    page = render_execution_files(value, output)
    assert '<script>' not in page and '&lt;script&gt;' in page
    assert 'Ωμ' not in page and '\\u03a9' in page
    links = re.findall(r'href="([^"]+)"', page)
    assert any((output / unquote(link)).resolve() == artifact for link in links)
    assert all(not link.startswith(('javascript:', 'http:', 'file:')) for link in links)
    assert 'href=' not in render_execution_files(value)
    assert case[2]['artifacts']['pdb_path'] == str(artifact)


def test_report_keeps_archive_bytes_and_full_raw_records(archive, tmp_path):
    case = execution(archive)
    rows(archive, 'dispatch_records.jsonl', [case[0]])
    rows(archive, 'launch_decisions.jsonl', [case[1]])
    rows(archive, 'result_records.jsonl', [case[2]])
    before = {p: p.read_bytes() for p in archive.rglob('*') if p.is_file()}
    output = tmp_path / 'reports' / 'capture'
    value = view.write_view(archive, output)
    assert {p: p.read_bytes() for p in archive.rglob('*') if p.is_file()} == before
    assert value['execution_files']['rows'][0]['dispatch_record'] == case[0]
    assert value['execution_files']['rows'][0]['results'][0]['result_record'] == case[2]
    assert value['source_sha256']['dispatch_records.jsonl'] == hashlib.sha256(before[archive / 'dispatch_records.jsonl']).hexdigest()
    page = (output / 'index.html').read_text()
    assert 'Execution files' in page and 'href=' in page and 'not transactionally' in page
    assert json.loads((output / 'report.json').read_text())['execution_files'] == value['execution_files']


def test_recorded_receipt_artifacts_and_derived_log_are_visible(tmp_path):
    case = execution(tmp_path)
    case[0]['worker_log_path'] = None
    receipt = json.loads(case[3].read_text())
    receipt['dispatch_record'] = deepcopy(case[0])
    case[3].write_text(json.dumps(receipt))
    keys = ('af2_protocol_receipt', 'observation_receipt', 'method_launch', 'observation_launch')
    case[2]['artifacts'] = {key: str(tmp_path / (key + '.json')) for key in keys}
    case[2]['artifacts']['observation_receipt_sha256'] = 'recorded-receipt-hash'
    row = collect(tmp_path, [case])['rows'][0]
    assert row['dispatch_record']['worker_log_path'] is None
    assert any(r['path'] == str(case[3].parent / 'worker.log') and r['recorded'] is False
               and r['status'] == 'present' for r in row['files'])
    refs = row['results'][0]['files']
    assert {r['source'].split('.')[-1] for r in refs} == set(keys)
    assert next(r for r in refs if r['source'].endswith('.observation_receipt'))['recorded_sha256'] == 'recorded-receipt-hash'


@pytest.mark.parametrize('field,value', [('worker_slot', None), ('worker_slot', False),
    ('worker_slot', 'invalid'), ('worker_started_at', None), ('worker_started_at', float('nan')),
    ('output_dir', None), ('tick_id', None), ('status', 'parse_failed')])
def test_incomplete_or_nonstart_identity_never_owns_results(tmp_path, field, value):
    case = execution(tmp_path)
    case[0][field] = value
    report = collect(tmp_path, [case])
    assert report['rows'][0]['worker_launch_key'] is None
    assert report['rows'][0]['results'] == []
    assert report['unassigned_results'][0]['reason'] == 'unknown_worker_launch_key'
