"""Derived, read-only file references for exact recorded worker executions.

Paths and recorded hashes are evidence, not a new ledger or proof of completion.
Only the bounded controller receipt is read; native trees and artifacts are not.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import stat
from types import SimpleNamespace
from urllib.parse import quote

from ..dispatch_outcomes import is_dispatch_deferred
from ..execution.worker_accounting import launch_key
from ..execution.worker_receipts import valid_receipt
from ..execution.artifact_paths import progress_artifact, resolve_worker_log, worker_receipt_path
from .decisions import _dispatch_links


RECEIPT_LIMIT = 65536


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _named(value):
    return isinstance(value, str) and bool(value)


def _reference(value, source, *, base=None, recorded=True, sha256=None, presence=None):
    """Keep the source spelling; a missing file differs from an absent reference."""
    ref = {'path': value, 'source': source, 'recorded': recorded,
           'recorded_sha256': sha256, 'hash_check': 'not_performed',
           'presence': presence or ('null' if value is None else 'value'),
           'resolved_path': None, 'status': 'unrecorded', 'type': None}
    if value is None or value == '':
        return ref
    if not isinstance(value, str) or '\x00' in value:
        ref['status'] = 'unresolved_invalid_path'
        return ref
    path = Path(value)
    if not path.is_absolute():
        if base is None:
            ref['status'] = 'unresolved_relative_base'
            return ref
        path = base / path
    ref['resolved_path'] = str(path)
    try:
        mode = path.stat().st_mode
        ref['type'] = 'file' if stat.S_ISREG(mode) else 'directory' if stat.S_ISDIR(mode) else 'other'
        ref['status'] = 'present'
    except (FileNotFoundError, NotADirectoryError):
        ref['status'] = 'missing'
    except (OSError, ValueError):
        ref['status'] = 'unresolved_unreadable'
    return ref


def _field_reference(row, field, owner, **kwargs):
    return _reference(row.get(field), owner + '.' + field,
                      presence='missing' if field not in row else 'null' if row[field] is None else 'value',
                      **kwargs)


def _slot(dispatch):
    """Use the recorded identity verbatim, including old absolute output paths."""
    if dispatch.get('status') != 'started':
        return None, 'not_a_started_dispatch'
    if not all(_named(dispatch.get(key)) for key in ('tick_id', 'candidate_id', 'output_dir')):
        return None, 'incomplete_worker_identity'
    started, worker = dispatch.get('worker_started_at'), dispatch.get('worker_slot')
    if (type(started) not in (float, int) or not math.isfinite(started)
            or isinstance(worker, bool) or not isinstance(worker, (int, str))):
        return None, 'incomplete_worker_identity'
    try:
        worker = int(worker)
    except ValueError:
        return None, 'invalid_worker_slot'
    return SimpleNamespace(tick_id=dispatch['tick_id'],
                           cand=SimpleNamespace(candidate_id=dispatch['candidate_id']),
                           out_dir=dispatch['output_dir'], slot_id=worker, launched_at=started), 'derived_exact_identity'


def _receipt(dispatch, slot):
    progress, output = dispatch.get('progress_path'), dispatch.get('output_dir')
    location = worker_receipt_path(output_dir=output, progress_path=progress)
    path = str(location) if location is not None else None
    ref = _reference(path, 'worker_receipts.receipt_path convention', recorded=False)
    receipt = {'reference': ref, 'status': ref['status'], 'record': None, 'capture_sha256': None}
    if ref['status'] != 'present':
        return receipt
    if ref['type'] != 'file':
        receipt['status'] = 'unresolved_not_regular_file'
        return receipt
    try:
        path = Path(ref['resolved_path'])
        # A size check and bounded reads also cover a concurrent oversized rewrite.
        if path.stat().st_size > RECEIPT_LIMIT:
            receipt['status'] = 'unresolved_oversized'
            return receipt
        with path.open('rb') as handle:
            raw = handle.read(RECEIPT_LIMIT + 1)
        with path.open('rb') as handle:
            second = handle.read(RECEIPT_LIMIT + 1)
        if len(raw) > RECEIPT_LIMIT or raw != second:
            receipt['status'] = 'unresolved_changed_during_capture'
            return receipt
        receipt['capture_sha256'] = hashlib.sha256(raw).hexdigest()
        body = json.loads(raw)
        receipt['record'] = body
        if not isinstance(body, dict):
            receipt['status'] = 'unresolved_invalid_receipt'
        elif slot is None:
            receipt['status'] = 'unresolved_worker_identity'
        elif not valid_receipt(body, slot):
            receipt['status'] = 'conflict_worker_identity'
        elif 'dispatch_record' in body and body['dispatch_record'] != dispatch:
            receipt['status'] = 'conflict_dispatch_record'
        else:
            receipt['status'] = 'validated'
    except (OSError, ValueError, TypeError):
        receipt['status'] = 'unresolved_unreadable_receipt'
    return receipt


def _artifact_references(result):
    artifacts = _mapping(result.get('artifacts'))
    refs = []
    special = {'worker_log', 'worker_receipt', 'launch_configuration', 'parent_pdb',
               'native_final_checkpoints', 'af2_protocol_receipt', 'observation_receipt',
               'method_launch', 'observation_launch'}
    for key, value in artifacts.items():
        if not isinstance(key, str) or not (key.endswith(('_path', '_dir')) or key in special):
            continue
        hash_key = key.removesuffix('_path') + '_sha256'
        role = ('native_original' if key in {'native_source_pdb_path', 'native_pdb_path'}
                else 'preserved_structure' if key == 'pdb_path' and artifacts.get('native_source_pdb_path')
                else 'final_structure' if key == 'pdb_path'
                else 'retained_checkpoint_directory' if key == 'native_final_checkpoints'
                else 'recorded_artifact')
        refs.append({**_reference(value, 'ResultRecord.artifacts.' + key,
                                 sha256=artifacts.get(hash_key)), 'role': role})
    # These manifests are already captured metadata, not a native directory scan.
    manifests = artifacts.get('refinement_checkpoint_manifests')
    if isinstance(manifests, str):
        try:
            manifests = json.loads(manifests)
        except ValueError:
            manifests = None
    for item in manifests if isinstance(manifests, list) else []:
        if isinstance(item, dict):
            for key in ('manifest', 'artifact'):
                refs.append({**_field_reference(item, key, 'ResultRecord.artifacts.refinement_checkpoint_manifests',
                                               sha256=item.get(key + '_sha256')),
                             'role': 'retained_checkpoint_' + key})
    return refs


def _inputs(archive, launch, calls):
    refs = []
    if launch is None:
        return refs
    for call in calls:
        if not _named(launch.get('tick_id')) or call.get('tick_id') != launch['tick_id']:
            continue
        contexts = _mapping(call.get('provider_usage')).get('context_calls')
        for ordinal, context in enumerate(contexts if isinstance(contexts, list) else []):
            if not isinstance(context, dict):
                continue
            artifact = _mapping(context.get('input_artifact'))
            item = {'call_id': call.get('call_id'), 'tick_id': call.get('tick_id'),
                    'role': call.get('role'), 'context_ordinal': ordinal,
                    'input_artifact': _field_reference(artifact, 'path', 'LLMCallRecord.provider_usage.context_calls.input_artifact',
                                                       base=archive, sha256=artifact.get('sha256')),
                    'snapshot_id': context.get('snapshot_id'), 'context_record': context}
            snapshot = context.get('snapshot_id')
            path = ('evidence_snapshots/' + snapshot + '.json'
                    if isinstance(snapshot, str) and re.fullmatch(r'[0-9a-f]{64}', snapshot) else None)
            item['evidence_snapshot'] = _reference(path, 'recorded context snapshot_id convention',
                                                    base=archive, recorded=False)
            if snapshot is not None and path is None:
                item['evidence_snapshot']['status'] = 'unresolved_snapshot_id'
            refs.append(item)
    # Old launches can retain a snapshot even when their call history is absent.
    if 'snapshot_id' in launch:
        snapshot = launch['snapshot_id']
        path = ('evidence_snapshots/' + snapshot + '.json'
                if isinstance(snapshot, str) and re.fullmatch(r'[0-9a-f]{64}', snapshot) else None)
        ref = _reference(path, 'LaunchDecision.snapshot_id convention', base=archive, recorded=False)
        if snapshot is not None and path is None:
            ref['status'] = 'unresolved_snapshot_id'
        refs.append({'snapshot_id': snapshot, 'evidence_snapshot': ref, 'source': 'historical_launch'})
    return refs


def collect_execution_files(archive, dispatches, launches, results, calls, *, tick=None):
    """Observe every dispatch; assign result records only to one exact worker key."""
    archive = Path(archive)
    rows, keyed = [], defaultdict(list)
    for dispatch in dispatches:
        unresolved = []
        linked = _dispatch_links([dispatch], launches, dispatch.get('candidate_id'), unresolved=unresolved)
        launch = next((row for row in launches if row.get('launch_id') == dispatch.get('launch_id')), None) if linked else None
        slot, identity_status = _slot(dispatch)
        key = launch_key(slot) if slot is not None else None
        receipt = _receipt(dispatch, slot)
        refs = [_field_reference(dispatch, field, 'DispatchRecord') for field in
                ('output_dir', 'worker_log_path', 'progress_path', 'parent_pdb_path')]
        progress = dispatch.get('progress_path')
        if dispatch.get('worker_log_path') in (None, ''):
            log, lookup_error = resolve_worker_log(
                output_dir=dispatch.get('output_dir'), progress_path=progress,
                probe_relative=False,
            )
            if log is not None:
                ref = _reference(str(log), 'historical worker log convention; log path unrecorded', recorded=False)
                if lookup_error:
                    ref['status'] = 'unresolved_unreadable'
                refs.append(ref)
        # Known checkpoint roots are probes, not claims that a checkpoint was retained.
        if _named(progress):
            refs.extend({**_reference(str(progress_artifact(progress, name)), 'progress_path parent convention', recorded=False),
                         'role': 'checkpoint_directory_probe'}
                        for name in ('native_final_checkpoints', 'refinement_checkpoints'))
        row = {'candidate_id': dispatch.get('candidate_id'), 'launch_id': dispatch.get('launch_id'),
               'dispatch_id': dispatch.get('dispatch_id'), 'recorded_event': dispatch.get('status'),
               'display_event': 'dispatch_deferred' if is_dispatch_deferred(dispatch) else dispatch.get('status'),
               'dispatch_record': dispatch, 'launch_record': launch,
               'launch_link': 'resolved' if linked else (unresolved[0]['reason'] if unresolved else 'missing_candidate_id'),
               'worker_launch_key': key, 'worker_identity_status': identity_status,
               'receipt': receipt, 'files': refs, 'results': [],
               'input_references': _inputs(archive, launch, calls),
               'result_link': 'no_exact_result_record',
               'su_attribution': 'not_derived; original result bins retain recorded scientific labels'}
        rows.append(row)
        if key:
            keyed[key].append(row)
    for matches in keyed.values():
        if len(matches) > 1:
            for row in matches:
                row['worker_identity_status'] = 'ambiguous_worker_identity'
    result_ids = Counter(r.get('result_id') for r in results if _named(r.get('result_id')))
    unassigned = []
    for result in results:
        key = _mapping(result.get('bins')).get('worker_launch_key')
        matches = keyed.get(key, []) if _named(key) else []
        row = matches[0] if len(matches) == 1 else None
        parents = result.get('parent_ids')
        reason = ('unrecorded_worker_launch_key' if not _named(key)
                  else 'unknown_worker_launch_key' if not matches
                  else 'ambiguous_worker_identity' if len(matches) != 1
                  else 'unrecorded_result_id' if not _named(result.get('result_id'))
                  else 'ambiguous_result_id' if result_ids[result['result_id']] != 1
                  else 'conflict_candidate_id' if isinstance(parents, list) and parents and row['candidate_id'] not in parents
                  else row['receipt']['status'] if row['receipt']['status'].startswith('conflict_')
                  else None)
        item = {'result_record': result, 'files': _artifact_references(result)}
        if reason:
            unassigned.append({**item, 'reason': reason})
            if row is not None:
                row['result_link'] = reason
            continue
        item['association'] = ('exact_worker_key_validated_receipt' if row['receipt']['status'] == 'validated'
                               else 'exact_worker_key_receipt_unverified')
        row['results'].append(item)
        row['result_link'] = item['association']
    if tick is not None:
        rows = [row for row in rows if row['dispatch_record'].get('tick_id') == tick
                or _mapping(row['launch_record']).get('tick_id') == tick]
    return {'observed_at': datetime.now(timezone.utc).isoformat(), 'rows': rows,
            'unassigned_results': unassigned,
            'sources': {name: _reference(str(archive / name), 'captured archive record') for name in
                        ('dispatch_records.jsonl', 'launch_decisions.jsonl', 'result_records.jsonl', 'evidence_summaries.jsonl')},
            'scope': 'Derived from captured records. File existence and bounded worker receipts are observed later, '
                     'not transactionally. No native-tree scan or artifact hash verification. Result and cost records '
                     'join by a unique worker_launch_key independently of the selection link; candidate alone never joins. '
                     'Result gpu_h is the recorded charge, not the receipt observation or allocated GPU time. '
                     'No per-execution SU is inferred. Inputs share the exact selection tick; this is not call-level causality. '
                     'Unassigned results cover all captured results, including outside a requested tick.'}


def _esc(value):
    return html.escape(('unknown' if value is None else str(value)).encode('ascii', 'backslashreplace').decode('ascii'), quote=True)


def _file_html(ref, output_dir):
    label = _esc(ref.get('path'))
    path = ref.get('resolved_path')
    if output_dir is not None and path and ref.get('status') == 'present' and ref.get('type') in {'file', 'directory'}:
        relative = os.path.relpath(path, output_dir)
        label = '<a href="' + html.escape(quote(relative, safe='/'), quote=True) + '">' + label + '</a>'
    sha = ref.get('recorded_sha256')
    return ('<div><code>' + label + '</code> — ' + _esc(ref.get('status')) + ' (' + _esc(ref.get('source')) + ')'
            + ('<br>Recorded SHA-256: <code>' + _esc(sha) + '</code>; not rehashed' if sha else '') + '</div>')


def render_execution_files(value, output_dir=None):
    parts = ['<h2>Execution files</h2>', '<p>' + _esc(value.get('scope')) + '</p>',
             '<p>File observations: ' + _esc(value.get('observed_at')) + '</p>',
             '<table><thead><tr><th>Candidate / launch / dispatch</th><th>Recorded event and links</th>',
             '<th>Native / worker / retained files</th><th>Exact results and recorded costs</th><th>Selection input references</th></tr></thead><tbody>']
    for row in value.get('rows', []):
        identity = '<br>'.join(_esc(row.get(key)) for key in ('candidate_id', 'launch_id', 'dispatch_id'))
        state = '<br>'.join(_esc(row.get(key)) for key in ('display_event', 'launch_link', 'worker_identity_status', 'result_link'))
        state += '<br>Receipt: ' + _esc(row['receipt']['status'])
        files = ''.join(_file_html(ref, output_dir) for ref in row['files'] + [row['receipt']['reference']])
        result_html = []
        for item in row['results']:
            result = item['result_record']
            result_html.append('<div>Result <code>' + _esc(result.get('result_id')) + '</code>: '
                               + _esc(result.get('exit_status')) + '; recorded GPU-h: ' + _esc(result.get('gpu_h')) + '</div>')
            result_html.extend('<div>' + _esc(ref['role']) + ': ' + _file_html(ref, output_dir) + '</div>' for ref in item['files'])
        inputs = []
        for item in row['input_references']:
            inputs.append('<div>Call: ' + _esc(item.get('call_id')) + '; snapshot: ' + _esc(item.get('snapshot_id')) + '</div>')
            inputs.extend(_file_html(item[key], output_dir) for key in ('input_artifact', 'evidence_snapshot') if key in item)
        parts.append('<tr>' + ''.join('<td>' + cell + '</td>' for cell in
                     (identity, state, files, ''.join(result_html) or 'No exact result association',
                      ''.join(inputs) or 'Unrecorded or selection unresolved')) + '</tr>')
    parts.append('</tbody></table>')
    parts.append('<p>Unassigned result records: ' + str(len(value.get('unassigned_results', []))) + '. Original records and reasons are retained below.</p>')
    for item in value.get('unassigned_results', []):
        parts.append('<p>Unassigned result <code>' + _esc(item['result_record'].get('result_id'))
                     + '</code>: ' + _esc(item['reason']) + '</p>')
        parts.extend(_file_html(ref, output_dir) for ref in item['files'])
    parts.extend(_file_html(ref, output_dir) for ref in value.get('sources', {}).values())
    return '\n'.join(parts)
