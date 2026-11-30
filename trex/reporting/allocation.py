"""Offline campaign report using existing readers; never imported by the controller.

No model calls, new evidence, scientific decisions or archive writes. Prefer a
completed archive. If inspected source files change while reading, refuse to
publish a mixed-time report. This is not an atomic snapshot of a live campaign.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from trex.analysis import campaign_summary, decision_trace, _read_jsonl
from trex.identity import digest
from ..llm.input_audit import read_call_inputs
from ..evidence_refs import cited_strings, wire_path_citations
from .decisions import recorded_response
from .active_work import input_work
from .outcomes import execution_outcomes


def fingerprint(root):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.iterdir()) if p.is_file() and p.suffix in {'.json', '.jsonl'}}


def ordered_call_ticks(calls):
    return list(dict.fromkeys(call['tick_id'] for call in calls if call.get('tick_id')))


def collect_report(root: Path, *, tick: str | None = None, decision_ticks: set[str] | None = None,
                   artifact_root: Path | None = None, include_active_work: bool = False):
    root = root.resolve()
    # Live reports read captured ledgers in a temporary directory. Relative
    # input-artifact paths still belong to the original archive, not that copy
    # or the reader's working directory.
    artifact_root = root if artifact_root is None else Path(artifact_root).resolve()
    before = fingerprint(root)
    summary = campaign_summary(root)
    outcomes = execution_outcomes(root)
    calls, call_errors = _read_jsonl(root/'llm_call_records.jsonl')
    call_ticks = ordered_call_ticks(calls)
    if tick:
        requested = [tick]
    elif decision_ticks is not None:
        requested = [value for value in call_ticks if value in decision_ticks]
    elif call_ticks:
        requested = call_ticks[-5:]
    else:
        requested = None  # Evidence-only archives still have a historical overview.
    selected = decision_trace(root, limit=5, tick_ids=requested)
    if tick:
        selected = [row for row in selected if row['tick_id'] == tick]
    selected_ticks = {row['tick_id'] for row in selected}
    role_inputs = []
    for call in calls:
        if call.get('tick_id') not in selected_ticks:
            continue
        artifacts, rounds = read_call_inputs(call.get('provider_usage'), artifact_root)
        response, _ = recorded_response(call)
        citations = wire_path_citations(cited_strings(response), rounds=rounds)
        role_inputs.append({'tick_id':call.get('tick_id'), 'role':call.get('role'),
                            'call_id':call.get('call_id'), 'input_artifacts':artifacts, 'path_citations':citations,
                            'raw_response_location':'llm_call_records.jsonl: response_text',
                            'abstain':call.get('abstain'), 'fallback':call.get('fallback_triggered')})
        if include_active_work:
            role_inputs[-1]['active_work_inputs'] = input_work(artifacts, rounds)
    rows, errors = _read_jsonl(root/'result_records.jsonl')
    identity_path = root/'archive_identity.json'
    archive_id = json.loads(identity_path.read_text()).get('archive_id') if identity_path.exists() else None
    by_id = {}
    for row in rows:
        by_id.setdefault(row.get('result_id'), []).append(row)
    families = {}
    joins = Counter()
    selected_batches = []
    wanted = {launch['candidate_id'] for row in selected for launch in row['launches']}
    for batch in outcomes.get('batches', []):
        family = batch.get('method_family') or 'unknown'
        group = families.setdefault(family, {'batches':0, 'native_batch_charged_gpu_h':0.0,
                                             'observation_states':Counter(), 'verified_completed_primary':0,
                                             'recorded_strict_observations':0})
        group['batches'] += 1
        group['native_batch_charged_gpu_h'] += batch['charged_gpu_h']
        for obs in batch['observations']:
            group['observation_states'][obs['status']] += 1
            ref = obs.get('receipt_ref') or {}
            matches = by_id.get(ref.get('local_id'), [])
            verified = (archive_id is not None and ref.get('archive_id') == archive_id
                        and ref.get('kind') == 'result' and len(matches) == 1
                        and digest(matches[0]) == ref.get('row_sha256'))
            if not verified:
                obs['metrics'] = None
                obs['result_join'] = 'unverified' if ref else 'not_recorded'
            joins[obs['result_join']] += 1
            if verified and obs['status']=='complete' and obs['canonical_primary']:
                group['verified_completed_primary'] += 1
                group['recorded_strict_observations'] += (matches[0].get('bins') or {}).get('canonical_evaluation_class') == 'strict'
        if batch['candidate_id'] in wanted:
            selected_batches.append(batch)
    scheduler_path = root/'scheduler_observations.json'
    scheduler = json.loads(scheduler_path.read_text()) if scheduler_path.exists() else None
    if fingerprint(root) != before:
        raise ValueError('Archive changed during reading; use a stable snapshot')
    return {'archive':str(root), 'source_sha256':before, 'summary':summary,
            'families':families, 'scheduler_record':scheduler,
            'selected_decision_overview':selected, 'selected_eventual_batches':selected_batches,
            'exact_role_input_checks':role_inputs, 'result_joins':dict(joins),
            'parse_errors':call_errors+errors, 'requested_tick':tick,
            'limitations':[
                'Decision overview may show the latest hypothesis revision; use exact role inputs and original response.',
                'Outcome at audit time is not evidence available at the decision time.',
                'Strict labels are recorded observations, not unique sequences or per-launch incremental SU.',
                'Native batch charges exclude separate evaluation charges; scheduler allocation is a different denominator.',
                'No causal method comparison, model judgment, new runtime policy or token savings are claimed.']}


def write_report(root, output, *, tick=None):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output == root or root in output.parents:
        raise ValueError('Report output must be outside the archive')
    if output.exists():
        raise ValueError('Use a fresh report directory')
    report = collect_report(root, tick=tick)
    output.mkdir(parents=True)
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    lines = ['# Campaign allocation trace', '', f'Archive: `{root}`', '',
             'Generated from existing records; no campaign or provider calls.', '',
             '| Family | Batches | Native batch GPU-h | Verified primary observations | Recorded strict observations |',
             '|---|---:|---:|---:|---:|']
    for family, row in sorted(report['families'].items()):
        lines.append(f"| {family} | {row['batches']} | {row['native_batch_charged_gpu_h']:.3f} | {row['verified_completed_primary']} | {row['recorded_strict_observations']} |")
    lines += ['', '## Trace and integrity', '',
              f"Requested tick: `{tick or 'latest overview (up to five)'}`. Detailed joins and exact-input checks: `report.json`.",
              f"Result joins: `{report['result_joins']}`. Parse errors: {len(report['parse_errors'])}.",
              '', '## Interpretation limits', '']
    lines += ['- '+s for s in report['limitations']]
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--tick')
    args = parser.parse_args()
    report = write_report(args.archive,args.output,tick=args.tick)
    print(json.dumps({'output':str(args.output), 'joins':report['result_joins'],
                      'parse_errors':len(report['parse_errors'])}))


if __name__=='__main__':
    main()
