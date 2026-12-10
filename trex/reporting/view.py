"""On-demand HTML view of existing campaign records. No campaign writes or calls.

Preferred command: trex report RUN_OR_ARCHIVE_DIR [NEW_DIR]
Rerun to refresh; --tick selects any recorded role-call tick, including control calls.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import tempfile
import time

from .allocation import collect_report, ordered_call_ticks
from .decisions import call_accounting, decision_view, launch_reasons
from .active_work import completion_capture, review_view
from .health import is_operational_json, operational_health
from .execution_files import collect_execution_files, render_execution_files
from trex.analysis import _read_jsonl
from ..evidence.route_views import family_accounting
from ..evidence.diagnostic_summary import format_diagnostic_summary
from ..dispatch_outcomes import is_dispatch_deferred


FILES = (
    'archive_identity.json', 'result_records.jsonl', 'evidence_summaries.jsonl',
    'llm_call_records.jsonl', 'launch_decisions.jsonl', 'dispatch_records.jsonl',
    'action_candidates.jsonl', 'panel_selections.jsonl', 'hypothesis_cards.jsonl',
    'supervisor_decisions.jsonl', 'sequence_tranches.json', 'scheduler_observations.json',
    'sequence_tranches.events.jsonl',
    'provider_budget.json',
    'controller_errors.jsonl', 'decision_rejections.json', 'context_integrity_stop.json',
    'tranche_wait_state.json', 'operator_interruptions.json',
)


def read_files(root):
    names = set(FILES)
    names.update(p.name for pattern in ('llm_auth_stop_*.json', 'llm_context_stop_*.json')
                 for p in root.glob(pattern))
    return {name: (root/name).read_bytes() for name in sorted(names) if (root/name).is_file()}


def capture(root, attempts=3):
    """Two equal byte reads, not a transactional snapshot across writers."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError('Archive directory does not exist')
    error = None
    for _ in range(attempts):
        try:
            data = read_files(root)
            if not data:
                raise ValueError('No supported archive records')
            for name, raw in data.items():
                if name.endswith('.jsonl') or is_operational_json(name):
                    # Damaged crash archives remain inspectable. The same
                    # tolerant reader below records every rejected line and
                    # labels counts as partial; original bytes/hashes survive.
                    continue
                elif not isinstance(json.loads(raw), dict):
                    raise ValueError(f'Non-object document: {name}')
            if data != read_files(root):
                raise ValueError('Archive changed during capture')
            return data
        except (OSError, ValueError) as exc:
            error = exc
    raise ValueError(f'No stable readable capture after {attempts} attempts: {error}')


def build_view(root, tick=None):
    started = time.monotonic()
    root = Path(root).resolve()
    data = capture(root)
    captured = datetime.now(timezone.utc).isoformat()
    with tempfile.TemporaryDirectory(prefix='trex-view-') as name:
        snap = Path(name)
        for filename, raw in data.items():
            (snap/filename).write_bytes(raw)
        capture_errors = [error for filename in data if filename.endswith('.jsonl')
                          for error in _read_jsonl(snap/filename)[1]]
        health = operational_health(data)
        capture_errors.extend(f"{event['file']}: {event['parse_error']}"
                              for event in health['events'] if event.get('parse_error'))
        evidence, _ = _read_jsonl(snap/'evidence_summaries.jsonl')
        calls, _ = _read_jsonl(snap/'llm_call_records.jsonl')
        review_events, _ = _read_jsonl(snap/'sequence_tranches.events.jsonl')
        completions = completion_capture(root)
        ledger = json.loads(data.get('sequence_tranches.json', b'{}'))
        latest = evidence[-1] if evidence else {}
        call_ticks = ordered_call_ticks(calls)
        wanted = {tick} if tick else set(call_ticks[-5:])
        report = collect_report(snap, tick=tick, decision_ticks=wanted, artifact_root=root, include_active_work=True)
        exact_actions = {}
        dispatch_records = []
        launch_records = []
        for filename in ('launch_decisions.jsonl', 'dispatch_records.jsonl', 'supervisor_decisions.jsonl'):
            records, _ = _read_jsonl(snap/filename)
            if filename == 'dispatch_records.jsonl':
                dispatch_records = records
            elif filename == 'launch_decisions.jsonl':
                launch_records = records
            exact_actions[filename] = [row for row in records if row.get('tick_id') in wanted]
        candidates = {row['candidate_id']: row for row in _read_jsonl(snap/'action_candidates.jsonl')[0]
                      if isinstance(row, dict) and isinstance(row.get('candidate_id'), str)}
        selected = []
        selected_calls = (call for call in calls if call.get('tick_id') in wanted)
        for call, audit in zip(selected_calls, report['exact_role_input_checks'], strict=True):
            selected.append({k: call.get(k) for k in (
                'tick_id', 'role', 'call_id', 'parse_status', 'abstain',
                'fallback_triggered', 'fail_reason', 'tokens_in', 'tokens_out',
                'latency_s', 'response_text')})
            # Only existing parse witnesses, not the full provider telemetry.
            usage = call.get('provider_usage') or {}
            selected[-1]['provider_usage'] = {key: usage[key] for key in (
                'output_normalization', 'output_adapter_attempts', 'card_rejections',
                'evidence_reference_drops', 'controller_owned_field_rejections') if key in usage}
            selected[-1]['input_checks'] = audit['input_artifacts']
            selected[-1]['path_citations'] = audit['path_citations']
            selected[-1]['active_work_inputs'] = audit.pop('active_work_inputs')
            selected[-1]['input_rounds'] = [{key: ctx.get(key) for key in (
                'snapshot_id', 'input_artifact', 'evidence_exposure',
                'decision_dependencies', 'context_packing')}
                for ctx in (call.get('provider_usage') or {}).get('context_calls', [])]
        report['archive'] = str(root)
        report['summary']['archive_root'] = str(root)
        report['parse_errors'] = list(dict.fromkeys(report['parse_errors'] + capture_errors))
        report['data_completeness'] = 'partial' if capture_errors else 'captured_records'
        if capture_errors:
            report['limitations'].insert(0, 'PARTIAL ARCHIVE: malformed rows or operational documents could not be decoded; counts and joins cover readable records only, not complete campaign totals.')
        report['operational_health'] = health
        report['computed_diagnostic_summary'] = format_diagnostic_summary(latest.get('diagnostic_metric_stats', {}))
        # These values are copied from the recorded evidence, not recomputed credit.
        report.update(
            captured_at=captured, snapshot_contract='two equal reads; not a cross-file transaction',
            captured_bytes=sum(map(len, data.values())),
            recorded_family_accounting=family_accounting(latest),
            recorded_routes=latest.get('route_values'),
            resolved_evaluation_policy=latest.get('resolved_evaluation_policy'),
            available_call_ticks=call_ticks, exact_calls=selected,
            exact_action_records=exact_actions,
            launch_reason_details=[{"launch_id": row.get("launch_id"),
                                    "candidate_id": row.get("candidate_id"),
                                    **launch_reasons(row, ledger)}
                                   for row in launch_records
                                   if tick is None or row.get("tick_id") == tick],
            active_work_reviews=[review_view(call, review_events, dispatch_records, completions)
                                 for call in selected],
            decision_call_accounting=call_accounting(calls),
            legacy_unjoined_review_attempts=sum(e.get('event') == 'scientific_review_attempt'
                and not (e.get('payload') or {}).get('tick_id') for e in review_events),
            decision_explanations=[decision_view(call, exact_actions, report['selected_eventual_batches'],
                                                dispatch_records=dispatch_records,
                                                full_launch_records=launch_records,
                                                control_decisions=ledger.get('scientific_decisions', {}),
                                                archive_id=ledger.get('archive_id'), candidates=candidates)
                                   for call in selected],
            evidence_history=[{k: row.get(k) for k in (
                'tick_id', 'elapsed_wall_h', 'strict_count', 'run_su_count',
                'run_su_count_delta', 'ticks_since_last_su', 'gpu_h_since_last_su')}
                for row in evidence],
        )
        from .provider_cost import provider_cost
        report['provider_cost'] = provider_cost(data.get('provider_budget.json'))
        results, _ = _read_jsonl(snap/'result_records.jsonl')
        report['execution_files'] = collect_execution_files(
            root, dispatch_records, launch_records, results, calls, tick=tick)
    report['read_render_preparation_seconds'] = time.monotonic()-started
    return report


def esc(value):
    # Preserve original evidence in JSON, without inventing a translation.
    text = 'unknown' if value is None else str(value)
    return html.escape(text.encode('ascii', 'backslashreplace').decode('ascii'), quote=True)


def block(title, value):
    return f'<details><summary>{esc(title)}</summary><pre>{esc(json.dumps(value, indent=2, ensure_ascii=False))}</pre></details>'


def table(headers, rows):
    return '<table><thead><tr>'+''.join(f'<th>{esc(x)}</th>' for x in headers)+\
        '</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{esc(x)}</td>' for x in r)+'</tr>' for r in rows)+\
        '</tbody></table>'


def _setup_label(setups):
    if not setups:
        return 'none recorded'
    return '; '.join(f"{s.get('method_family')}: " + ', '.join(f'{k}={v}' for k, v in (s.get('config_delta') or {}).items())
                     for s in setups if isinstance(s, dict))


def _execution_label(row):
    statuses = [('dispatch_deferred' if is_dispatch_deferred(record) else str(record.get('status', 'unknown')))
                for record in row.get('dispatch_records', [])]
    if row.get('unresolved_dispatch_records'):
        count = len(row['unresolved_dispatch_records'])
        statuses.append(f"{count} recorded dispatch record(s); launch link unresolved")
    if statuses:
        return '; '.join(statuses)
    return ('execution link unavailable for this proposal' if row['source_field'] == 'cards'
            else 'no matching dispatch record')


def _dispatch_attempt_label(row):
    labels = []
    for record in row.get('dispatch_records', []):
        attempt = record.get('attempt')
        if isinstance(attempt, int) and not isinstance(attempt, bool) and attempt > 0:
            label = str(attempt)
        elif attempt is None and is_dispatch_deferred(record):
            label = 'not applicable'
        else:
            label = 'unknown'
        labels.append(f"{record.get('dispatch_id', 'unknown dispatch')}: {label}")
    return '; '.join(labels) if labels else 'no linked dispatch record'


def render(view, output_dir=None):
    summary = view['summary']; endpoint = summary['endpoint']
    family = view.get('recorded_family_accounting') or {}
    scheduler = view.get('scheduler_record') or {}
    idle = scheduler.get('idle_by_cause_gpu_h') or {}
    intervals = scheduler.get('intervals') or []
    rows = []
    for name in sorted(set(family) | set(summary['started_by_family']) | set(view['families'])):
        values = family.get(name) or {}
        rows.append([name, summary['started_by_family'].get(name, 0), values.get('native_gpu_h'),
                     values.get('canonical_evaluation_gpu_h'), values.get('canonical_L_evaluated'),
                     values.get('strict_rows'), values.get('owned_su'), (values.get('root_credit') or {}).get('su')])
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">',
             '<title>T-REX campaign view</title><style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#183044}h1,h2{color:#173c67}table{border-collapse:collapse;width:100%;margin:16px 0}td,th{padding:9px;border:1px solid #cad4dd;text-align:left}th{background:#eaf0f6}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f8;padding:16px}details{margin:12px 0}summary{cursor:pointer;font-weight:600}.note{padding:14px;background:#fff3d6}code{overflow-wrap:anywhere}</style>',
             '<h1>T-REX · Campaign observability</h1>',
             f'<p><code>{esc(view["archive"])}</code></p><p>Captured: {esc(view["captured_at"])} · Evidence tick: {esc(summary["latest_tick"])}</p>',
             '<p class="note">Saved read-only view. Rerun the command for new data. No scheduler health guarantee. Two equal reads do not make independently written ledgers transactional. Evidence, dispatch and scheduler records may describe different update times.</p>',
             '<p>English presentation. Non-ASCII source text is displayed as escaped code points; report.json preserves the original evidence without translation.</p>',
             '<h2>1. Recorded progress</h2>',
             ('<p class="note">PARTIAL ARCHIVE: malformed rows were excluded. Displayed counts cover readable records, not complete campaign totals.</p>'
              if view.get('data_completeness') == 'partial' else ''),
             block('Recorded operational stops, errors and rejections', view.get('operational_health')),
             table(['Strict records','Online SU','SU / worker-wall GPU-h','Foldseek status','Coverage'],
                   [[endpoint.get('strict_count'),endpoint.get('structure_unique_successes_tm_live'),
                     endpoint.get('run_su_per_allocated_worker_gpu_h_total'),endpoint.get('foldseek_su_status'),endpoint.get('foldseek_su_coverage')]]),
             block('Budget and metric scope', {'budget':summary['budget'],'endpoint':endpoint,
                 'recorded_evaluation_policy':view.get('resolved_evaluation_policy')}),
             '<h2>2. Method use and origin</h2>',
             table(['Method','Started dispatch records','Native GPU-h','Canonical GPU-h','Canonical evaluated','Strict records','Owned SU','Root-origin SU'], rows),
             '<p>Costs and credit: latest recorded evidence. Dispatch counts: captured dispatch ledger (not unique designs). Root-origin SU and owned SU are alternative attribution views; do not add them. Missing accounting is unknown, not zero. Evaluation cost is separate from generation cost.</p>',
             block('Receipt-verified primary observations (different update time possible)',view['families']),
             block('Recorded route / lineage accounting',view.get('recorded_routes')),
             '<h2>3. Waiting and bottlenecks</h2>',
             '<p>These are recorded scheduler classifications, not a new causal diagnosis. Provider latency is not GPU idle time.</p>',
             table(['Recorded idle cause','Cumulative observed GPU-h'],sorted(idle.items(),key=lambda x:x[1],reverse=True)),
             block('Latest recorded scheduler interval and queue', {'interval':intervals[-1] if intervals else None,'queue':scheduler.get('latest_queue'), 'observed_allocation_gpu_h':scheduler.get('allocated_observed_gpu_h')}),
             block('Computed native-diagnostic summary',view.get('computed_diagnostic_summary')),
             '<h2>4. Decision → evidence → action → outcome</h2>',
             '<p>Original role responses below include the model’s stated reasoning and references; these are not proven causal explanations. Input hashes verify file identity, not scientific correctness or that every cited fact was used. Expand input paths to inspect the original context. --tick selects any listed call tick, including middle and control-only ticks.</p>',
             '<p>Reference roles: evidence_refs cites the stated justification, including accumulated route evidence; comparison_refs identifies the proposed comparison records; execution_parent_ref identifies the actual redesign input. The same record may serve more than one role. Cards bind each execution parent inside its method proposal. The description explains an absent comparison. Reference counts are not sample sizes, independent replicates or method-level verdicts. Missing choices are not inferred by this report.</p>',
             block('Available call ticks',view['available_call_ticks'])]
    if not view['exact_calls']:
        parts.append('<p>No recorded calls for this selection; no recent decision substituted.</p>')
    for call, decision in zip(view['exact_calls'], view['decision_explanations'], strict=True):
        parts.append(f'<h3>{esc(decision["tick_id"])} / {esc(decision["role"])} / {esc(decision["call_id"])}</h3>')
        parts.append(block('Original role response and call record', call))
        parts.append(block('Global rationale and input provenance', {k: v for k, v in decision.items() if k != 'proposals'}))
        parts.append(table(['Proposal', 'Method and settings', 'Model explanation', 'Proposed action', 'Recorded execution', 'Dispatch attempt'], [
            [f'{row["source_field"]}[{row["ordinal"]}]', _setup_label(row.get('proposed_setup')),
             row['description'] if isinstance(row.get('description'), str) else
             row['reasoning_trace'] if isinstance(row.get('reasoning_trace'), str) else row.get('stated_reason'),
             row.get('proposed_action'),
             _execution_label(row), _dispatch_attempt_label(row)]
            for row in decision['proposals']]))
        for row in decision['proposals']:
            parts.append(block(f'{row["source_field"]}[{row["ordinal"]}] - citations, execution and eventual outcome', row))
    parts.append('<h3>Recorded reasons by owner</h3>')
    parts.append(table(['Launch', 'Supervisor reasoning', 'System processing reason',
                        'Reasoning link'], [
        [row.get('launch_id'), row.get('reasoning_trace'), row.get('system_reason'),
         row.get('reasoning_source_status')]
        for row in view.get('launch_reason_details', [])]))
    parts += [block('Exact tick-matched action records (including control-only ticks)',view['exact_action_records']),
              block('Active-work review subjects, original input and eventual completion',view.get('active_work_reviews')),
              block('Historical review attempts without tick identity (not guessed)',view.get('legacy_unjoined_review_attempts')),
              block('Execution overview - may contain latest hypothesis revisions; original responses above are authoritative',view['selected_decision_overview']),
              block('Eventual joined outcomes - not facts available at the earlier decision',view['selected_eventual_batches']),
              render_execution_files(view.get('execution_files') or {}, output_dir),
              block('Execution file references and original records', view.get('execution_files')),
              '<h2>5. History and integrity</h2>',
              block('Recorded progress history (all captured evidence ticks)',view['evidence_history']),
              block('Recorded LLM usage (abstain and fallback flags are separate)',summary['llm_usage']),
              block('Re-asks, re-decisions and lookups (counted separately)',view.get('decision_call_accounting')),
              block('Recorded provider cost and allowance (unknown cost stays unresolved)',view.get('provider_cost')),
              block('Capture receipt', {k:view[k] for k in ('source_sha256','result_joins','parse_errors','snapshot_contract','captured_bytes','read_render_preparation_seconds')}),
              block('Reader limitations',view['limitations']), '</html>']
    return '\n'.join(parts)


def write_view(root, output, tick=None):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output == root or root in output.parents:
        raise ValueError('Output must be outside the archive')
    if output.exists():
        raise ValueError('Output must be a fresh directory')
    view = build_view(root, tick)
    page = render(view, output_dir=output)
    output.mkdir(parents=True)
    (output/'index.html').write_text(page)
    (output/'report.json').write_text(json.dumps(view, indent=2, ensure_ascii=False)+'\n')
    return view


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--tick')
    args = p.parse_args()
    value = write_view(args.archive, args.output, args.tick)
    print(json.dumps({'html':str(args.output/'index.html'), 'captured_at':value['captured_at'],
                      'tick':value['summary']['latest_tick'], 'joins':value['result_joins']}))


if __name__ == '__main__':
    main()
