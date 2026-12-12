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
from types import SimpleNamespace
import time

from .allocation import collect_report, ordered_call_ticks
from .decisions import call_accounting, decision_view, launch_reasons
from .active_work import completion_capture, review_view
from .health import is_operational_json, operational_health
from .execution_files import collect_execution_files
from trex.analysis import _read_jsonl
from ..evidence.route_views import family_accounting
from ..evidence.route_ledger import LAUNCH_STATES
from ..evidence.diagnostic_summary import format_diagnostic_summary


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
    data = {name: (root/name).read_bytes() for name in sorted(names) if (root/name).is_file()}
    from ..execution.ledger_store import JOURNAL_FILE, _encode
    if 'sequence_tranches.json' in data and (root/JOURNAL_FILE).is_file():
        # The committed ledger is the snapshot plus its journal: capture its folded encoding.
        from ..execution.tranches import load_state
        data['sequence_tranches.json'] = _encode(load_state(root)).encode()
    return data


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


def build_view(root, tick=None, ticks=5):
    from ..campaign.status import _method_table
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
        wanted = {tick} if tick else set(call_ticks[-ticks:])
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
            method_table=_method_table(SimpleNamespace(route_ledger=latest.get('route_ledger'))),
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


def esc(value, missing='not recorded'):
    return html.escape(missing if value is None else str(value), quote=True)


def table(headers, rows):
    return '<table><thead><tr>'+''.join(f'<th>{esc(x)}</th>' for x in headers)+\
        '</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{esc(x)}</td>' for x in r)+'</tr>' for r in rows)+\
        '</tbody></table>'


def _setup_label(setups):
    if not setups:
        return 'no method (control action)'
    return '; '.join(f"{s.get('method_family')}: " + (', '.join(f'{k}={v}' for k, v in (s.get('config_delta') or {}).items())
                                                       or 'default settings')
                     for s in setups if isinstance(s, dict))


def _outcome_label(row):
    if row['source_field'] == 'cards':
        return 'Planner proposal; the Supervisor decides'
    outcome = row.get('eventual_outcome') or {}
    if outcome.get('status') != 'joined_eventual_batch':
        return 'not started' if row['source_field'] == 'candidate_decisions' else 'no design launch linked'
    if outcome.get('dispatch_state') != 'closed':
        return 'approved, ' + LAUNCH_STATES.get(outcome.get('dispatch_state'), str(outcome.get('dispatch_state')))
    designs = sum((outcome.get('observation_states') or {}).values())
    return f'finished, {designs} designs evaluated' if designs else 'finished, no designs'


def _number(value, digits=2):
    return 'not recorded yet' if value is None else f'{value:.{digits}f}' if isinstance(value, float) else value


def render(view):
    summary = view['summary']; endpoint = summary['endpoint']; budget = summary['budget']
    cards = [('Elapsed (h)', budget.get('elapsed_wall_h')), ('Remaining (h)', budget.get('remaining_wall_h')),
             ('Worker GPU-h', budget.get('allocated_worker_gpu_h_total')),
             ('Strict successes', endpoint.get('strict_count')), ('SU', endpoint.get('structure_unique_successes_tm_live')),
             ('SU / GPU-h', endpoint.get('run_su_per_allocated_worker_gpu_h_total'))]
    names = {'own': '', 'proteinmpnn_redesign': ', ProteinMPNN redesign', 'solublempnn_redesign': ', SolubleMPNN redesign'}
    methods = [[root + suffix, cell['launches'], f"{cell['gpu_h']:.2f}", cell['evaluated'], cell['strict'], cell['su']]
               for root, parts in (view.get('method_table') or {}).items()
               for part, suffix in names.items() if (cell := parts[part])['launches'] or cell['gpu_h']]
    methods.append(['AF2 evaluation (started by the controller)', summary['started_by_family'].get('structure_refilter', 0),
                    'counted in the method rows', '-', '-', '-'])
    usage = summary['llm_usage']
    stops = [event['file'] for event in (view.get('operational_health') or {}).get('events', [])]
    decisions = [[decision['tick_id'], decision['role'],
                  f'card {row["ordinal"] + 1}' if row['source_field'] == 'cards' else
                  'candidate' if row['source_field'] == 'candidate_decisions' else 'action',
                  _setup_label(row.get('proposed_setup')),
                  'proposal' if row['source_field'] == 'cards' else row.get('proposed_action') or 'not recorded',
                  row.get('stated_reason') or row.get('description') or row.get('reasoning_trace') or 'no reason recorded',
                  _outcome_label(row)]
                 for decision in view['decision_explanations'] for row in decision['proposals']]
    shown = list(dict.fromkeys(row[0] for row in decisions))
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">',
             '<title>T-REX run report</title><style>body{font:15px system-ui;max-width:1500px;margin:28px auto;padding:0 20px;color:#183044}h1{font-size:24px;margin:0 0 4px}h2{font-size:19px;margin:28px 0 8px}table{border-collapse:collapse;width:100%}td,th{padding:7px 9px;border:1px solid #d5dde5;vertical-align:top;text-align:left}th{background:#eef2f7}.d td:nth-child(6){width:40%}.d td:nth-child(7){width:13%}.sub,.note{color:#5a6b7b}.note{font-size:13px;margin-top:6px}.warn{padding:10px;background:#fff3d6}.cards{display:flex;flex-wrap:wrap;gap:12px}.card{border:1px solid #d5dde5;border-radius:8px;padding:10px 14px;min-width:150px}.card b{display:block;font-size:22px}code{overflow-wrap:anywhere}</style>',
             '<h1>T-REX run report</h1>',
             f'<p class="sub">{esc(", ".join(summary.get("target_ids") or []))} · latest evidence {esc(summary["latest_tick"])} · captured {esc(view["captured_at"])}<br><code>{esc(view["archive"])}</code></p>',
             ('<p class="warn">PARTIAL ARCHIVE: malformed rows were excluded. Counts cover readable records only.</p>'
              if view.get('data_completeness') == 'partial' else ''),
             '<div class="cards">' + ''.join(f'<div class="card">{esc(name)}<b>{esc(_number(value))}</b></div>' for name, value in cards) + '</div>',
             f'<p class="note">Live values; the final SU of a run comes from trex readout. LLM calls: {esc(usage.get("calls"))}'
             + ''.join(f', {esc(role)} {esc(row.get("calls"))}' for role, row in (usage.get('by_role') or {}).items())
             + (f'. Recorded stops, errors and rejections: {esc(", ".join(stops))}' if stops else '') + '.</p>',
             '<h2>Methods</h2>',
             table(['Method', 'Launches', 'GPU-h', 'Designs evaluated', 'Strict', 'SU'], methods),
             '<p class="note">Same counts as trex status. GPU-h: job GPU-hours of the method, generation plus AF2 evaluation; idle GPU time is not in any row. SU is credited to the method that made the design.</p>',
             f'<h2>Decisions ({esc(", ".join(shown) or "none recorded")})</h2>',
             '<div class="d">' + table(['Tick', 'Role', 'Item', 'Method and settings', 'Decision', 'Reason (as written by the LLM)', 'Outcome'], decisions) + '</div>'
             if decisions else '<p>No recorded decisions for this selection.</p>',
             '<p class="note">Use --ticks N for more decision rounds or --tick TICK for one. LLM responses, cited evidence and file links: report.json; LLM inputs: archive/llm_inputs/.</p>',
             '</html>']
    return '\n'.join(parts)


def write_view(root, output, tick=None, ticks=5):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output == root or root in output.parents:
        raise ValueError('Output must be outside the archive')
    if output.exists():
        raise ValueError('Output must be a fresh directory')
    view = build_view(root, tick, ticks)
    page = render(view)
    output.mkdir(parents=True)
    (output/'index.html').write_text(page, encoding='utf-8')
    (output/'report.json').write_text(json.dumps(view, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    return view


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--tick')
    p.add_argument('--ticks', type=int, default=5)
    args = p.parse_args()
    value = write_view(args.archive, args.output, args.tick, args.ticks)
    print(json.dumps({'html':str(args.output/'index.html'), 'captured_at':value['captured_at'],
                      'tick':value['summary']['latest_tick'], 'joins':value['result_joins']}))


if __name__ == '__main__':
    main()
