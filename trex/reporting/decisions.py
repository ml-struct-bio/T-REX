"""Read-only projection of model-stated reasons and exact execution links.

No model calls, new evidence, scientific scoring or alias resolution. Matching a
tick/candidate is not proof that a particular response caused the recorded action.
"""
from collections import Counter
from ..schemas import launch_status_is_selected
import json


def response_object(value):
    """Only an actual JSON object; do not repair/reinterpret old model output."""
    if not isinstance(value, str):
        return None
    try:
        result = json.loads(value)
    except (ValueError, TypeError):
        return None
    return result if isinstance(result, dict) else None


def recorded_response(call):
    """Read literal JSON, or the exact outer object witnessed by runtime hashing.

    A fence/preamble is not an explanation loss if the original parser's object
    hash is recorded. Do not salvage a nested object, invent missing fields or
    treat this display projection as execution authorization.
    """
    raw = call.get('response_text')
    direct = response_object(raw)
    if direct is not None:
        return direct, 'literal_json_object'
    if not isinstance(raw, str):
        return None, 'unavailable'
    usage = call.get('provider_usage') or {}
    if not isinstance(usage, dict):
        return None, 'unavailable'
    receipts = [usage.get('output_normalization')]
    adapters = usage.get('output_adapter_attempts')
    if isinstance(adapters, list):
        receipts.extend(adapters)
    hashes = {r.get('raw_parsed_sha256') for r in receipts if isinstance(r, dict)
              and isinstance(r.get('raw_parsed_sha256'), str)}
    if not hashes or '{' not in raw:
        return None, 'unavailable'
    try:
        parsed, _ = json.JSONDecoder().raw_decode(raw, raw.index('{'))
        from ..identity import digest
        if isinstance(parsed, dict) and digest(parsed) in hashes:
            return parsed, 'runtime_hash_verified_outer_object'
    except (ValueError, TypeError):
        pass
    return None, 'unavailable'


def call_accounting(calls):
    """Re-asks, dependency re-decisions and lookups of one run, counted separately.

    A re-ask is a role call recorded with attempt 1 (``rejection_reinvocation``); a re-decision is a
    ``context_calls`` entry with ``dependency_redecision_required`` (an answer that required a
    dependency re-decision); a lookup is a model context request of an older archive
    (``context_calls`` entry with ``lookup_kind``, granted or refused).
    Calls recorded without an attempt stay unknown.
    """
    by_role = {}
    for call in calls:
        if not isinstance(call, dict):
            continue
        usage = call.get('provider_usage') if isinstance(call.get('provider_usage'), dict) else {}
        row = by_role.setdefault(str(call.get('role') or 'unknown'), {
            'calls': 0, 're_asks': 0, 're_decisions': 0, 'lookups': 0, 'attempt_not_recorded': 0})
        row['calls'] += 1
        attempt = usage.get('rejection_reinvocation')
        if type(attempt) is not int:
            row['attempt_not_recorded'] += 1
        elif attempt >= 1:
            row['re_asks'] += 1
        contexts = usage.get('context_calls') if isinstance(usage.get('context_calls'), list) else []
        row['re_decisions'] += sum(isinstance(ctx, dict) and ctx.get('dependency_redecision_required') is True
                                   for ctx in contexts)
        row['lookups'] += sum(isinstance(ctx, dict) and bool(ctx.get('lookup_kind')) for ctx in contexts)
    totals = {key: sum(row[key] for row in by_role.values())
              for key in ('calls', 're_asks', 're_decisions', 'lookups', 'attempt_not_recorded')}
    return {'totals': totals, 'by_role': by_role,
            'meaning': 'Separate counts: re-asks are whole role calls (rejection_reinvocation >= 1); lookups '
                       '(older archives) are extra provider requests inside one role call; re-decisions '
                       'count answers that required a dependency re-decision (context_calls entries with '
                       'dependency_redecision_required). Calls without a recorded attempt are unknown, not first attempts.'}


def launch_reasons(launch, ledger):
    """Read independently owned reasons; an approval must match the full launch."""
    result = {"reasoning_trace": None, "system_reason": None,
              "reasoning_source_status": "unavailable"}
    if not isinstance(launch, dict):
        return result
    result["system_reason"] = launch.get("system_reason")
    cid, lid = launch.get("candidate_id"), launch.get("launch_id")
    if not all(isinstance(value, str) and value for value in (cid, lid, launch.get("tick_id"))):
        return result
    if not isinstance(ledger, dict) or not isinstance(ledger.get("batches"), dict):
        return result
    batches = ledger["batches"]
    batch = batches.get(cid)
    related = [row for row in batches.values() if isinstance(row, dict)
               and (row.get("candidate_id") == cid
                    or (isinstance(row.get("approved_launch"), dict)
                        and row["approved_launch"].get("launch_id") == lid))]
    if len(related) > 1:
        return {**result, "reasoning_source_status": "conflict"}
    if not isinstance(batch, dict):
        return result
    approved = batch.get("approved_launch")
    candidate = batch.get("approved_candidate")
    if not isinstance(approved, dict):
        return result
    from ..identity import digest
    try:
        same_launch = digest(approved) == digest(launch)
    except (TypeError, ValueError):
        same_launch = False
    if (batch.get("candidate_id") != cid or not isinstance(candidate, dict)
            or candidate.get("candidate_id") != cid or not same_launch):
        return {**result, "reasoning_source_status": "conflict"}
    wave = batch.get("wave_request_id")
    decisions = ledger.get("scientific_decisions")
    if not isinstance(wave, str) or not wave or not isinstance(decisions, dict):
        return result
    decision = decisions.get(wave)
    if not isinstance(decision, dict):
        return result
    approved_ids = decision.get("approved_candidate_ids")
    if not isinstance(approved_ids, list) or cid not in approved_ids:
        return {**result, "reasoning_source_status": "conflict"}
    expectations = decision.get("launch_expectations")
    expectation = expectations.get(cid) if isinstance(expectations, dict) else None
    trace = expectation.get("reasoning_trace") if isinstance(expectation, dict) else None
    if isinstance(trace, str):
        result.update(reasoning_trace=trace, reasoning_source_status="matched_approval")
    return result


def _matching(rows, tick, candidate):
    if not isinstance(tick, str) or not tick or not isinstance(candidate, str) or not candidate:
        return []
    return [row for row in rows if isinstance(row, dict)
            and row.get('tick_id') == tick and row.get('candidate_id') == candidate]


def _dispatch_links(rows, launches, candidate, *, full_launch_records=None, unresolved=None):
    """Resolve against all captured launches; retain unresolved raw facts separately."""
    if not isinstance(candidate, str) or not candidate:
        return []
    all_launches = launches if full_launch_records is None else full_launch_records
    index = {}
    for launch in all_launches:
        if not isinstance(launch, dict):
            continue
        lid = launch.get('launch_id')
        if isinstance(lid, str) and lid:
            index[lid] = None if lid in index else launch
    launch_ids = {r['launch_id'] for r in launches
                  if isinstance(r.get('launch_id'), str) and r['launch_id']}
    linked = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        lid = row.get('launch_id')
        named = isinstance(lid, str) and bool(lid)
        if row.get('candidate_id') != candidate and not (named and lid in launch_ids):
            continue
        source = index.get(lid) if named else None
        if not named:
            reason = 'missing_launch_id'
        elif lid not in index:
            reason = 'unknown_launch_id'
        elif source is None:
            reason = 'ambiguous_launch_id'
        elif (row.get('candidate_id') != candidate
              or source.get('candidate_id') != row.get('candidate_id')):
            reason = 'candidate_mismatch'
        elif not launch_status_is_selected(source.get('status')):
            reason = 'launch_not_selected'
        else:
            if lid in launch_ids:
                linked.append(row)
            continue  # A valid different selection is not this proposal's execution.
        if unresolved is not None:
            unresolved.append({'dispatch_record': row, 'reason': reason})
    return linked


def _outcome(batches, tick, candidate):
    matches = []
    if isinstance(tick, str) and tick and isinstance(candidate, str) and candidate:
        for batch in batches:
            launch = batch.get('approved_launch') or {}
            if (isinstance(launch, dict) and launch.get('tick_id') == tick
                    and launch.get('candidate_id') == candidate and batch.get('candidate_id') == candidate):
                matches.append(batch)
    if len(matches) != 1:
        return {'status': 'unavailable' if not matches else 'ambiguous', 'match_count': len(matches)}
    batch = matches[0]
    observations = batch.get('observations') or []
    return {
        'status': 'joined_eventual_batch', 'match_count': 1,
        'scope': 'At report time; not evidence available when the decision was made.',
        'approved_launch': batch.get('approved_launch'),
        'approved_candidate': batch.get('approved_candidate'),
        'batch_sealed': batch.get('batch_sealed'), 'dispatch_state': batch.get('dispatch_state'),
        'native_batch_gpu_h': batch.get('charged_gpu_h'),
        'cost_scope': 'Native batch charge only; excludes separately charged evaluations.',
        'observation_states': dict(Counter(obs.get('status', 'unknown') for obs in observations)),
        'observations': observations,
        'incremental_su': None,
        'credit_note': 'Per-proposal incremental SU is not inferred from structural metrics or strict counts.',
    }


def decision_view(call, action_records, batches, *, dispatch_records=None, full_launch_records=None,
                  control_decisions=None, archive_id=None, candidates=None):
    """Copy explanations verbatim and attach narrowly scoped recorded links."""
    parsed, response_source = recorded_response(call)
    result = {
        'call_id': call.get('call_id'), 'tick_id': call.get('tick_id'), 'role': call.get('role'),
        'response_status': 'json_object' if parsed is not None else 'unavailable_or_not_json_object',
        'response_source': response_source,
        'runtime_parse_status': call.get('parse_status'),
        'recorded_abstain': call.get('abstain'), 'recorded_fallback': call.get('fallback_triggered'),
        'input_checks': call.get('input_checks', []),
        'input_rounds': call.get('input_rounds', []),
        'path_citations': call.get('path_citations', []),
        'interpretation': 'Model-stated explanation, not a causal diagnosis. Citations are as recorded; aliases are not rebound.',
        'proposals': [],
    }
    if parsed is None:
        return result
    result['response_abstain'] = parsed.get('abstain')
    result['global_rationale'] = parsed.get('rationale')
    result['response_fail_reason'] = parsed.get('fail_reason')
    all_launches = (action_records.get('launch_decisions.jsonl', [])
                    if full_launch_records is None else full_launch_records)
    for field in ('cards', 'candidate_decisions', 'actions'):
        items = parsed.get(field, [])
        if not isinstance(items, list):
            result.setdefault('malformed_fields', []).append(field)
            continue
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                result['proposals'].append({'source_field': field, 'ordinal': index, 'status': 'malformed_entry'})
                continue
            subject = item.get('subject_ref') if field == 'actions' else None
            candidate = (item.get('candidate_id') if field == 'candidate_decisions' else
                         subject.get('local_id') if isinstance(subject, dict) and subject.get('kind') == 'candidate'
                         else None)
            tick = call.get('tick_id')
            launches = _matching(all_launches, tick, candidate)
            unresolved_dispatches = []
            linked_dispatches = _dispatch_links(
                action_records.get('dispatch_records.jsonl', []) if dispatch_records is None else dispatch_records,
                launches, candidate, full_launch_records=all_launches, unresolved=unresolved_dispatches)
            row = {'source_field': field, 'ordinal': index, 'status': 'recorded_proposal',
                   'candidate_id': candidate, 'request_id': item.get('request_id'),
                   **({"description": item.get("description")} if field == "cards" else {}),
                   "reasoning_trace": item.get("reasoning_trace"),
                   "stated_reason": (item.get("description") if field == "cards" else
                                     item.get("reason") if field == "actions" else item.get("reasoning_trace")),
                   'global_rank': item.get('global_rank'),
                   **({'method_proposals': item['proposals']} if field == 'cards' and 'proposals' in item else {}),
                   'proposed_setup': [{'method_family': p.get('method_family'), 'config_delta': p.get('config_delta')}
                                      for p in ((item.get('proposals') if isinstance(item.get('proposals'), list) else []) if field == 'cards' else
                                                [(candidates or {}).get(candidate)] if candidate else [])
                                      if isinstance(p, dict)],
                   'proposed_action': item.get('action') or (
                       f"{item['mode']}, rank {item.get('global_rank')}" if item.get('mode') else None),
                   'citations_as_recorded': {key: item[key] for key in (
                       'evidence_refs', 'comparison_refs', 'primary_comparison_ref',
                       'execution_parent_ref', 'reason_refs', 'subject_ref') if key in item},
                   'citation_resolution': 'See path_citations for literal input paths checked for this call. Other references are shown as recorded.',
                   'launch_records': launches,
                   'dispatch_records': linked_dispatches,
                   'unresolved_dispatch_records': unresolved_dispatches,
                   'eventual_outcome': _outcome(batches, tick, candidate),
                   'join_scope': 'Selection records: exact tick_id + candidate_id. Dispatch: unique selected launch_id + candidate_id in the full captured launch set, including later ticks. Unresolved entries preserve observed records without attributing execution to this proposal. No call-level causal attribution; repeated role calls may share these links.'}
            if candidate is None:
                row['join_scope'] = 'No stable candidate identity in this response entry; execution/outcome not inferred.'
            if field == 'actions':
                from .control import application
                row['control_application'] = application(call, item, control_decisions or {}, archive_id)
            result['proposals'].append(row)
    return result
