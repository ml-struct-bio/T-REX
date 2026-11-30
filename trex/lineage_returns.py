"""Read-only, snapshot-scoped returns on an original design backbone.

Uses the current strict-only SU assignment, never structural-root cluster IDs.
Cohorts are launch identities, not independent biological replicates or a policy.
"""
from collections import Counter
from math import isfinite

from .identity import RecordRef, digest
from .schemas import to_jsonable
from .evidence.attribution import _su_key, is_canonical_su_record, resolve_generating_record
from .evidence.route_ledger import _is_L_row


def build(origin, entries, root_map, results, spawning, state, *, su_status):
    """Only visible exact original rows can inherit a verified root.

    `results` is the tick's classified pool. Metrics and non-clustering identity
    must agree with the archived row; Foldseek's presentation bins may differ.
    Missing input yields unavailable, never an inferred zero return.
    """
    if root_map is None or results is None:
        return [], {}
    visible = {ref.local_id: (ref, row) for ref, row in entries if ref.kind == 'result'}
    roots = {rid: root_map.origin_of(ref) for rid, (ref, _) in visible.items()}
    by_id, eligible, excluded = {}, [], []
    for result in results:
        original = visible.get(result.result_id)
        if original is None:
            continue
        row = original[1]
        classified = to_jsonable(result)
        # The live pipeline validates/reconstructs chain annotations before
        # clustering. Those derived annotations can legitimately differ from the
        # archived ones; source artifact paths and other identity fields cannot.
        from .output_identity import MAP_KEY, STATUS_KEY
        derived = {MAP_KEY, 'binder_chain', 'binder_chain_id', 'target_chains'} if (
            result.bins.get(STATUS_KEY) in {'verified', 'unresolved'}) else set()
        def stable(value):
            return {**{k: v for k, v in value.items() if k not in {'bins', 'artifacts'}},
                    'artifacts': {k: v for k, v in (value.get('artifacts') or {}).items() if k not in derived}}
        if stable(classified) != stable(row):
            excluded.append(result.result_id)
            continue
        by_id[result.result_id] = result
        eligible.append(result)
    batches = state.get('batches') or {}
    groups = {}

    def group(root):
        if root not in visible:
            return None
        return groups.setdefault(root, {'cohorts': {}, 'unassigned': []})

    def cohort(root, bid, family=None):
        g = group(root)
        if g is None:
            return None
        batch = batches.get(bid, {})
        return g['cohorts'].setdefault(bid, {
            'batch_id': bid, 'method_family': batch.get('method_family') or family,
            'approved_at': batch.get('approved_at'), 'dispatch_state': batch.get('dispatch_state', 'unrecorded'),
            'observation_statuses': dict(Counter((state.get('obligations', {}).get(oid) or {}).get('status', 'unknown')
                                               for oid in batch.get('observation_ids', []))),
            'native_gpu_h': 0., 'canonical_evaluation_gpu_h': 0., 'missing_cost_rows': 0,
            'canonical_L_rows': 0, 'strict_rows': 0, 'owned_su': 0, 'strict_without_su_key': 0,
            'result_ids': []})

    # Zero-output and still pending redesign launches retain their existence.
    for bid, batch in batches.items():
        candidate = batch.get('approved_candidate') or {}
        family = batch.get('method_family') or candidate.get('method_family') or ''
        if family.startswith('observation_') or family == 'structure_refilter':
            continue
        parent = (candidate.get('intent_contract') or {}).get('execution_parent_ref')
        root = root_map.origin_of(parent)
        if root is not None:
            cohort(root, bid, candidate.get('method_family'))
    owners = set()
    for result in eligible:
        strict = is_canonical_su_record(result, spawning)
        key = _su_key(result) if strict else None
        owns = key is not None and key not in owners and su_status == 'ok'
        if key is not None:
            owners.add(key)  # An unknown lineage must not give its SU to a later duplicate.
        root = roots.get(result.result_id)
        if root is None:
            continue
        is_l = _is_L_row(result, spawning)
        if result.method_family.startswith('observation_') or (result.method_family == 'structure_refilter' and not is_l):
            continue
        gen = resolve_generating_record(result, by_result_id=by_id, spawning_actions=spawning)
        action = spawning.get(gen.result_id)
        bid = action.candidate_id if action else None
        if bid is None:
            group(root)['unassigned'].append(result.result_id)
        row = cohort(root, bid, gen.method_family)
        cost = result.gpu_h
        if not isinstance(cost, (int, float)) or isinstance(cost, bool) or not isfinite(cost) or cost < 0:
            row['missing_cost_rows'] += 1
        else:
            row['canonical_evaluation_gpu_h' if is_l else 'native_gpu_h'] += cost
        row['canonical_L_rows'] += int(is_l)
        row['strict_rows'] += int(strict)
        row['owned_su'] += int(owns)
        row['strict_without_su_key'] += int(strict and key is None)
        row['result_ids'].append(result.result_id)

    pool_sha = digest([(r.result_id, r.bins) for r in eligible])
    state_sha = digest(state)
    out, summaries = [], {}
    for root, data in sorted(groups.items()):
        cohorts = list(data['cohorts'].values())
        # Recorded approval times, not arbitrary ID/iteration order, define recency.
        ordered = sorted((c for c in cohorts if isinstance(c['approved_at'], (int, float))),
                         key=lambda c: (c['approved_at'], c['batch_id'] or ''))
        recent = ordered[-3:]

        def stats(rows):
            fields = ('strict_rows', 'owned_su', 'canonical_L_rows', 'native_gpu_h', 'canonical_evaluation_gpu_h',
                      'missing_cost_rows', 'strict_without_su_key')
            value = {k: sum(c[k] for c in rows) for k in fields}
            value['native_gpu_h'] = round(value['native_gpu_h'], 6)
            value['canonical_evaluation_gpu_h'] = round(value['canonical_evaluation_gpu_h'], 6)
            value['recorded_total_gpu_h'] = round(value['native_gpu_h'] + value['canonical_evaluation_gpu_h'], 6)
            value['launches'] = sum(c['batch_id'] is not None for c in rows)
            value['dispatch_states'] = dict(Counter(c['dispatch_state'] for c in rows))
            statuses = Counter()
            for c in rows:
                statuses.update(c['observation_statuses'])
            value['observation_statuses'] = dict(statuses)
            if su_status != 'ok' or value['strict_without_su_key'] or excluded:
                value['owned_su'] = None
            value['owned_su_per_recorded_gpu_h'] = (round(value['owned_su'] / value['recorded_total_gpu_h'], 6)
                if value['owned_su'] is not None and value['recorded_total_gpu_h'] > 0
                and not value['missing_cost_rows'] else None)
            return value

        row = {'schema': 'trex.lineage-returns.v1', 'excluded_changed_result_ids': excluded, 'root_ref': visible[root][0].to_dict(),
               'ledger_revision': state.get('revision'), 'ledger_sha256': state_sha,
               'classified_pool_sha256': pool_sha,
               'su_status': su_status, 'total': stats(cohorts), 'recent': stats(recent),
               'recent_batch_ids': [c['batch_id'] for c in recent],
               'cohorts': cohorts, 'unassigned_result_ids': data['unassigned'],
               'cohorts_without_ordering_time': len(cohorts) - len(ordered),
               'meaning': 'Recorded results at this snapshot; owned SU uses first strict cluster owner. '
                          'Recent = last up to 3 launches by recorded approval time, including pending; '
                          'late evaluations accrue to their original launch. Observation status counts are batch-obligation associations. '
                          'Not 3 independent replicates. '
                          'Strict rows are not unique sequences. Costs are recorded native + canonical L '
                          'process GPU-h, exclude idle/advisory/unrecorded work, not worker-wall cost. '
                          'Same-root groups overlap neither each other nor their own cohorts; do not add total and recent.'}
        ref = RecordRef(origin, 'receipt', 'lineage_returns:' + root, digest(row))
        out.append((ref, row))
        summaries[root] = {'detail_ref': ref.to_dict(), 'root_ref': row['root_ref'],
                           'total': row['total'], 'recent': row['recent'],
                           'recent_batch_ids': row['recent_batch_ids'],
                           'cohorts_without_ordering_time': row['cohorts_without_ordering_time']}
    return out, {rid: summaries[root] for rid, root in roots.items() if root in summaries}
