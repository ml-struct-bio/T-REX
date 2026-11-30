"""Deterministic, scope-aware working examples; not a portfolio/scientific score."""
from collections import deque

from .identity import digest
from .structural_progress import progress
from .success_criteria import is_near_miss
from .evaluation_policy import record_policy

PROFILE = 'working_examples_v2'


def group_key(row):
    """Use recorded roots only; unknown roots remain route buckets, not new roots."""
    bins = row.get('bins', {})
    scope = (bins.get('observation_profile'), bins.get('scoring_protocol_sha256'))
    for field in ('structural_root_cluster_id', 'root_ref', 'origin_parent_key'):
        if bins.get(field) is not None:
            return digest([scope, field, bins[field]])
    return digest([scope, 'unknown_root_route', row.get('family')])


def diverse_order(rows):
    groups = {}
    for row in rows:
        groups.setdefault(group_key(row), deque()).append(row)
    while groups:
        for key in list(groups):
            yield groups[key].popleft()
            if not groups[key]:
                del groups[key]


def route_key(row):
    """Generating route of an observation: an L row belongs to its source family."""
    bins = row.get('bins', {})
    return (bins.get('refilter_source_family') or row.get('family'),
            bins.get('observation_profile'), bins.get('scoring_protocol_sha256'))


def select_examples(rows, *, dependencies, admitted, limit):
    """Protect exact obligations; interleave success, parents, gaps, new and contrary data.

    Numeric quality is never ranked across native/canonical protocols. Stable ref
    order breaks ties for successes/parents; recency orders other examples. Root
    buckets diversify each stream, without claiming unmeasured structural clusters.
    The new-route stream offers only routes not yet represented in the view.
    """
    stable = sorted(rows, key=lambda r: digest(r['ref']))
    recent = list(reversed(rows))
    states = {digest(r['ref']): progress(r)['status'] for r in rows}
    canonical = lambda r: states[digest(r['ref'])] in {'strict', 'valid_nonstrict'}
    streams = [
        ('canonical_strict_root_example', [r for r in stable if states[digest(r['ref'])] == 'strict']),
        ('registered_admissible_parent', [r for r in stable if digest(r['ref']) in admitted]),
        ('canonical_near_miss_root_example', [r for r in recent if canonical(r) and is_near_miss(r['metrics'], policy=record_policy(r))]),
        ('new_route_observation', recent),
        ('canonical_nonstrict_outcome_example', [r for r in recent if states[digest(r['ref'])] == 'valid_nonstrict']),
    ]
    queues = [(reason, deque(diverse_order(items))) for reason, items in streams]
    chosen = [r for r in rows if digest(r['ref']) in dependencies]
    reasons = {digest(r['ref']): 'active_question_dependency' for r in chosen}
    represented = {route_key(r) for r in chosen}
    while len(chosen) < limit:
        added = False
        for reason, queue in queues:
            while queue and (digest(queue[0]['ref']) in reasons or (
                    reason == 'new_route_observation' and route_key(queue[0]) in represented)):
                queue.popleft()
            if queue and len(chosen) < limit:
                row = queue.popleft()
                chosen.append(row)
                reasons[digest(row['ref'])] = reason
                represented.add(route_key(row))
                added = True
        if not added:
            break
    # Only after every selection stream is exhausted, spare display space shows the most
    # recent remaining rows under an explicit fill label (not a new-route claim).
    fill = deque(diverse_order(recent))
    while len(chosen) < limit and fill:
        row = fill.popleft()
        if digest(row['ref']) not in reasons:
            chosen.append(row)
            reasons[digest(row['ref'])] = 'recent_observation_fill'
    # Coverage is explicitly labelled: lineage diversity is not structural SU.
    coverage = {}
    for field in ('structural_root_cluster_id', 'root_ref', 'origin_parent_key'):
        all_keys = {digest(r['bins'][field]) for r in rows if r.get('bins', {}).get(field) is not None}
        shown_keys = {digest(r['bins'][field]) for r in chosen if r.get('bins', {}).get(field) is not None}
        coverage[field] = {'known_total': len(all_keys), 'shown': len(shown_keys),
                           'omitted': len(all_keys - shown_keys)}
    routes = {route_key(r) for r in rows}
    shown_routes = {route_key(r) for r in chosen}
    return chosen, reasons, {'profile': PROFILE, 'root_coverage': coverage,
        'route_coverage': {'known_total': len(routes), 'shown': len(shown_routes),
                           'omitted': len(routes - shown_routes)},
        'priority_streams': [reason for reason, _ in streams],
        'new_route_rule': 'most recent row from a route not yet represented in the view',
        'fill_rule': 'recent_observation_fill only after all priority streams are exhausted',
        'quality_scalar': None, 'native_canonical_numeric_ranking': False}
