"""Exact recorded control application; independent of native progress visibility."""
import re

from ..decision_memory import nonrejected_actions


def application(call, action, decisions, archive_id):
    """A matching durable action is not proof of hidden reasoning or call causality.

    Never equate a proposal, current stop flag, or nearby timestamp with an
    applied action. Alias-only historical responses stay unresolved here.
    """
    unknown = {'status': 'unavailable', 'meaning': 'No exact durable control action match.'}
    subject = action.get('subject_ref')
    tick = call.get('tick_id')
    if (call.get('role') != 'supervisor' or not isinstance(tick, str) or not tick or not archive_id
            or not isinstance(subject, dict) or subject.get('archive_id') != archive_id
            or not isinstance(action.get('request_id'), str) or not action['request_id']
            or not isinstance(action.get('snapshot_id'), str) or not action['snapshot_id']):
        return unknown
    matches = []
    for key, record in decisions.items():
        # The writer appends :rN for the existing bounded role re-invocation.
        # Match the complete tick and numeric attempt, never a nearby tick/prefix.
        # A standby commit is its own decision ``<decision_id>:standby:<candidate>``.
        if re.fullmatch(rf'(?:tick|control):{re.escape(tick)}(?::r[1-9][0-9]*)?'
                        rf'(?::standby:{re.escape(str(subject.get("local_id")))})?', key) is None:
            continue
        if (record.get('snapshot_id') == action['snapshot_id']
                and sum(a == action for a in record.get('actions', [])) == 1):
            response = record.get('responses', {}).get(action['request_id'])
            ambiguous_owner = False
            if response is not None and record.get('rejections'):
                owners = [a for a in nonrejected_actions(record) if a.get('request_id') == action['request_id']]
                ambiguous_owner = not owners
                if action not in owners:
                    response = None
            matches.append({'decision_id': key, 'snapshot_id': record['snapshot_id'],
                            'response': response, 'rejections': record.get('rejections', []),
                            'ambiguous_owner': ambiguous_owner})
    standby = [m for m in matches if ':standby:' in m['decision_id']]
    if len(standby) == 1:  # the commit that applied a continue kept as standby supersedes its deferral
        matches = standby
    if len(matches) != 1:
        return {**unknown, 'status': 'ambiguous' if matches else 'unavailable'}
    if matches[0].pop('ambiguous_owner'):
        return {**unknown, 'status': 'ambiguous'}
    return {'status': 'recorded_response' if matches[0]['response'] is not None else 'no_applied_response',
            **matches[0],
            'meaning': 'Exact tick, snapshot, request and full action match in the captured ledger. '
                       'The recorded response describes application; it is not a per-call causal attribution.'}
