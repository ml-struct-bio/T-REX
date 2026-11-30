"""Advisory scientific interpretations, separate from observations and action authority."""
from .prompt_resources import text as _prompt_text
from copy import deepcopy
import json
import os

from .identity import RecordRef, digest
from .candidate_hypotheses import candidate_hypothesis_ids
from .schemas import hypothesis_description, hypothesis_parent_refs, hypothesis_comparison_refs

from .context_profiles import ADVISORY_ASSESSMENT, assessment_profile_name

PROFILE = ADVISORY_ASSESSMENT
STATES = {'unresolved', 'supported', 'contradicted', 'mixed'}
MODEL_FIELDS = {'question_id', 'assessment', 'evidence_refs', 'reason',
                'supersedes_assessment_id', 'next_discriminator', 'contrary_evidence_refs'}


def validate_profile(value):
    if assessment_profile_name(value) not in {'legacy', PROFILE}:
        raise ValueError(f'Unknown assessment profile: {value!r}')
    return value


def enabled():
    return assessment_profile_name(validate_profile(os.environ.get('TREX_ASSESSMENT_PROFILE', 'legacy'))) == PROFILE


def instruction():
    return (_prompt_text('assessment_memory.instruction.3'))


def _request_hypothesis_id(request, *, archive_id):
    """Link a request only through its exact typed hypothesis source."""
    qid = request.get('hypothesis_id')
    try:
        ref = RecordRef.from_json(request.get('hypothesis_ref'), 'hypothesis_ref')
    except (TypeError, ValueError):
        return None
    return qid if (ref.kind == 'hypothesis' and ref.local_id == qid
                   and (archive_id is None or ref.archive_id == archive_id)) else None


def evidence_signature(hypothesis, state):
    """Linked state only; ledger revision/tick passage cannot fabricate new evidence.

    Caller supplies the existing blinded/redacted state. No statistical independence
    count or scientific assessment is computed from this signature.
    """
    observations = []
    for bid, batch in sorted(state.get('batches', {}).items()):
        if hypothesis.hypothesis_id not in candidate_hypothesis_ids(
                batch.get("approved_candidate"), archive_id=state.get('archive_id')):
            continue
        outcomes = []
        for oid in sorted(set(batch.get('observation_ids', []))):
            obs = state.get('obligations', {}).get(oid) or {}
            outcomes.append({k: obs.get(k) for k in ('status', 'receipt_ref', 'failure_reason')}
                            | {'obligation_id': oid})
        observations.append({'batch_id': bid, 'dispatch_state': batch.get('dispatch_state'),
                             'batch_sealed': batch.get('batch_sealed'),
                             'native_final_refs': sorted(
                                 (row.get('source_ref') for row in batch.get('final_rows', [])), key=digest),
                             'invalid_finals': batch.get('invalid_finals', {}), 'outcomes': outcomes})
    advisory = []
    for oid, obs in sorted(state.get('advisory_observations', {}).items()):
        if any(_request_hypothesis_id(r, archive_id=state.get('archive_id')) == hypothesis.hypothesis_id for r in obs.get('requests', [])):
            advisory.append({'observation_id': oid, 'record_sha256': digest(obs)})
    parents = {digest(ref): ref for ref in hypothesis_parent_refs(hypothesis)}
    return digest({'question_id': hypothesis.hypothesis_id,
        'question': hypothesis_description(hypothesis),
        'comparisons': hypothesis_comparison_refs(hypothesis),
        'parents': [parents[key] for key in sorted(parents)],
        'observations': observations, 'advisory': advisory})


def project_views(hypotheses, state, *, histories=None):
    """One projection-local join on the caller's already blinded ledger.

    Keep the existing signature/view implementation and exact ordering. Scoped
    dictionaries only reference visible source objects; nothing is cached across
    ticks, mutated, serialized as a new fact, or interpreted as independent support.
    """
    hypotheses = list(hypotheses)
    scoped = {h.hypothesis_id: {'archive_id': state.get('archive_id'),
                              'batches': {}, 'advisory_observations': {},
                              'obligations': state.get('obligations', {})}
              for h in hypotheses}
    if not scoped:
        return {}
    for bid, batch in state.get('batches', {}).items():
        for qid in set(candidate_hypothesis_ids(
                batch.get("approved_candidate"), archive_id=state.get('archive_id'))):
            if qid in scoped:
                scoped[qid]['batches'][bid] = batch
    for oid, obs in state.get('advisory_observations', {}).items():
        for qid in {_request_hypothesis_id(r, archive_id=state.get('archive_id')) for r in obs.get('requests', [])}:
            if qid in scoped:
                scoped[qid]['advisory_observations'][oid] = obs
    return {h.hypothesis_id: view(h, scoped[h.hypothesis_id],
             history=None if histories is None else histories.get(h.hypothesis_id, [])) for h in hypotheses}


def view(hypothesis, state, *, history=None):
    signature = evidence_signature(hypothesis, state)
    history = [] if history is None else history
    history = [row for row in history if _assessment_scope_matches(
        row, hypothesis.hypothesis_id, archive_id=state.get('archive_id'))]
    result = {'assessment_evidence_signature': signature}
    if not history:
        return result
    latest = deepcopy(history[-1])
    from .schemas import to_jsonable
    same_scope = (latest.get('scope_ref') or {}).get('row_sha256') == digest(to_jsonable(hypothesis))
    latest['review_status'] = ('current' if latest['evidence_signature'] == signature and same_scope else 'needs_review')
    citations, contrary = {}, {}
    for row in history:
        for ref in row['evidence_refs']:
            item = citations.setdefault(digest(ref), {'ref': ref, 'assessment_ids': []})
            if row.get('assessment_id') not in item['assessment_ids']:
                item['assessment_ids'].append(row.get('assessment_id'))
        # Aggregate interpretation does not assign a polarity to each citation.
        cited = {digest(ref) for ref in row['evidence_refs']}
        for ref in row.get('contrary_evidence_refs', []):
            if digest(ref) in cited:
                contrary[digest(ref)] = ref
    result['scientific_assessment'] = {
        'latest': latest, 'history_count': len(history),
        'prior_citations': [deepcopy(citations[k]) for k in sorted(citations)],
        'prior_contrary_refs': [contrary[k] for k in sorted(contrary)],
        'meaning': 'Model interpretation; citation validity is not scientific validation. No independent support count.'}
    return result


def prepare(value, *, context, user_payload, usage):
    """Reject only malformed advisory updates; never alter Planner action cards."""
    if value is None or value == []:
        return [], []
    if not enabled():
        return [], [{'reason': 'assessment_profile_disabled'}]
    if not isinstance(value, list):
        return [], [{'reason': 'assessment_updates_must_be_list'}]
    try:
        return _prepare(value, context=context, user_payload=user_payload, usage=usage)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
        # Advisory view/lookup failures must not escape into action parsing.
        # No update is accepted without its validated actual-input provenance.
        return [], [{'index': i, 'reason': f'assessment_context_invalid:{type(exc).__name__}:{exc}'}
                    for i in range(len(value))]


def _prepare(value, *, context, user_payload, usage):
    if usage.get('reference_transport'):
        from .reference_transport import restore_input
        receipt = usage['reference_transport']
        if (receipt['manifest']['snapshot_id'] != context['snapshot_id']
                or receipt['manifest']['role'] != 'planner'):
            raise ValueError('assessment_input_scope_mismatch')
        user_payload = restore_input(user_payload, receipt)
    body = json.loads(user_payload)
    visible = {q.get('hypothesis_id'): q for q in (body.get('task_context') or {}).get('active_question_memory', [])}
    questions = {q['hypothesis_id']: q for q in context.get('active_question_memory', [])}
    # An omitted question remains assessable after an exact existing snapshot
    # lookup. Do not require another copy in the default working set.
    looked_up = set()
    for expanded in body.get('context_expansions') or []:
        ref, row = expanded.get('ref') or {}, expanded.get('row')
        qid = ref.get('local_id')
        if (ref.get('kind') == 'hypothesis' and qid in questions and isinstance(row, dict)
                and ref == questions[qid]['detail_ref'] and digest(row) == ref.get('row_sha256')):
            looked_up.add(qid)
    supplied = {digest(item['ref']) for item in (usage.get('evidence_exposure') or {}).get('records', [])
                if any(o.get('representation') not in {'identity_only', 'unverified_row'}
                       for o in item.get('occurrences', []))}
    known = {digest(ref) for ref in context.get('detail_refs', [])}
    accepted, rejected, seen = [], [], set()
    for i, raw in enumerate(value):
        try:
            if not isinstance(raw, dict) or set(raw) - MODEL_FIELDS - {'reference_origin'}:
                raise ValueError('invalid_update_fields')
            qid = raw.get('question_id')
            if not isinstance(qid, str) or qid not in questions or (qid not in visible and qid not in looked_up):
                raise ValueError('question_not_supplied')
            if qid in seen:
                raise ValueError('multiple_revisions_of_same_question_in_one_response')
            question = questions[qid]
            if (qid not in looked_up and
                    visible[qid].get('assessment_evidence_signature') != question.get('assessment_evidence_signature')):
                raise ValueError('question_view_incomplete_or_stale')
            assessment = raw.get('assessment')
            if not isinstance(assessment, str) or assessment not in STATES:
                raise ValueError('invalid_assessment')
            if not isinstance(raw.get('reason'), str) or not raw['reason'].strip():
                raise ValueError('missing_model_reason')
            if 'next_discriminator' in raw and not isinstance(raw['next_discriminator'], str):
                raise ValueError('invalid_next_discriminator')
            previous = ((question.get('scientific_assessment') or {}).get('latest') or {}).get('assessment_id')
            if raw.get('supersedes_assessment_id') != previous:
                raise ValueError('stale_or_missing_predecessor')
            if not isinstance(raw.get('evidence_refs'), list):
                raise ValueError('evidence_refs_must_be_list')
            refs = {}
            for index, item in enumerate(raw['evidence_refs']):
                if not isinstance(item, dict):
                    raise ValueError('evidence_ref_must_be_typed')
                ref = RecordRef.from_json(item, f'evidence_refs[{index}]').to_dict()
                if digest(ref) not in known or digest(ref) not in supplied:
                    raise ValueError('reference_not_current_and_supplied')
                refs[digest(ref)] = ref
            contrary = raw.get('contrary_evidence_refs', [])
            if not isinstance(contrary, list):
                raise ValueError('contrary_evidence_refs_must_be_list')
            if any(not isinstance(ref, dict) or digest(ref) not in refs for ref in contrary):
                raise ValueError('contrary_evidence_refs_must_be_cited')
            origin = raw.get('reference_origin')
            if origin and not usage.get('reference_restoration'):
                raise ValueError('reference_origin_is_controller_derived')
            row = {**deepcopy(raw), 'evidence_refs': [refs[k] for k in sorted(refs)],
                   'snapshot_id': context['snapshot_id'], 'scope_ref': question['detail_ref'],
                   'evidence_signature': question['assessment_evidence_signature'],
                   'input_sha256': (usage.get('input_artifact') or {}).get('sha256')}
            if 'contrary_evidence_refs' in raw:
                row['contrary_evidence_refs'] = [refs[k] for k in sorted({digest(r) for r in contrary})]
            accepted.append(row)
            seen.add(qid)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            rejected.append({'index': i, 'reason': str(exc)})
    return accepted, rejected


COMMITTED_UPDATES = 'committed_assessment_updates'


def _assessment_scope_matches(row, question_id, *, archive_id):
    """Require a complete typed question scope; never infer an omitted origin."""
    try:
        scope = RecordRef.from_json(row.get('scope_ref'), 'scope_ref')
    except (TypeError, ValueError):
        return False
    return (scope.kind == 'hypothesis' and scope.local_id == question_id
            and (archive_id is None or scope.archive_id == archive_id))


def history_index(hypotheses, calls=(), *, archive_id=None):
    """Join accepted call-owned interpretation rows with their exact questions.

    Only committed normalized rows are replayed; raw model output is not a commit.
    The projection has no cache and never changes the immutable question record.
    """
    current = {h.hypothesis_id: h for h in hypotheses}
    histories = {qid: [] for qid in current}
    for call in calls:
        if call.role != 'planner' or call.parse_status != 'ok':
            continue
        for row in (call.provider_usage or {}).get(COMMITTED_UPDATES, []):
            qid = row.get('question_id')
            if qid not in current:
                continue
            if not _assessment_scope_matches(row, qid, archive_id=archive_id):
                continue
            if row.get('author_call_id') != call.call_id:
                continue
            update = {k: v for k, v in row.items()
                      if k not in {'assessment_id', 'author_call_id', 'created_at'}}
            if row.get('assessment_id') != digest({'author_call_id': call.call_id, 'update': update}):
                continue
            history = histories[qid]
            if any(old.get('assessment_id') == row.get('assessment_id') for old in history):
                continue
            previous = history[-1].get('assessment_id') if history else None
            if row.get('supersedes_assessment_id') != previous:
                continue
            histories[qid].append(deepcopy(row))
    return histories


def commit_updates(updates, hypotheses, *, author_call_id, created_at, calls=(), rejections=None, archive_id=None):
    """Return (revised cards, committed rows); current immutable cards are not revised."""
    current = {h.hypothesis_id: h for h in hypotheses}
    histories = history_index(current.values(), calls, archive_id=archive_id)
    rejections = [] if rejections is None else rejections
    committed = []
    for update in updates:
        qid = update['question_id']
        hypothesis = current.get(qid)
        if hypothesis is None:
            rejections.append({'question_id': qid, 'reason': 'question_no_longer_available'})
            continue
        if not _assessment_scope_matches(update, qid, archive_id=archive_id):
            rejections.append({'question_id': qid, 'reason': 'archive_question_scope_changed'})
            continue
        history = histories[qid]
        # Identity is stable across replay; timestamps cannot create another commit.
        aid = digest({'author_call_id': author_call_id, 'update': update})
        if any(row['assessment_id'] == aid for row in history):
            continue
        previous = history[-1]['assessment_id'] if history else None
        if update.get('supersedes_assessment_id') != previous:
            rejections.append({'question_id': qid, 'reason': 'archive_predecessor_changed'})
            continue
        from .schemas import to_jsonable
        if (update.get('scope_ref') or {}).get('row_sha256') != digest(to_jsonable(hypothesis)):
            rejections.append({'question_id': qid, 'reason': 'archive_question_revision_changed'})
            continue
        row = {**deepcopy(update), 'assessment_id': aid, 'author_call_id': author_call_id,
               'created_at': created_at}
        histories[qid] = [*history, row]
        committed.append(row)
    return [], committed
