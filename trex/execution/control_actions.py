"""Atomic scientific actions within the existing tranche/resource ledger."""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass

from ..identity import RecordRef, atomic_json, digest, exclusive_lock
from ..campaign_profiles import STRUCTURAL_GOAL_PROFILE
from .deadline import single_worker_gpu_cap
from .tranches import (TRANCHE_SIZE, evaluation_tranche_size, TailRejected, unfilled_round_reserve,
                       _amount, _count)

#: The Supervisor's typed actions: continue / extend / stop / evaluate_more.
VERBS = ("continue", "extend", "stop", "evaluate_more")
ACTIONS = set(VERBS)
ACTION_SUBJECTS = {
    "continue": {"candidate"}, "extend": {"batch"}, "stop": {"batch", "campaign"}, "evaluate_more": {"batch"},
}
ACTION_SCHEMA = {
    "action_enum": sorted(ACTIONS),
    "allowed_subject_kinds": {verb: sorted(kinds) for verb, kinds in ACTION_SUBJECTS.items()},
    "required": ["request_id", "action", "snapshot_id", "subject_ref", "reason_refs", "reason"],
    "subject_ref": {"archive_id": "origin UUID", "kind": "candidate|batch|campaign", "local_id": "exact ID"},
    "continue": "subject=candidate; resource_increment={gpu_h,lease_expires_at,next_review_after_s}",
    "extend": "subject=batch; resource_increment={gpu_h,lease_expires_at,next_review_after_s}; current native process only",
    "evaluate_more": "subject=batch; additional_unique_sequences (16 when omitted) OR observation_requests; never both. The controller admits at most the remaining distinct tail and reports the admitted count. A request made while this batch is still producing or its canonical L is running waits (response deferred=true) and is admitted when that L drains.",
    "request_id": "Reusing a committed request_id with identical content returns the earlier result; different content is rejected.",
    "reason_refs": "typed exact refs from snapshot, or a candidate's exact hypothesis_refs; use summary_ref when no individual result exists",
    "reason_ref_fields": {"archive_id": "origin UUID", "kind": "evidence|result|receipt|hypothesis",
                          "local_id": "exact evidence ID", "row_sha256": "copy exact digest from supplied ref"},
    "reason_ref_source": "Copy summary_ref, detail_refs or a candidate's hypothesis_refs; subject_refs are not evidence and cannot be cited here",
    "budget": "all resource increments are reserved under frozen total ceilings",
    "resource_increment_semantics": "gpu_h reserves native generation only. The controller additionally reserves canonical L, including retries; do not include L in gpu_h or allocate all remaining resources to native generation.",
    "resource_increment_fields": {
        "gpu_h": "positive finite JSON number: native worker GPU-hours for GPU methods; native wall-hours for CPU methods (zero native GPU charge)",
        "lease_expires_at": "positive finite JSON number: absolute Unix timestamp in seconds, greater than task_context.current_time_unix; add the intended lease duration in seconds to that clock. No date string or relative duration. Neither the decision nor waiting in the queue uses the lease: when the launch is dispatched, the controller moves this expiry later by the time since task_context.current_time_unix.",
        "next_review_after_s": "finite JSON number > 0: relative seconds until the next scientific review; not an absolute timestamp. For a one-GPU worker, gpu_h*3600 is also the native wall-time cap. If a review before termination is intended, schedule it before the earlier of that cap and lease_expires_at, allowing time for the provider call and cleanup. A later review does not extend the lease; the worker still stops at its approved limit.",
    },
    "initial_canonical_evaluation_reservation": "For an ordinary new batch: initial quota * canonical_evaluation_reservation_per_unique_sequence_gpu_h. Exact-count methods use min(16, requested outputs); other methods reserve 16. Paired redesign has its separate full-block contract.",
    "rejections": "A rejected decision commits nothing. Its typed reasons appear in previous_rejections; choose another supported action.",
}

#: Goal profiles under which ending the whole campaign is the operator's. Launch-level controls stay
#: with the LLM; deadline/budget enforcement is unchanged. target_frame_campaign keeps
#: its LLM campaign stop. The operator uses TrancheLedger.stop_generation.
OPERATOR_ONLY_CAMPAIGN_STOP_PROFILES = frozenset({STRUCTURAL_GOAL_PROFILE})


def _a5x() -> bool:
    from .. import decision_rule_profiles
    return decision_rule_profiles.a5x_decision_rules()


def control_review_excluded_verbs() -> frozenset:
    """Verbs a control-only review refuses.

    Under ``a5x_decision_rules`` (structural campaigns), evaluate_more (tail count or
    observation_requests) is allowed there; the
    budget is still checked in the transaction. A control review has no Planner cards or
    dispatch slots, so continue (whose only subject is a candidate launch) stays out.
    target-frame also refuses evaluate_more.
    """
    return frozenset({"continue"}) if _a5x() else frozenset({"continue", "evaluate_more"})


def control_review_action_enum() -> list[str]:
    """action_enum offered to a control-only review (same rule as the validator above)."""
    excluded = control_review_excluded_verbs()
    return [verb for verb in VERBS if verb not in excluded]


def llm_campaign_stop_allowed() -> bool:
    from ..campaign_profiles import goal_profile
    return goal_profile() not in OPERATOR_ONLY_CAMPAIGN_STOP_PROFILES


#: Schema sentences that differ under ``a5x_decision_rules`` (structural campaigns); the
#: instruction prose is not grown. target-frame is offered ACTION_SCHEMA unchanged.
A5X_SCHEMA_TEXT = {
    "extend": ACTION_SCHEMA["extend"] + "; lease_expires_at not earlier than the batch's current lease "
                                        "(the same value adds gpu_h only)",
    "rejections": "A rejected action commits nothing; the decision's other valid actions, including its other "
                  "launches, still commit. Typed reasons appear in previous_rejections; "
                  "choose another supported action.",
    # Standby launches exist only under these rules.
    "stop": "subject=batch, or subject=candidate for a pending standby launch listed in "
            "task_context.subjects.standby_launches: it is dropped before it starts",
}


def action_schema(config=None) -> dict:
    """ACTION_SCHEMA with the selected profile's campaign-stop authority."""
    schema = ACTION_SCHEMA
    subjects = ACTION_SUBJECTS
    if not llm_campaign_stop_allowed():
        subjects = {**subjects, "stop": subjects["stop"] - {"campaign"}}
        schema = {**schema, "subject_ref": {**ACTION_SCHEMA["subject_ref"], "kind": "candidate|batch"}}
    if _a5x():
        subjects = {**subjects, "stop": subjects["stop"] | {"candidate"}}
        schema = {**schema, **A5X_SCHEMA_TEXT}
    if subjects is not ACTION_SUBJECTS:
        schema = {**schema, "allowed_subject_kinds": {verb: sorted(kinds) for verb, kinds in subjects.items()}}
    if (config or {}).get("evaluation_tail_policy") == "supervisor":
        schema = {**schema, "evaluate_more": "subject=batch; additional_unique_sequences (16 when omitted) OR observation_requests; never both. Additional sequences may be queued as soon as the previous round is sealed."}
    size = evaluation_tranche_size(config)
    if size == TRANCHE_SIZE:
        return schema
    return {**schema,
            "evaluate_more": schema["evaluate_more"].replace("16 when omitted", f"{size} when omitted"),
            "initial_canonical_evaluation_reservation": schema["initial_canonical_evaluation_reservation"].replace("min(16,", f"min({size},").replace("reserve 16.", f"reserve {size}.")}


REJECTION_SCHEMA = "trex.decision-rejection.v1"
REJECTIONS_SHOWN = 8
#: Invalid citation strings dropped from an accepted output. The receipt shows the
#: reasons to the next decision; it is not a rejected proposal and never asks for a re-ask.
CITATION_DROP_CODE = "evidence_refs_dropped"


def citation_drop_reason(drops) -> str:
    """One bounded line per item: which citation strings were dropped and why."""
    parts = []
    for drop in drops:
        where = (f"card[{drop['card_index']}]" if "card_index" in drop
                 else f"candidate_decisions[{drop.get('decision_index')}]")
        reasons = drop.get("reasons") or [{"ref": ref, "code": "unresolved_input_path"} for ref in drop.get("dropped", [])]
        parts.append(where + ": " + ", ".join(f"{str(r['ref'])[:120]!r} ({r['code']})" for r in reasons)
                     + (" -> no valid citation left, this item was rejected" if drop.get("rejected") else ""))
    return "Invalid evidence_refs strings were dropped; each item kept its valid citations: " + "; ".join(parts)


class ActionRejected(ValueError):
    """Typed validation rejection of a Planner card or Supervisor action.

    Nothing is committed. ``siblings`` carries further independent rejections of
    the same decision so one re-invocation sees every reason, not only the first.
    """

    def __init__(self, code, reason, *, subject_ref=None, decision_id=None, details=None):
        super().__init__(reason)
        self.code, self.reason = str(code), str(reason)
        self.subject_ref, self.decision_id = subject_ref, decision_id
        self.details = dict(details or {})
        self.siblings: list[ActionRejected] = []

    def all(self):
        return [self, *self.siblings]

    @classmethod
    def group(cls, errors):
        first = errors[0]
        first.siblings = list(errors[1:])
        return first

    def view(self):
        return {"code": self.code, "reason": self.reason, "subject_ref": self.subject_ref,
                "decision_id": self.decision_id, "details": self.details}

    @classmethod
    def from_view(cls, row):
        return cls(row["code"], row["reason"], subject_ref=row.get("subject_ref"),
                   decision_id=row.get("decision_id"), details=row.get("details"))


class ActionResult(list):
    """Approved candidate IDs (list compatible) plus per-request responses."""

    def __init__(self, approved, responses, *, replayed=False, rejected=(), rejection_receipts=(), startup_offers=None):
        super().__init__(approved)
        self.responses, self.replayed = dict(responses), replayed
        # Under ``a5x_decision_rules``: typed rejections of actions that did not commit beside those that did.
        self.rejected = list(rejected)
        self.rejection_receipts = rejection_receipts
        self.startup_offers = dict(startup_offers or {})


def validate_resource_increment(increment, *, clock=None):
    if not isinstance(increment, dict) or set(increment) != {"gpu_h", "lease_expires_at", "next_review_after_s"}:
        raise ValueError("Explicit finite resource increment/review required")
    for name, value in increment.items():
        try:
            _amount(value, positive=True)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"resource_increment.{name}: {exc}") from exc
    if clock is not None and increment["lease_expires_at"] <= clock:
        raise ValueError("Lease already expired at the decision clock")


def validate_shape(action, standby=()):
    """``standby``: candidate IDs of the pending standby launches the decision's context lists
    (``task_context.subjects.standby_launches``); only those may be the subject of a ``stop``."""
    if not isinstance(action, dict):
        raise ValueError("Scientific action must be an object")
    required = ACTION_SCHEMA["required"]
    missing = set(required) - set(action)
    if missing:
        raise ValueError("Missing scientific action fields: " + ", ".join(sorted(missing)))
    if not isinstance(action["action"], str) or action["action"] not in ACTIONS:
        raise ValueError(f"Unknown scientific action {repr(action['action'])[:120]}; allowed: {', '.join(VERBS)}")
    text_fields = ("request_id", "snapshot_id", "reason")
    for name in text_fields:
        if not isinstance(action[name], str) or not action[name].strip():
            raise ValueError(f"Empty action {name}")
    ref = action["subject_ref"]
    # A typed round/route subject (kinds no action accepts) stays well-formed here,
    # so it keeps the specific "Action/subject combination is unsupported" reason below.
    if (not isinstance(ref, dict) or set(ref) != {"archive_id", "kind", "local_id"}
            or not isinstance(ref["kind"], str)
            or ref["kind"] not in {"candidate", "batch", "round", "route", "campaign"}
            or not isinstance(ref["local_id"], str) or not ref["local_id"]):
        raise ValueError("Typed scientific subject required")
    # Standby launches exist only under ``a5x_decision_rules``; elsewhere a listed candidate is not accepted.
    standby_stop = (action["action"] == "stop" and ref["kind"] == "candidate" and ref["local_id"] in standby
                    and _a5x())
    if ref["kind"] not in ACTION_SUBJECTS[action["action"]] and not standby_stop:
        raise ValueError("Action/subject combination is unsupported")
    if not isinstance(action["reason_refs"], list) or not action["reason_refs"]:
        raise ValueError("Action requires observed evidence refs")
    for reason in action["reason_refs"]:
        try:
            RecordRef.from_json(reason)
        except ValueError as exc:
            raise ValueError(f"Invalid action reason_ref: {exc}") from exc
    if action["action"] == "evaluate_more":
        if "additional_unique_sequences" in action and "observation_requests" in action:
            raise ValueError("Evaluation count/explicit forms are mutually exclusive")
        if "additional_unique_sequences" in action:
            _count(action["additional_unique_sequences"])
        if "observation_requests" in action:  # Exact item schema; keys are controller-computed
            from ..observations.requests import validate_items
            validate_items(action["observation_requests"])
    if action["action"] == "extend" or (action["action"] == "continue" and ref["kind"] == "candidate"):
        validate_resource_increment(action.get("resource_increment"))


def semantic_action(action, config=None):
    """Content that defines a request; snapshot/citations may differ on an idempotent retry."""
    body = {k: action[k] for k in ("action", "subject_ref", "resource_increment",
                                   "additional_unique_sequences", "observation_requests") if k in action}
    if "observation_requests" in body:
        from ..observations.requests import normalize_items
        body["observation_requests"] = normalize_items(body["observation_requests"])
    if action.get("action") == "evaluate_more" and "observation_requests" not in action:
        body["additional_unique_sequences"] = action.get("additional_unique_sequences", evaluation_tranche_size(config))
    return body


def subject_key(kind, local):
    return "campaign" if kind == "campaign" else f"{kind}:{local}"


def subject_controls(state) -> dict:
    """Per-subject control state. Charges, streamed finals and other subjects' L are excluded.

    Evaluation rounds added to a batch tail are evaluation progress, not batch control:
    the single tail rule (``TrancheLedger._extend_tail``, deferring while that batch's L
    runs) owns their consistency for both ``evaluate_more`` and controller backfill.
    Rounds and routes are not action subjects; archived rows may also list
    ``round:<id>`` and ``route:<family>`` entries, which no action reads."""
    out = {"campaign": digest({"scientific_stop_requested": bool(state.get("scientific_stop_requested"))})}
    for bid, batch in state["batches"].items():
        out[f"batch:{bid}"] = digest({k: batch.get(k) for k in (
            "dispatch_state", "batch_sealed", "stop_requested", "lease_revision", "lease_expires_at",
            "cap_gpu_h")})
    return out


def watermark_row(state):
    # Schema v2: a batch digest excludes its evaluation round_ids.
    return {"schema": "trex.ledger-subject-watermark.v2", "ledger_revision": state["revision"],
            "subjects": subject_controls(state),
            "meaning": "Control state of each addressable subject at decision snapshot time."}


def lease_reference_time(context) -> float:
    """The clock a new launch's lease is set at.

    The decision snapshot's ``current_time_unix`` (the clock the model adds its intended
    duration to); the approval time when the context carries no usable snapshot clock."""
    now = time.time()
    clock = (context or {}).get("current_time_unix")
    if isinstance(clock, (int, float)) and not isinstance(clock, bool) and 0 < clock <= now:
        return float(clock)
    return now


def _reject(code, reason, action=None, decision_id=None, **details):
    subject = action.get("subject_ref") if isinstance(action, dict) else None
    if isinstance(action, dict) and "request_id" in action:
        details.setdefault("request_id", action["request_id"])
        details.setdefault("action", action.get("action"))
    return ActionRejected(code, reason, subject_ref=subject, decision_id=decision_id, details=details)


def _is_current_card_ref(ref, source_hypotheses, origin) -> bool:
    """An exact ref to a card of this tick. The evidence snapshot is built before the
    Planner runs, so it cannot hold these cards, while the Supervisor is shown their
    exact refs on its candidates; the full ref (row hash included) must match."""
    from ..candidate_hypotheses import hypothesis_ref
    try:
        cited = RecordRef(**ref)
    except (TypeError, ValueError):
        return False
    return any(hypothesis_ref(card, archive_id=origin) == cited for card in source_hypotheses or ())


def apply_actions(adapter, context, actions, selected_candidates, *, decision_id, selected_launches=(), ranked_candidate_ids=None, reference_origin=None, candidate_decisions=(), source_hypotheses=(), dispatch_slots=None, attempt=0, startup_offers=None, ranked_start=None, continued_from=None, stage_ready=None):
    """Validate/commit controls and an approved bounded wave in ONE transaction.

    Durable generation rows are the outbox. A crash before queue projection is
    replayed from those rows; no process is spawned inside this transaction.
    A rejected action cannot change its subject or consume a reservation.

    Under ``a5x_decision_rules`` (structural campaigns), independent actions commit
    separately inside the one ledger transaction; a rejected action commits nothing and its
    typed rejection is returned in ``ActionResult.rejected``. Each selected launch is its own
    unit too (its own lease and budget check, priced in the selection's global_rank order);
    one rejected launch does not void the others. A budget refusal leaves its slot open for the next
    ranked continue. An unneeded continue beyond the slot limit
    (``ranked_candidate_ids`` minus the selection) is ranked-not-dispatched, not a
    rejection. Only when nothing commits is the decision raised as a whole.
    """
    from .campaign_runtime import load_snapshot
    from .tranches import ReservationRejected
    from ..campaign_contract import native_parameters
    from ..schemas import to_jsonable
    if not isinstance(actions, list):
        raise ActionRejected('schema_invalid', 'Scientific actions must be a list', decision_id=decision_id)
    # System requests enter this transaction only through the controller's ranked-start path.
    supervisor_actions = actions
    startup_offers = startup_offers or {}
    if ranked_start is not None:
        if actions or not _a5x() or ranked_start.get("action") != "ranked_start":
            raise ActionRejected("invalid_ranked_start", "Invalid controller startup request", decision_id=decision_id)
        actions = [ranked_start]

    def is_launch(action):
        return (action.get('action') == 'continue' or action is ranked_start) and action['subject_ref'].get('kind') == 'candidate'

    snapshot = load_snapshot(adapter, context['snapshot_id'])
    by_id = {c.candidate_id: c for c in selected_candidates}
    launches = {c.candidate_id: to_jsonable(c) for c in selected_launches}
    if set(launches) != set(by_id):
        raise ActionRejected('selection_mismatch', 'Selected candidates and launch decisions must match', decision_id=decision_id)
    payload = {'context_sha256': context['context_sha256'], 'actions': actions, 'candidates': [to_jsonable(c) for c in selected_candidates], 'launches': launches}
    if dispatch_slots is not None:
        # Candidate order is significant to admission and to exact decision replay.
        payload['candidates'] = [to_jsonable(by_id[cid]) for cid in launches]
        if dispatch_slots < len(launches):
            payload['dispatch_slots'] = dispatch_slots
    if reference_origin:
        payload['reference_origin'] = reference_origin
    launch_expectations = {d.candidate_id: {'reasoning_trace': to_jsonable(d.reasoning_trace), 'evidence_refs': list(d.evidence_refs)} for d in candidate_decisions if d.candidate_id in by_id}
    if launch_expectations:
        payload['launch_expectations'] = launch_expectations
    if startup_offers:
        payload['startup_offers'] = startup_offers
    a5x = _a5x()
    (errors, bad) = ([], set())

    def reject(index, error):
        error.details['action_index'] = index
        errors.append(error)
        bad.add(index)
    standby = standby_view(context)
    stoppable = set(standby['candidate_ids'])
    # An identical standby stop re-sent in a later review (the launch is no longer listed) is the
    # committed request it repeats: let it reach the request_id replay, which returns that result.
    # Malformed actions (non-string local_id or request_id) are left to validate_shape.
    resent = [a for a in actions if isinstance(a, dict) and a.get('action') == 'stop'
              and isinstance(a.get('subject_ref'), dict) and a['subject_ref'].get('kind') == 'candidate'
              and isinstance(a['subject_ref'].get('local_id'), str) and isinstance(a.get('request_id'), str)
              and a['subject_ref']['local_id'] not in stoppable]
    if resent and a5x:
        committed = adapter.ledger.read().get('scientific_request_ids', {})
        for action in resent:
            prior = committed.get(action['request_id'])
            if isinstance(prior, dict) and prior.get('semantic_sha256') == digest(semantic_action(action)):
                stoppable.add(action['subject_ref']['local_id'])
    for (index, action) in enumerate(actions):
        try:
            validate_shape({**action, 'action': 'continue'} if action is ranked_start else action, standby=stoppable)
        except ValueError as exc:
            reject(index, _reject('schema_invalid', str(exc), action, decision_id))
            continue
        if context.get('review_scope') == 'existing_work_control_only' and action['action'] in control_review_excluded_verbs():
            reject(index, _reject('control_scope', 'Control-only review cannot launch new generation' if a5x else 'Control-only review cannot launch or admit new work', action, decision_id))
        if action['snapshot_id'] != context['snapshot_id']:
            reject(index, _reject('stale_snapshot', 'Action cites a different evidence snapshot', action, decision_id, context_snapshot_id=context['snapshot_id']))
        if action['subject_ref']['archive_id'] != adapter.origin:
            reject(index, _reject('foreign_subject', 'Subject belongs to another archive', action, decision_id))
        for ref in action['reason_refs']:
            try:
                snapshot.resolve(RecordRef(**ref))
            except ValueError as exc:
                if not _is_current_card_ref(ref, source_hypotheses, adapter.origin):
                    reject(index, _reject('evidence_ref_invalid', f'Reason ref not in snapshot: {exc}', action, decision_id, reason_ref=ref))
    indexed = [(i, a) for (i, a) in enumerate(actions) if isinstance(a, dict) and isinstance(a.get('subject_ref'), dict) and ('request_id' in a) and (not (a5x and i in bad))]
    valid = [a for (_, a) in indexed]
    seen = {}
    for (index, action) in indexed:
        if action['request_id'] in seen:
            reject(index, _reject('duplicate_request_id', 'Repeated action request ID in one decision', action, decision_id))
        seen[action['request_id']] = action
    subjects = {}
    for (index, action) in indexed:
        if a5x and action.get('action') == 'evaluate_more' and ('observation_requests' in action):
            continue
        key = (action['subject_ref'].get('kind'), action['subject_ref'].get('local_id'))
        if key in subjects:
            reject(index, _reject('conflicting_subject', 'Conflicting actions for the same subject', action, decision_id))
        subjects[key] = action
    not_dispatched = {}

    def defer_launch(action):
        not_dispatched[action['request_id']] = {
            'candidate_id': action['subject_ref']['local_id'], 'approved': False,
            'status': 'ranked_not_dispatched', 'action_sha256': digest(action),
            'reason': 'beyond dispatch_slots in global_rank order; nothing reserved, not a rejection',
        }

    if a5x:
        ranked = set(ranked_candidate_ids or ())
        wave = [i for (i, a) in indexed if i not in bad and is_launch(a) and a['subject_ref']['local_id'] in by_id]
        for (index, action) in indexed:
            cid = action['subject_ref'].get('local_id')
            if index in bad or action.get('action') != 'continue' or action['subject_ref'].get('kind') != 'candidate' or (cid in by_id):
                continue
            if cid in ranked:
                defer_launch(action)
                bad.add(index)
            else:
                reject(index, _reject('unselected_candidate', 'continue names a candidate that was not ranked among the supplied feasible candidates', action, decision_id))
        # A selected candidate whose continue was already rejected above has its one receipt;
        # only a selected candidate with no continue at all is also missing its lease.
        refused = {a['subject_ref']['local_id'] for (i, a) in enumerate(actions)
                   if i in bad and isinstance(a, dict) and a.get('action') == 'continue'
                   and isinstance(a.get('subject_ref'), dict) and a['subject_ref'].get('kind') == 'candidate'
                   and isinstance(a['subject_ref'].get('local_id'), str)}
        missing = set(by_id) - {actions[i]['subject_ref']['local_id'] for i in wave} - refused
        for cid in sorted(missing):
            errors.append(ActionRejected('missing_resource_lease', 'Every selected candidate requires an explicit continue action with a resource lease', subject_ref={'archive_id': adapter.origin, 'kind': 'candidate', 'local_id': cid}, decision_id=decision_id))
        todo = [a for (i, a) in indexed if i not in bad]
        if errors and not (todo or startup_offers or not_dispatched):
            raise ActionRejected.group(errors)
    else:
        launched = {a['subject_ref']['local_id'] for a in valid if a.get('action') == 'continue' and a['subject_ref'].get('kind') == 'candidate'}
        for cid in sorted(set(by_id) - launched):
            errors.append(ActionRejected('missing_resource_lease', 'Every selected candidate requires an explicit continue action with a resource lease', subject_ref={'archive_id': adapter.origin, 'kind': 'candidate', 'local_id': cid}, decision_id=decision_id))
        for cid in sorted(launched - set(by_id)):
            errors.append(ActionRejected('unselected_candidate', 'continue names a candidate that was not selected/ranked', subject_ref={'archive_id': adapter.origin, 'kind': 'candidate', 'local_id': cid}, decision_id=decision_id))
        if errors:
            raise ActionRejected.group(errors)
        todo = actions

    def apply_one(state, action, initially_blocked):
        """Apply one action to ``state`` and return its response; raise ActionRejected."""
        request_id = action['request_id']
        (kind, local) = (action['subject_ref']['kind'], action['subject_ref']['local_id'])
        verb = action['action']
        fail = lambda code, reason, **details: _reject(code, reason, action, decision_id, **details)
        if verb == 'stop' and kind == 'campaign':
            if not llm_campaign_stop_allowed():
                raise fail('campaign_stop_reserved_for_operator', 'Ending the campaign is reserved for the operator; stop a launch instead')
            if local != adapter.target.target_id:
                raise fail('unknown_subject', 'Wrong campaign subject')
            response = adapter.ledger._campaign_stop(state, request_id=request_id, evidence_sha256=digest(action))
        elif verb == 'stop' and kind == 'candidate':
            # A pending standby launch has no batch yet; the mark makes its commit
            # (``apply_standby``, decision ID ``<planning decision>:standby:<candidate>``) refuse.
            key = standby_commit_id(standby['decision_ids'][local], local)
            # A context built before an earlier stop committed still lists the launch.
            if key in state.get('standby_stops', {}):
                raise fail('subject_closed', 'This standby launch was already stopped')
            # A standby launch the controller already refused (its commit's receipt is recorded) was
            # dropped and never retried: nothing is pending, so this stop reports that instead.
            refused = next((r for r in load_rejections(adapter)
                            if r.get('decision_id') == key and terminal_standby_refusal(r)), None)
            if refused is not None:
                raise fail('stale_subject', f"Standby launch was already refused ({refused.get('code')}) before this "
                           'stop; nothing was pending', subject_key=f'candidate:{local}')
            state.setdefault('standby_stops', {})[key] = {'candidate_id': local, 'decision_id': decision_id,
                                                          'request_id': request_id}
            response = {'candidate_id': local, 'standby_stopped': True}
        elif is_launch(action):
            stops = state.get('standby_stops', {})
            if decision_id in stops or ((continued_from is not None or ranked_start is not None)
                    and any(stop['candidate_id'] == local for stop in stops.values())):
                raise fail('standby_stopped', 'The Supervisor stopped this standby launch before it started')
            if state.get('scientific_stop_requested'):
                raise fail('campaign_stopped', 'New work forbidden after a campaign stop')
            if initially_blocked:
                barrier = adapter.ledger._barrier(state)
                raise fail('barrier_blocked', 'New work forbidden while evaluator health, unquarantined incomplete L, a blocking observation contract or a lease overrun is unresolved', evaluator_health=barrier['evaluator_health'], blocking_observation_ids=barrier['blocking_observation_ids'][:8], unquarantined_incomplete=len(barrier['unquarantined_incomplete_ids']), unacknowledged_overruns=barrier.get('unacknowledged_overruns', [])[:8])
            candidate = by_id[local]
            if continued_from is not None:
                source = state.get('scientific_decisions', {}).get(continued_from, {})
                deferred = source.get('responses', {}).get(request_id, {})
                if (source.get('snapshot_id') != context['snapshot_id']
                        or decision_id != standby_commit_id(continued_from, local)
                        or deferred.get('status') != 'ranked_not_dispatched' or deferred.get('candidate_id') != local
                        or action not in source.get('actions', ())
                        or ('action_sha256' in deferred and deferred['action_sha256'] != digest(action))):
                    raise fail('standby_source_mismatch', 'The original decision did not defer this exact continue')
            if action is ranked_start:
                source = state.get('scientific_decisions', {}).get(action['source_decision_id'], {})
                offer = source.get('startup_offers', {}).get(local)
                decision = next((d for d in candidate_decisions if d.candidate_id == local), None)
                if (decision is None or decision.startup_grant != action['resource_increment']
                        or offer != _offer_identity(candidate, decision, context)
                        or decision_id != standby_commit_id(action['source_decision_id'], local)):
                    raise fail('startup_grant_mismatch', 'The source decision has no matching candidate startup grant')
            cap = context['capabilities'].get(candidate.method_family)
            if cap is None or not cap['executable']:
                raise fail('method_unavailable', 'Method is not currently executable')
            if candidate.method_family == 'structure_refilter':
                raise fail('observation_not_generation', 'Observation must use evaluate_more and a registered protocol')
            try:
                native_parameters(cap, candidate.config_delta, candidate.method_family)
            except ValueError as exc:
                raise fail('native_parameter_invalid', str(exc)) from exc
            inc = action['resource_increment']
            lease_set_at = lease_reference_time(context)
            if inc['lease_expires_at'] <= lease_set_at:
                raise fail('lease_invalid', 'Lease already expired')
            from ..methods.resolve import initial_l_quota
            try:
                quota = initial_l_quota(cap['output_bound_semantics'], candidate.config_delta,
                                        tranche_size=evaluation_tranche_size(state), family=candidate.method_family)
            except ValueError as exc:
                raise fail('native_parameter_invalid', str(exc)) from exc
            approved_at = time.time()
            state['batches'][local] = {'candidate_id': local, 'wave_request_id': decision_id, 'lease_expires_at': inc['lease_expires_at'], 'cap_gpu_h': inc['gpu_h'], 'charged_gpu_h': 0.0, 'lease_set_at': lease_set_at, 'next_review_after_s': inc['next_review_after_s'], 'lease_revision': 1, 'last_review_at': approved_at, 'method_family': candidate.method_family, 'batch_sealed': False, 'dispatch_token': None, 'dispatch_state': 'reserved', 'final_rows': [], 'invalid_finals': {}, 'round_ids': [], 'observation_ids': [], 'approved_candidate': to_jsonable(candidate), 'approval_action': copy.deepcopy(action)}
            state['batches'][local]['approved_launch'] = launches[local]
            inline = getattr(adapter, 'inline_evaluated_launch', None)
            if inline is not None and inline(candidate):
                # Complexa finals judged by Complexa's own launch-pinned AF2 check: no canonical L
                # (set before the first round, which then reserves none).
                from ..campaign_profiles import COMPLEXA_INLINE_SOURCE
                state['batches'][local]['evaluation_source'] = COMPLEXA_INLINE_SOURCE
            if a5x:
                state['batches'][local]['approved_at'] = state['batches'][local]['last_review_at']
            if candidate.method_family == 'proton_pottsmpnn_redesign':
                from ..proton.registry import execution_contract
                try:
                    authority = execution_contract(adapter, candidate)
                    if candidate.intent_contract.get('proton_execution') != authority:
                        raise ValueError('Proton execution identity changed since planning')
                    adapter.ledger.bind_native_cpu_budget(state['batches'][local], authority['request']['cpu_threads'])
                except ValueError as exc:
                    raise fail('proton_execution', str(exc)) from exc
            batch = state['batches'][local]
            if a5x and batch.get('native_resource') != 'cpu':
                batch['cap_gpu_h'] = single_worker_gpu_cap(
                    inc['gpu_h'], deadline=state.get('allocation_deadline_epoch'), start=approved_at)
                if batch['cap_gpu_h'] == 0:
                    raise fail('campaign_deadline_reached', 'No native worker time remains in this allocation')
            adapter.ledger._new_round(state, local, f'initial:{local}', quota)
            response = {'batch_id': local, 'approved': True, 'initial_quota': quota, 'native_gpu_h': state['batches'][local]['cap_gpu_h'], 'native_resource': state['batches'][local].get('native_resource', 'gpu'), 'lease_expires_at': inc['lease_expires_at']}
        elif verb in {'extend', 'stop'} and kind == 'batch':
            batch = state['batches'].get(local)
            if batch is None:
                raise fail('unknown_subject', 'Unknown batch')
            if batch['batch_sealed'] or batch.get('stop_requested'):
                raise fail('subject_closed', 'Closed/stopped batch cannot continue, extend or stop', dispatch_state=batch['dispatch_state'])
            batch['last_review_at'] = time.time()
            response = {'batch_id': local, 'dispatch_state': batch['dispatch_state']}
            if verb == 'extend':
                from .tranches import generation_block_reason
                blocked = generation_block_reason(state)
                if blocked and blocked.startswith('lease_overrun'):
                    raise fail('resource_overrun_unacknowledged', 'Unacknowledged lease overrun blocks extension', overrun=blocked)
                inc = action['resource_increment']
                now = time.time()
                waiting = batch['dispatch_state'] == 'reserved' and 'lease_set_at' in batch
                unchanged = inc['lease_expires_at'] == batch['lease_expires_at']
                queued = waiting and (not unchanged)
                clock = lease_reference_time(context) if queued else now
                current = batch['lease_expires_at'] + (clock - batch['lease_set_at'] if queued else 0.0)
                if a5x:
                    if not (waiting and unchanged) and inc['lease_expires_at'] <= clock:
                        raise fail('lease_invalid', 'Lease already expired', current_lease_expires_at=current)
                    if inc['lease_expires_at'] < current:
                        raise fail('lease_invalid', 'Extension cannot shorten the current lease', current_lease_expires_at=current)
                elif inc['lease_expires_at'] <= max(clock, current):
                    raise fail('lease_invalid', 'Extension must extend the current lease', current_lease_expires_at=current)
                if queued:
                    batch['lease_set_at'] = clock
                cap_key = 'cap_wall_h' if batch.get('native_resource') == 'cpu' else 'cap_gpu_h'
                batch[cap_key] += inc['gpu_h']
                if a5x and cap_key == 'cap_gpu_h':
                    deadline = state.get('allocation_deadline_epoch')
                    if deadline is not None and now >= deadline:
                        raise fail('campaign_deadline_reached', 'No native worker time remains in this allocation')
                    total_cap = single_worker_gpu_cap(batch[cap_key], deadline=deadline,
                                                      start=batch.get('dispatched_at', now))
                    batch[cap_key] = max(batch['charged_gpu_h'], total_cap)
                if 'cpu_cap_core_h' in batch:
                    threads = batch['approved_candidate']['intent_contract']['proton_execution']['request']['cpu_threads']
                    batch['cpu_cap_core_h'] += inc['gpu_h'] * threads
                batch['lease_expires_at'] = inc['lease_expires_at']
                batch['next_review_after_s'] = inc['next_review_after_s']
                batch['lease_revision'] = batch.get('lease_revision', 1) + 1
                response.update(lease_revision=batch['lease_revision'], cap_gpu_h=batch['cap_gpu_h'], **{'cap_wall_h': batch['cap_wall_h'], 'cpu_cap_core_h': batch['cpu_cap_core_h']} if batch.get('native_resource') == 'cpu' else {}, lease_expires_at=batch['lease_expires_at'])
            elif verb == 'stop':
                batch['stop_requested'] = True
                if batch['dispatch_state'] == 'reserved':
                    batch.update(batch_sealed=True, dispatch_state='cancelled')
                    for rid in batch['round_ids']:
                        adapter.ledger._seal(state['rounds'][rid], 'scientific_stop_before_dispatch')
                response.update(stop_requested=True, dispatch_state=batch['dispatch_state'])
        elif verb == 'evaluate_more' and kind == 'batch' and ('observation_requests' in action):
            from ..observations.requests import ObservationRejected, admit
            try:
                response = admit(adapter, state, context, snapshot, action, decision_id=decision_id, source_hypotheses=source_hypotheses)
            except ObservationRejected as exc:
                raise fail(exc.code, str(exc), **exc.details) from exc
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise fail('observation_input_invalid', f'{type(exc).__name__}: {exc}') from exc
        elif verb == 'evaluate_more' and kind == 'batch':
            requested = _count(action.get('additional_unique_sequences', evaluation_tranche_size(state)))
            try:
                rid = adapter.ledger._extend_tail(state, local, request_id, requested)
            except TailRejected as exc:
                if exc.code not in {'batch_L_outstanding', 'batch_round_open'}:
                    raise fail(exc.code, str(exc), **exc.details) from exc
                try:
                    return adapter.ledger._defer_tail(state, local, {'kind': 'count', 'request_id': request_id, 'requested': requested})
                except TailRejected as deferred:
                    raise fail(deferred.code, str(deferred)) from deferred
            except (ValueError, KeyError, TypeError) as exc:
                raise fail('tail_admission_invalid', f'{type(exc).__name__}: {exc}') from exc
            batch = state['batches'][local]
            round_ = state['rounds'][rid]
            tail = {r['molecule_key'] for r in batch['final_rows'] if r['selection'] == 'not_selected' and r['molecule_key'] not in state['claims']}
            reserved = unfilled_round_reserve(state, round_) + sum(
                state['obligations'][oid]['reserved_gpu_h'] for oid in round_['admitted'])
            response = {'batch_id': local, 'round_id': rid, 'requested': requested, 'admitted': len(round_['admitted']), 'round_sealed': round_['tranche_sealed'], 'reserved_L_gpu_h': reserved, 'remaining_tail': len(tail), 'collecting_more': not round_['tranche_sealed']}
        else:
            raise fail('unsupported_action', 'Action/subject combination is unsupported')
        return response

    def apply(state):
        from .deadline import dispatch_open
        if state.get('allocation_closed_at') is not None or not dispatch_open():
            raise ActionRejected('campaign_deadline_reached', 'Decision arrived after campaign execution closed', decision_id=decision_id)
        from .allocation_accounting import context_authorized, validate_authority
        try:
            validate_authority(adapter, state)
        except ValueError as exc:
            raise ActionRejected('allocation_authority_invalid', str(exc), decision_id=decision_id) from exc
        allocation_watermark = context.get('subject_watermark')
        allocation_revision = allocation_watermark.get('ledger_revision') if isinstance(allocation_watermark, dict) else None
        if not context_authorized(state, allocation_revision):
            raise ActionRejected('stale_allocation_context', 'Decision snapshot predates the current active allocation authority', decision_id=decision_id)
        decisions = state.setdefault('scientific_decisions', {})
        previous = decisions.get(decision_id)
        if previous is not None:
            if previous['payload_sha256'] != digest(payload):
                raise ActionRejected('decision_id_reused', 'Scientific decision ID reused with different payload', decision_id=decision_id)
            rows = previous.get('rejections', [])
            rejected = [ActionRejected.from_view(row)
                        for row in rows if 'code' in row and 'reason' in row]
            return ActionResult(previous['approved_candidate_ids'], previous.get('responses', {}), replayed=True,
                                rejected=rejected, rejection_receipts=[row for row in rows if 'rejection_id' in row],
                                startup_offers=previous.get('startup_offers'))
        watermark = context.get('subject_watermark')
        if not isinstance(watermark, dict) or 'ref' not in watermark:
            raise ActionRejected('stale_snapshot', 'Decision context lacks a ledger subject watermark', decision_id=decision_id)
        recorded = snapshot.resolve(RecordRef(**watermark['ref']))
        if recorded['ledger_revision'] != watermark['ledger_revision'] or state['revision'] < recorded['ledger_revision']:
            raise ActionRejected('stale_snapshot', 'Ledger revision precedes or differs from the decision watermark', decision_id=decision_id, details={'snapshot_ledger_revision': recorded['ledger_revision'], 'current_ledger_revision': state['revision']})
        then = recorded['subjects']
        now = then if state['revision'] == recorded['ledger_revision'] else subject_controls(state)
        request_ids = state.setdefault('scientific_request_ids', {})
        replays, problems = {}, []

        def prepare(action, semantic):
            """Check replay and subject identity before applying a request."""
            (kind, local) = (action['subject_ref']['kind'], action['subject_ref']['local_id'])
            prior = state['scientific_request_ids'].get(action['request_id'])
            if prior is not None:
                prior_sha = prior.get('semantic_sha256') if isinstance(prior, dict) else None
                if prior_sha == semantic or prior == digest(action):
                    earlier = prior if isinstance(prior, dict) else {}
                    replays[action['request_id']] = {**(earlier.get('response') or {}), 'idempotent_replay_of_decision': earlier.get('decision_id')}
                    return False
                problems.append(_reject('request_id_reused', 'Request ID was committed earlier with different content', action, decision_id, prior_decision_id=prior.get('decision_id') if isinstance(prior, dict) else None))
                return False
            problem = None
            if kind == 'candidate':
                if local in state['batches'] and action['action'] == 'stop':
                    problem = _reject('stale_subject', 'Standby launch started since the decision snapshot; stop its batch instead', action, decision_id, subject_key=f'batch:{local}')
                elif local in state['batches']:
                    problem = _reject('duplicate_candidate', 'Candidate already has an approved batch', action, decision_id)
            else:
                key = subject_key(kind, local)
                if key not in then:
                    problem = _reject('unknown_subject' if key not in now else 'stale_subject', 'Subject absent from decision snapshot', action, decision_id, subject_key=key)
                elif now.get(key) != then[key]:
                    problem = _reject('stale_subject', 'Subject changed since decision snapshot', action, decision_id, subject_key=key, snapshot_ledger_revision=recorded['ledger_revision'], current_ledger_revision=state['revision'], current_lease_revision=state['batches'].get(local, {}).get('lease_revision') if kind == 'batch' else None)
            if problem is not None:
                problems.append(problem)
                return False
            return True

        # Resolve semantics against the original transaction state, even when an
        # earlier control changes a batch before a later action is applied.
        requests = [(action, digest(semantic_action(action, state))) for action in todo]
        fresh = requests if a5x else [(a, key) for a, key in requests if prepare(a, key)]

        if problems and (not a5x):
            raise ActionRejected.group(problems)
        initially_blocked = adapter.ledger._barrier(state)['blocks_planning']
        from ..observations.requests import advisory_only
        if by_id and (not a5x) and any((a['action'] == 'evaluate_more' and (not advisory_only(a)) for (a, _) in fresh)):
            raise ActionRejected('wave_with_tail_extension', 'Drain newly admitted observations before approving another generation wave', decision_id=decision_id)
        approved = [rid_response['batch_id'] for rid_response in replays.values() if rid_response.get('batch_id') in by_id]
        responses = {}
        if not a5x:
            for (action, semantic) in fresh:
                response = apply_one(state, action, initially_blocked)
                if action['action'] == 'continue' and action['subject_ref']['kind'] == 'candidate':
                    approved.append(action['subject_ref']['local_id'])
                responses[action['request_id']] = response
                request_ids[action['request_id']] = {'semantic_sha256': semantic, 'decision_id': decision_id, 'response': response}
            missing = set(by_id) - set(approved)
            if missing:
                raise ActionRejected('missing_resource_lease', 'Every selected candidate requires an explicit approved resource lease', decision_id=decision_id, details={'candidate_ids': sorted(missing)})
            decisions[decision_id] = {'payload_sha256': digest(payload), 'approved_candidate_ids': approved, 'launch_expectations': copy.deepcopy({k: v for (k, v) in launch_expectations.items() if k in approved}), **({'reference_origin': copy.deepcopy(reference_origin)} if reference_origin else {}), 'actions': copy.deepcopy(actions), 'snapshot_id': context['snapshot_id'], 'responses': copy.deepcopy({**replays, **responses})}
            return ActionResult(approved, {**replays, **responses})
        from .tranches import _CampaignCeilingExceeded, _budget_view, _check_budget

        rank = {cid: position for position, cid in enumerate(launches)}
        # Controls precede new reservations. Only a budget refusal opens the
        # original ranked prefix to another continue.
        ordered = sorted(fresh, key=lambda item: rank[item[0]['subject_ref']['local_id']]
                         if is_launch(item[0]) else -1)
        rank_limit = len(launches) if dispatch_slots is None else dispatch_slots
        for action, semantic in ordered:
            launch = is_launch(action)
            cid = action['subject_ref']['local_id']
            if launch and rank[cid] >= rank_limit:
                defer_launch(action)
                continue
            if not prepare(action, semantic):
                # A live planning decision queues only newly reserved work.
                # A direct idempotent application can return the original receipt.
                if launch and dispatch_slots is None and action['request_id'] in replays:
                    approved.append(cid)
                continue
            saved = copy.deepcopy(state) if len(ordered) > 1 or problems or errors or replays or startup_offers or not_dispatched else None
            before = _budget_view(state)
            try:
                response = apply_one(state, action, initially_blocked)
                try:
                    _check_budget(state, before)
                except ValueError as exc:
                    if adapter.ledger._yield_ph_to_core(state, before, transaction='scientific_decision', refusal=str(exc)) is None:
                        reason = str(exc)
                        if isinstance(exc, _CampaignCeilingExceeded) and launch and response.get("native_resource") == "gpu":
                            reason = exc.explanation(response["native_gpu_h"])
                        raise _reject('resource_ceiling', reason, action, decision_id) from exc
            except (ActionRejected, OSError, ValueError, KeyError, TypeError) as exc:
                if saved is None:
                    raise
                state.clear()
                state.update(saved)
                failed = exc if isinstance(exc, ActionRejected) else _reject('action_state_invalid', f'{type(exc).__name__}: {exc}'[:2000], action, decision_id)
                problems.append(failed)
                if launch and failed.code == 'resource_ceiling':
                    rank_limit += 1
                continue
            if launch:
                approved.append(cid)
            responses[action['request_id']] = response
            state['scientific_request_ids'][action['request_id']] = {
                'semantic_sha256': semantic, 'decision_id': decision_id, 'response': response}
        rejected = errors + problems
        if rejected and not (responses or replays or startup_offers or not_dispatched):
            raise ActionRejected.group(rejected)
        # Every action above was admitted or refused exactly as asked. Then a new launch of a family without a
        # strict success in this run gets a short first lease (first_lease); shortening only lowers its
        # reservation, which later decisions can use.
        from .first_lease import clamp as first_lease_clamp, strict_families
        proven = None
        for request_id, response in list(responses.items()):
            if response.get('initial_quota') is None or response.get('batch_id') not in state['batches']:
                continue
            if proven is None:
                proven = strict_families(adapter, state)
            clamped = first_lease_clamp(state['batches'][response['batch_id']], state, proven)
            if clamped:
                response = {**response, 'native_gpu_h': clamped['cap_gpu_h'], 'first_lease_clamp': clamped}
                responses[request_id] = response
                state['scientific_request_ids'][request_id]['response'] = response
        receipts = rejection_rows(adapter, context, rejected, role='supervisor', stage='transaction',
                                  decision_id=decision_id, attempt=attempt)
        if receipts:
            recorded_at = time.time()
            receipts = [{**row, 'recorded_at': recorded_at} for row in receipts]
        responses = {**replays, **responses, **not_dispatched}
        state.setdefault('scientific_decisions', {})[decision_id] = {**({'reference_origin': reference_origin} if reference_origin else {}), 'payload_sha256': digest(payload), 'approved_candidate_ids': approved, 'launch_expectations': copy.deepcopy({k: v for (k, v) in launch_expectations.items() if k in approved}), 'actions': copy.deepcopy(supervisor_actions), 'snapshot_id': context['snapshot_id'], 'responses': copy.deepcopy(responses), 'rejections': receipts}
        if startup_offers:
            decisions[decision_id]['startup_offers'] = copy.deepcopy(startup_offers)
        if ranked_start is not None:
            decisions[decision_id]['system_action'] = copy.deepcopy(ranked_start)
        return ActionResult(approved, responses, rejected=rejected, rejection_receipts=receipts, startup_offers=startup_offers)

    def typed_apply(state):
        try:
            result = apply(state)
        except ActionRejected:
            raise
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ActionRejected('action_state_invalid', f'{type(exc).__name__}: {exc}'[:2000], decision_id=decision_id, details={'request_ids': [a.get('request_id') for a in valid]}) from exc
        if stage_ready is not None and not result.replayed:
            signature = stage_ready(result)
            if signature:
                state['scientific_decisions'][decision_id]['ready_pool_sha256'] = signature
        return result
    try:
        return adapter.ledger._mutate('scientific_decision', {'decision_id': decision_id}, typed_apply)
    except ReservationRejected as exc:
        raise ActionRejected('resource_ceiling', str(exc), decision_id=decision_id, details={'request_ids': [a.get('request_id') for a in valid]}) from exc


# ---------------------------------------------------------------------------
# The adaptive ready pool retains each validated explicit continue and each
# independently funded ranking across planning decisions. Admission uses the
# original decision context and the live budget, barrier and allocation checks.
# A control review lists the pending standby launches
# (``task_context.subjects.standby_launches``); ``stop`` on one of those candidates records
# ``state['standby_stops'][<its commit decision ID>]`` and that commit then refuses.
# ---------------------------------------------------------------------------


def standby_commit_id(decision_id, candidate_id) -> str:
    """Scientific decision ID of a standby launch's own commit (``apply_standby``)."""
    return f"{decision_id}:standby:{candidate_id}"


def standby_view(context) -> dict:
    """The pending candidate IDs and the planning decision that offered each one."""
    subjects = (context or {}).get("subjects") or {}
    shared = subjects.get("standby_decision_id")
    origins = subjects.get("standby_decision_ids") or {}
    by_candidate = {}
    for ref in subjects.get("standby_launches") or ():
        cid = ref.get("local_id") if isinstance(ref, dict) else None
        if isinstance(cid, str):
            origin = origins.get(cid, shared)
            if isinstance(origin, str) and origin:
                by_candidate[cid] = origin
    return {"candidate_ids": frozenset(by_candidate), "decision_id": shared,
            "decision_ids": by_candidate}


@dataclass(frozen=True)
class StandbyLaunch:
    """One feasible GPU candidate with its source ranking and bounded startup authority."""
    tick_id: str
    decision_id: str
    context: dict  # the exact task_context the decision was validated against
    action: dict | None  # the model's explicit continue, if it issued one
    candidate: object  # ActionCandidate
    decision: object  # the Supervisor's CandidateDecision (rank, mode, reasoning)
    reference_origin: str | None = None
    source_hypotheses: tuple = ()  # this tick's cards, which its continue may cite
    tier: str = 'continued'


def _offer_identity(candidate, decision, context):
    from ..schemas import to_jsonable
    return {'candidate_sha256': digest(to_jsonable(candidate)), 'decision': to_jsonable(decision),
            'context_sha256': digest(context)}


def ranked_startup_offers(supervisor, candidates, context):
    """Bind the verified answer's independent grants to exact builder-passed candidates."""
    if not (supervisor.valid and not supervisor.abstain and supervisor.usage.get('resolved_model_status') == 'verified'):
        return {}
    explicit = {a['subject_ref']['local_id'] for a in supervisor.actions
                if isinstance(a, dict) and isinstance(a.get('subject_ref'), dict)
                and isinstance(a['subject_ref'].get('local_id'), str)}
    # An explicit action that failed alias restoration cannot become a ranked start.
    explicit.update(r.get('continue_candidate_id') for r in
                    (supervisor.usage.get('reference_restoration') or {}).get('rejections', ()))
    by_id = {c.candidate_id: c for c in candidates}
    offers = {}
    for d in supervisor.candidate_decisions:
        candidate = by_id.get(d.candidate_id)
        if candidate is None or d.candidate_id in explicit or d.startup_grant is None:
            continue
        cap = context['capabilities'].get(candidate.method_family) or {}
        if not cap.get('executable') or (cap.get('native_setup') or {}).get('native_resource') == 'cpu':
            continue
        try:
            validate_resource_increment(d.startup_grant, clock=lease_reference_time(context))
        except ValueError:
            continue  # Provider parsing reports invalid grants independently of valid rankings.
        offers[d.candidate_id] = _offer_identity(candidate, d, context)
    return offers


def standby_launches(result, supervisor, candidates, *, context, tick_id, decision_id, limit, reference_origin=None,
                     source_hypotheses=(), adaptive=False):
    """Keep deferred continues first, then independently funded rankings in priority order."""
    if (not isinstance(result, ActionResult) or (not adaptive and limit <= 0) or not supervisor.valid
            or supervisor.abstain or supervisor.usage.get('resolved_model_status') != 'verified'):
        return ()
    deferred = {row.get('candidate_id'): request_id for (request_id, row) in result.responses.items()
                if isinstance(row, dict) and row.get('status') == 'ranked_not_dispatched'}
    actions = {}
    for action in supervisor.actions or ():
        if not isinstance(action, dict) or action.get('action') != 'continue':
            continue
        request_id = action.get('request_id')
        response = result.responses.get(request_id, {}) if isinstance(request_id, str) else {}
        cid = response.get('candidate_id')
        if (cid in deferred and isinstance(action.get('subject_ref'), dict)
                and action['subject_ref'].get('local_id') == cid
                and (not response.get('action_sha256') or response['action_sha256'] == digest(action))):
            actions.setdefault((request_id, cid), action)
    by_id = {c.candidate_id: c for c in candidates}
    kept = []
    for decision in sorted(supervisor.candidate_decisions, key=lambda d: (d.global_rank or 100000, d.candidate_id)):
        request_id = deferred.get(decision.candidate_id)
        cid = decision.candidate_id
        if cid in result or cid not in by_id:
            continue
        action = actions.get((request_id, cid))
        if action is None and (not adaptive or cid not in result.startup_offers
                               or result.startup_offers[cid] != _offer_identity(by_id[cid], decision, context)):
            continue
        family = by_id[cid].method_family
        if ((context.get('capabilities') or {}).get(family) or {}).get('native_setup', {}).get('native_resource') == 'cpu':
            continue  # standby fills GPU workers only
        kept.append(StandbyLaunch(tick_id=tick_id, decision_id=decision_id, context=context, action=action,
                                  tier='continued' if action is not None else 'ranked',
                                  candidate=by_id[decision.candidate_id], decision=decision,
                                  reference_origin=reference_origin,
                                  source_hypotheses=tuple(source_hypotheses)))
        if not adaptive and len(kept) >= limit:
            break
    return tuple(sorted(kept, key=lambda item: item.tier != 'continued'))


def _ranked_reason_refs(item):
    """Bind the selecting snapshot and the ranking's cited exact revisions, where available."""
    from ..candidate_hypotheses import hypothesis_ref
    summary = item.context["summary_ref"]
    refs = [RecordRef.from_json(r) for r in item.context.get("detail_refs", ())]
    refs.extend(hypothesis_ref(card, archive_id=summary["archive_id"]) for card in item.source_hypotheses)
    by_key = {}
    for ref in refs:
        by_key.setdefault(ref.key, set()).add(ref)
    selected = [summary]
    for citation in item.decision.evidence_refs:
        revisions = by_key.get(citation, ())
        if len(revisions) == 1:
            ref = next(iter(revisions)).to_dict()
            if ref not in selected:
                selected.append(ref)
    return selected


def terminal_standby_refusal(row):
    return (row.get("role") == "supervisor" and row.get("stage") == "transaction"
            and row.get("code") != "barrier_blocked")


def apply_standby(adapter, item):
    """Return a committed launch, or None while a common admission barrier is active.

    Its own scientific decision (``<decision_id>:standby:<candidate_id>``) records the
    approval, so the batch's ``wave_request_id`` resolves to a decision that approved it.
    A terminal refusal is recorded like any other transaction rejection (``record_rejections``), so
    the next decision sees it in ``previous_rejections``; it is never retried. A launch the
    Supervisor stopped (``standby_stopped``) is the outcome it asked for, not a rejection,
    so no receipt is recorded for it."""
    from ..schemas import LAUNCH_ID_PREFIX, LaunchDecision
    cid = item.candidate.candidate_id
    decision_id = standby_commit_id(item.decision_id, cid)
    ranked = item.tier == 'ranked'
    launch = LaunchDecision(launch_id=f"{LAUNCH_ID_PREFIX}{item.tick_id}:{cid}", tick_id=item.tick_id, candidate_id=cid,
                            status="selected", mode=item.decision.mode, system_reason="ranked_startup_grant" if ranked else None)
    system_request = None
    if ranked:
        system_request = {'action': 'ranked_start', 'request_id': decision_id, 'source_decision_id': item.decision_id,
                          'snapshot_id': item.context['snapshot_id'], 'resource_increment': item.decision.startup_grant,
                          'subject_ref': {'archive_id': adapter.origin, 'kind': 'candidate', 'local_id': cid},
                          'reason': 'Controller selected this funded ranking for a vacant worker.',
                          'reason_refs': _ranked_reason_refs(item)}
    try:
        result = apply_actions(adapter, item.context, [] if ranked else [item.action], [item.candidate],
                               decision_id=decision_id, ranked_start=system_request, continued_from=None if ranked else item.decision_id,
                               selected_launches=[launch], ranked_candidate_ids=[cid],
                               candidate_decisions=[item.decision], reference_origin=item.reference_origin,
                               source_hypotheses=item.source_hypotheses)
        if cid not in result:
            rejected = list(getattr(result, 'rejected', ()) or ())
            raise (ActionRejected.group(rejected) if rejected else
                   ActionRejected('standby_not_committed', 'Standby launch was not approved', decision_id=decision_id))
    except ActionRejected as exc:
        if all(error.code == "barrier_blocked" for error in exc.all()):
            return None
        if exc.code != "standby_stopped":
            record_rejections(adapter, rejection_rows(adapter, item.context, exc, role="supervisor",
                                                      stage="transaction", decision_id=decision_id, attempt=0))
        raise
    return launch


# ---------------------------------------------------------------------------
# Durable rejection receipts. Rows are evidence for a fresh
# decision; they grant no retry, dispatch or resource authority.
# ---------------------------------------------------------------------------

def _journal(adapter):
    return adapter.archive.root / "decision_rejections.json"


def _rejection_id(row):
    return digest({k: v for k, v in row.items() if k not in {"rejection_id", "recorded_at"}})


def _safe(value):
    """Model-supplied fragments (e.g. a malformed subject) must not break the receipt hash."""
    try:
        digest(value)
        return value
    except (TypeError, ValueError):
        return {"unserializable": repr(value)[:500]}


def rejection_rows(adapter, context, rejected, *, role, stage, decision_id, attempt):
    """One receipt per typed rejection. ``rejected`` is ActionRejected or a list of them."""
    items = rejected.all() if isinstance(rejected, ActionRejected) else list(rejected)
    rows = []
    for item in items:
        row = {"schema": REJECTION_SCHEMA, "kind": "decision_rejection", "role": role, "stage": stage,
               "code": item.code, "reason": item.reason[:2000], "subject_ref": _safe(item.subject_ref),
               "decision_id": item.decision_id or decision_id, "attempt": attempt, "details": _safe(item.details),
               "archive_id": adapter.origin, "target_id": adapter.target.target_id,
               "source_snapshot_id": context.get("snapshot_id"), "source_context_sha256": context.get("context_sha256"),
               "source_ledger_revision": context.get("ledger_revision"),
               "transaction_committed": False, "dispatch_authorized": False, "experimental_endpoints": "unmeasured",
               "next_step": "Choose another supported action from current evidence and resources; no automatic retry, clipping or repair."}
        if role == "planner" and stage == "schema":
            row["next_step"] = (
                "Return a complete response under the existing schema, correcting the reported "
                "errors and checking all required fields. Preserve still-supported scientific "
                "choices unless current evidence warrants revision; the controller does not "
                "supply missing model choices or authorize extra retries.")
        if item.code == CITATION_DROP_CODE:
            row["next_step"] = (
                "The items stood without these strings; nothing needs resubmitting. Cite exact existing "
                "input field paths (the bare path, no note or value; a dictionary key with a dot or a quoted "
                "bracket) or exact typed refs.")
        if role == "planner" and stage == "schema" and "missing_top:cards" in item.reason:
            row["next_step"] = (
                "Return exactly one complete JSON object with the cards array at its top level. "
                "Put any rationale in that same object; do not emit a summary object followed "
                "by a separate cards object. Preserve your scientific choices and use the "
                "existing card schema. The controller does not merge separate responses.")
        if (role == "planner" and item.code in {"planner_output_invalid", "card_schema_invalid", "card_contract_invalid"}
                and ("Primary comparison must be a result ref" in item.reason
                     or "Comparison is not a measured result row" in item.reason
                     or "Comparison absent from exact current snapshot" in item.reason
                     or ("comparison_refs[" in item.reason and "Expected a lowercase SHA256 digest" in item.reason))):
            row["next_step"] = (
                "For an individual comparison, copy the exact result ref from task_context.input_rows "
                "or look it up in the current snapshot. For generation without an individual baseline, "
                "use comparison_refs=[] and cite the campaign summary in evidence_refs. "
                "Keep any required execution parent and observation inputs.")
        row["rejection_id"] = _rejection_id(row)
        rows.append(row)
    return rows


def record_rejections(adapter, rows):
    """Append-only, idempotent by content-derived rejection_id."""
    if not rows:
        return []
    path = _journal(adapter)
    with exclusive_lock(path.with_suffix(".lock")):
        state = json.loads(path.read_text()) if path.exists() else {"schema": "trex.decision-rejections.v1", "rows": []}
        known = {row["rejection_id"] for row in state["rows"]}
        now = time.time()
        for row in rows:
            if row["rejection_id"] != _rejection_id(row):
                raise ValueError("Rejection receipt identity mismatch")
            if row["rejection_id"] not in known:
                state["rows"].append({"recorded_at": now, **row})
                known.add(row["rejection_id"])
        atomic_json(path, state)
    return rows


def load_rejections(adapter, *, decisions=None):
    """Read the journal and recover any committed receipt still awaiting its journal write."""
    path = _journal(adapter)
    rows = json.loads(path.read_text())["rows"] if path.exists() else []
    known = {row['rejection_id'] for row in rows}
    missing, earlier = [], []
    journal_by_source = {}
    for row in rows:
        if row.get("role") == "supervisor" and row.get("stage") == "transaction":
            journal_by_source.setdefault((row.get("decision_id"), row.get("source_snapshot_id")), []).append(row)
    for decision_id, decision in (decisions or {}).items():
        if not decision.get("rejections"):
            continue
        snapshot = decision["snapshot_id"]
        for item in decision.get("rejections", ()):
            if "rejection_id" in item:
                if item["decision_id"] != decision_id or item["source_snapshot_id"] != snapshot:
                    raise ValueError("Rejection receipt belongs to another decision or snapshot")
                if item["rejection_id"] not in known:
                    missing.append(item)
            elif "code" in item and "reason" in item:
                # A decision row with the typed reason only: prefer its original journal
                # receipt; if it was never written, expose only the known decision and snapshot.
                observed = ActionRejected.from_view(item)
                if observed.decision_id not in (None, decision_id):
                    raise ValueError("Rejection belongs to another decision")
                observed.decision_id = decision_id
                observed.reason = observed.reason[:2000]
                if any(ActionRejected.from_view(row).view() == observed.view()
                       for row in journal_by_source.get((decision_id, snapshot), ())):
                    continue
                [row] = rejection_rows(adapter, {"snapshot_id": snapshot}, [observed], role="supervisor",
                                       stage="transaction", decision_id=decision_id, attempt=None)
                if row["rejection_id"] not in known:
                    earlier.append({**row, "recorded_at": None})
                    known.add(row["rejection_id"])
    for row in (*rows, *missing):
        if (row.get("schema") != REJECTION_SCHEMA or row.get("archive_id") != adapter.origin
                or row.get("target_id") != adapter.target.target_id or row.get("transaction_committed") is not False
                or row.get("dispatch_authorized") is not False or row["rejection_id"] != _rejection_id(row)):
            raise ValueError("Invalid decision rejection provenance")
    if missing:
        record_rejections(adapter, missing)
        rows = load_rejections(adapter)
    return sorted([*earlier, *rows], key=lambda row: row.get("recorded_at") or 0)




def rejection_view(ref, row):
    """Bounded inline view; full details stay behind the exact detail_ref."""
    view = {"detail_ref": ref.to_dict(), **{k: row.get(k) for k in (
        "role", "stage", "code", "reason", "subject_ref", "decision_id", "attempt", "source_snapshot_id",
        "recorded_at", "next_step")}}
    if row.get("code") == "invalid_alias_reference":
        # Array position identifies the original action, not the correction to apply.
        proposal = (row.get("details") or {}).get("proposal")
        if isinstance(proposal, str) and isinstance(view["reason"], str):
            field, _, index = proposal.rpartition(":")
            if field and index.isdecimal() and view["reason"].startswith(proposal + ": "):
                view["reason"] = field + ": " + view["reason"][len(proposal) + 2:]
    return view


def group_rejections(views):
    """E context block: one item per distinct correction, newest group first.

    Each item is the latest receipt view of that group (so its detail_ref and every
    existing field stay citable) plus how often the same rejection happened and when
    it first and last did; ``next_step`` states what unblocks it."""
    groups: dict[str, dict] = {}
    for view in views:  # newest first
        key = digest([view.get(k) for k in ("role", "stage", "code", "subject_ref", "reason", "next_step")])
        group = groups.get(key)
        if group is None:
            groups[key] = {**view, "count": 1, "first_recorded_at": view.get("recorded_at"),
                           "last_recorded_at": view.get("recorded_at")}
        else:
            group["count"] += 1
            group["first_recorded_at"] = view.get("recorded_at")
    return list(groups.values())



def focus_repeated_rejections(rows, previous):
    """Show a correction in full again when its receipt or recurrence count changes."""
    seen = {(digest(row["detail_ref"]), row.get("count")) for row in previous
            if isinstance(row, dict) and row.get("detail_ref")}
    focused = []
    for row in rows:
        if not row.get("detail_ref") or (digest(row["detail_ref"]), row.get("count")) not in seen:
            focused.append(row)
            continue
        fields = ("role", "stage", "code", "subject_ref", "detail_ref", "decision_id", "count")
        compact = {k: row[k] for k in fields if k in row}
        if row.get("code") == "evidence_refs_dropped":
            compact["reason"] = "Previously reported citation correction; accepted items stood."
        else:
            compact["reason"] = row["reason"]
            if row.get("next_step"):
                compact["next_step"] = row["next_step"]
        focused.append(compact)
    return focused


def decision_summary(rows):
    """Compact SupervisorDecision.transaction_rejection; the journal holds the receipts."""
    return {"schema": "trex.decision-rejection-set.v1", "rejection_ids": [r["rejection_id"] for r in rows],
            "codes": [r["code"] for r in rows], "reason": rows[0]["reason"] if rows else "",
            "transaction_committed": False, "dispatch_authorized": False}


def partial_summary(result):
    """SupervisorDecision.transaction_rejection when some actions committed and some did not."""
    return {"schema": "trex.decision-rejection-set.v1", "codes": [r.code for r in result.rejected],
            "reason": result.rejected[0].reason if result.rejected else "",
            "rejected_request_ids": [(r.details or {}).get("request_id") for r in result.rejected],
            "committed_request_ids": sorted(k for k, v in result.responses.items()
                                            if not (isinstance(v, dict) and v.get("status") == "ranked_not_dispatched")),
            "transaction_committed": "partial", "dispatch_authorized": bool(list(result))}


def refreshed_context(adapter, evidence, *, classified_results=None, spawning_actions=None, standby_slots=0):
    """Re-project current evidence (including just-recorded rejections) for one re-invocation.

    ``standby_slots`` is the run's standby count; the caller passes the value
    the first projection used, so a re-projected context keeps the same instruction
    (and the same ``standby_requested`` and ``capacity_until_next_decision``)."""
    from dataclasses import replace
    from .campaign_runtime import project_evidence
    context = evidence.task_context
    clusters = {row["ref"]["local_id"]: row["near_miss_cluster"] for row in context.get("input_rows") or []
                if isinstance(row, dict) and row.get("near_miss_cluster")}  # same tick: keep its near-miss pool
    from ..work_records import captured_from_evidence
    # A re-projected control review keeps its standby list (same order).
    standby = tuple((origin, cid) for cid, origin in standby_view(context)["decision_ids"].items())
    return project_evidence(adapter, replace(evidence, task_context={}),
                            current_work=captured_from_evidence(evidence), slots=context["dispatch_slots"],
                            control_only=context["review_scope"] == "existing_work_control_only",
                            review_batch_ids=(context.get("active_work") or {}).get("review_due_batch_ids", ()),
                            near_miss_clusters=clusters, classified_results=classified_results,
                            spawning_actions=spawning_actions,
                            **({"standby_slots": standby_slots} if standby_slots else {}),
                            **({"standby_requested": context["standby_requested"]}
                               if standby_slots and "standby_requested" in context else {}),
                            **({"capacity": context["capacity_until_next_decision"]}
                               if standby_slots and "capacity_until_next_decision" in context else {}),
                            **({"standby": standby} if standby else {}))
