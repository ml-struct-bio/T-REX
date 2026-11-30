"""Read-only review subjects from actual inputs, never today's progress at a past tick."""
import hashlib
import json

from .decisions import recorded_response


def input_work(checks, rounds):
    """Project active work from the same verified input bodies used for citations."""
    result = []
    for check, bodies in zip(checks, rounds, strict=True):
        item = {"input_path": check.get("path"), "status": "unavailable"}
        if check.get("status") == "verified" and bodies:
            views = []
            for body in bodies:
                context = body.get("task_context")
                if isinstance(context, dict) and isinstance(context.get("active_work"), dict):
                    views.append({**context["active_work"], "input_archive_id": context.get("archive_id")})
            item.update(status="recorded" if views else "not_recorded", views=views)
        result.append(item)
    return result


def review_view(call, events, dispatches, completions):
    """Exact tick/subject/start joins; absence of an action is not absence of thought."""
    tick = call.get("tick_id")
    attempts = [e for e in events if e.get("event") == "scientific_review_attempt"
                and tick and (e.get("payload") or {}).get("tick_id") == tick]
    parsed = recorded_response(call)[0] or {}
    actions = parsed.get("actions", [])
    actions = actions if isinstance(actions, list) else []
    subjects = []
    for round_view in call.get("active_work_inputs", []):
        for view in round_view.get("views", []):
            for bid in view.get("review_due_batch_ids", []):
                item = (view.get("items") or {}).get(bid, {})
                start = item.get("started_at")
                matched = [d for d in dispatches if d.get("candidate_id") == bid
                           and start is not None and d.get("worker_started_at") == start
                           and d.get("status") == "started"]
                terminal = [c for c in completions if c.get("candidate_id") == bid
                            and start is not None and c.get("started_at") == start
                            and isinstance(c.get("ended_at"), (int, float)) and c["ended_at"] >= start]
                subjects.append({"batch_id": bid, "input_path": round_view["input_path"],
                    "work_seen_by_role": item,
                    "returned_subject_actions": [a for a in actions if isinstance(a, dict)
                        and isinstance(a.get("subject_ref"), dict)
                        and a["subject_ref"].get("kind") == "batch"
                        and view.get("input_archive_id") is not None
                        and a["subject_ref"].get("archive_id") == view["input_archive_id"]
                        and a["subject_ref"].get("local_id") == bid],
                    "dispatch_status": "joined" if len(matched) == 1 else "unavailable_or_ambiguous",
                    "dispatch": matched[0] if len(matched) == 1 else None,
                    "eventual_completion": terminal[0] if len(matched) == len(terminal) == 1 else None})
    return {"tick_id": tick, "role": call.get("role"), "call_id": call.get("call_id"),
        "review_attempt_events": attempts, "subjects": subjects,
        "meaning": "Returned actions are not proof of application. Review attempt is not a per-subject action. No explicit action does not prove no consideration. Completion is later operational evidence, not information supplied to the earlier role. Old events without tick identity are not time-matched."}


def completion_capture(root):
    """Best-effort stable completion markers; each carries its own captured hash."""
    rows = []
    for path in sorted((root / "runtime_processes").glob("*.json")):
        try:
            raw = path.read_bytes()
            if raw != path.read_bytes():
                continue
            row = json.loads(raw)
            if isinstance(row, dict) and row.get("schema") == "trex.process-completion.v1":
                rows.append({**row, "report_source_path": str(path),
                             "report_source_sha256": hashlib.sha256(raw).hexdigest()})
        except (OSError, ValueError):
            continue
    return rows
