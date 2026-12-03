"""One Controller snapshot for current per-candidate work; counts are derived."""
import time
import math
from copy import deepcopy
from types import SimpleNamespace
from .execution.cpu_workers import gpu_slots
from .execution.worker_accounting import dispatch_launch_key


def capture(pool, pending, candidates):
    """Capture worker occupancy, not GPU utilization or predicted completion."""
    items = {}
    for slot in pool:
        candidate = getattr(slot, "cand", None)
        if not getattr(slot, "busy", False) or candidate is None:
            continue
        row = {"status": "running", "family": candidate.method_family}
        dispatch = getattr(slot, "dispatch_record", None)
        if dispatch is not None:
            row["dispatch_id"] = dispatch.dispatch_id
        if (isinstance(getattr(slot, "tick_id", None), str) and slot.tick_id
                and getattr(slot, "out_dir", None) is not None and str(slot.out_dir)
                and type(getattr(slot, "slot_id", None)) is int
                and type(getattr(slot, "launched_at", None)) in (int, float)
                and math.isfinite(slot.launched_at)):
            from .execution.worker_accounting import launch_key
            row["worker_launch_key"] = launch_key(slot)
        items[candidate.candidate_id] = row
    for cid in pending:
        if cid not in items and cid in candidates:
            items[cid] = {"status": "queued", "family": candidates[cid].method_family}
    idle_worker_gpus = sum(not slot.busy for slot in gpu_slots(pool))
    return {"observed_at": time.time(), "items": items, "idle_worker_gpus": idle_worker_gpus}


def captured_from_evidence(evidence):
    """Same-tick refresh preserves the original Controller observation time."""
    records = (getattr(evidence, "execution_realization", {}) or {}).get("work_records") or {}
    observed = records.get("current_observed_at")
    if observed is None:
        return None
    items = {}
    for row in records.get("entries", []):
        if row.get("current_status") not in {"running", "queued"}:
            continue
        item = {"status": row["current_status"], "family": row.get("family")}
        if row["current_status"] == "running" and row.get("dispatch_id"):
            item["dispatch_id"] = row["dispatch_id"]
        key = (row.get("execution") or {}).get("worker_launch_key")
        if key:
            item["worker_launch_key"] = key
        items[row["candidate_id"]] = item
    snapshot = {"observed_at": observed, "items": items}
    context = getattr(evidence, "task_context", None) or {}
    if "idle_worker_gpus" in context:
        snapshot["idle_worker_gpus"] = context["idle_worker_gpus"]
    return snapshot


def family_load(evidence):
    """Transient grouping for existing readers; never an independently stored map."""
    records = (getattr(evidence, "execution_realization", {}) or {}).get("work_records") or {}
    rows = {}
    for entry in records.get("entries", []):
        state, family = entry.get("current_status"), entry.get("family")
        if state not in {"running", "queued"} or not family:
            continue
        row = rows.setdefault(family, {"running": 0, "queued": 0})
        row[state] += 1
    return rows


def merge(current, views, receipts, result_entries, actions, dispatches, launches,
          spawning, *, origin, counts=None):
    """One stored list: actual current work and the existing selected executions.

    Parent rows are shared by exact reference. Scientific counts and process costs
    keep their existing scopes; no new score, classification or allocation policy.
    """
    from .identity import RecordRef, digest
    from .schemas import ResultRecord
    from .execution_example_config import execution_example_counts
    from .execution.failure_evidence import recorded_launch_configuration
    from .evidence.attribution import resolve_generating_record, _direct_parent_record
    from .tick.archive_snapshot import build_work_records
    from .evidence.route_ledger import candidate_route_id
    raw = {ref.local_id: (ref, row) for ref, row in result_entries if ref.kind == "result"}
    results = {rid: ResultRecord(**row) for rid, (_, row) in raw.items()}
    candidates = {a.candidate_id: a for a in actions}
    receipt_rows = {digest(ref.to_dict()): row for ref, row in receipts}
    records = deepcopy(current)
    rows = records["entries"]
    by_worker = {(row.get("family"), (row.get("execution") or {}).get("worker_launch_key")): row for row in rows
                 if (row.get("execution") or {}).get("worker_launch_key")}
    by_dispatch = {row["dispatch_id"]: row for row in rows if row.get("dispatch_id")}
    dispatch_by_worker = {}
    for dispatch in dispatches:
        key = dispatch_launch_key(dispatch)
        if key:
            dispatch_by_worker.setdefault(key, []).append(dispatch)
    row_actions = [(row, candidates.get(row.get("candidate_id"))) for row in rows]
    records["selection_by_family"] = {family: {key: deepcopy(value) for key, value in view.items()
        if key != "examples"} for family, view in views.items()}

    for family, view in views.items():
        for example in view.get("examples", []):
            sample = deepcopy(example)
            key = (sample.get("execution") or {}).get("worker_launch_key")
            existing = by_worker.get((family, key)) if key else None
            receipt = receipt_rows.get(digest(sample["detail_ref"]), {})
            generators = {}
            for source in receipt.get("source_refs", []):
                record = results.get(source.get("local_id"))
                if record is not None:
                    generator = resolve_generating_record(record, by_result_id=results, spawning_actions=spawning)
                    generators[generator.result_id] = generator
            linked = {spawning[g.result_id].candidate_id: spawning[g.result_id]
                      for g in generators.values() if g.result_id in spawning}
            action = next(iter(linked.values())) if len(linked) == 1 else None
            if existing is None:
                row = {"family": family, "state": "recorded_execution", **sample}
                if action is not None:
                    row.update(candidate_id=action.candidate_id, requested_config=deepcopy(action.config_delta))
                    try:  # The route_ledger's requested-setup identity of the spawning action (one owner).
                        row["route_id"] = candidate_route_id(action)
                    except (AttributeError, TypeError, ValueError):
                        row["route_id"] = None  # null = attribution unavailable, as in route_ledger
                else:
                    row.setdefault("route_id", None)
                starts = {d.dispatch_id: d for d in dispatch_by_worker.get(key, []) if d.status == "started"}
                if key and len(starts) == 1:
                    row["dispatch_id"] = next(iter(starts))
                rows.append(row)
                if key:
                    by_worker[(family, key)] = row
                if row.get("dispatch_id"):
                    by_dispatch[row["dispatch_id"]] = row
            else:
                row = existing
                row.update(sample)
            for linked_action in linked.values():
                row_actions.append((row, linked_action))
            # An archived result can carry a concrete parent even if its spawning
            # candidate was not retained. Use the same existing parent resolver.
            if not linked:
                for generator in generators.values():
                    parent = _direct_parent_record(generator, by_result_id=results, spawning_actions=spawning)
                    if parent is not None:
                        row_actions.append((row, SimpleNamespace(parent_result_id=parent.result_id,
                                                               intent_contract={})))

    # Preserve result-failure sampling and separately use
    # the same existing display count for dispatch/parse failures without a
    # safely co-selected execution. File order is not a fabricated common clock.
    limit = execution_example_counts(counts)["failure"]
    failures = {}
    failure_available = {}
    seen_dispatches = set()
    for dispatch in reversed(dispatches):
        if dispatch.status not in {"dispatch_failed", "parse_failed"} or dispatch.dispatch_id in seen_dispatches:
            continue
        seen_dispatches.add(dispatch.dispatch_id)
        action = candidates.get(dispatch.candidate_id)
        family = action.method_family if action is not None else dispatch.method_family
        if not family:
            continue
        failure_available[family] = failure_available.get(family, 0) + 1
        if len(failures.setdefault(family, [])) < limit:
            failures[family].append(dispatch)
    for family, events in failures.items():
        selection = records["selection_by_family"].setdefault(family, {})
        selection["dispatch_failure"] = {"shown": len(events), "available": failure_available[family]}
        added = []  # Merged in recorded order; this family's new rows are listed newest first.
        for dispatch in reversed(events):
            action = candidates.get(dispatch.candidate_id)
            key = dispatch_launch_key(dispatch)
            existing = by_dispatch.get(dispatch.dispatch_id) or (by_worker.get((family, key)) if key else None)
            if (existing is not None and existing.get("current_status")
                    and existing.get("dispatch_id") != dispatch.dispatch_id
                    and (key is None or (existing.get("execution") or {}).get("worker_launch_key") != key)):
                existing = None  # A different worker must never replace the current anchor.
            event = build_work_records([action] if action else [], [dispatch], launches,
                                      selected_candidate_ids=[dispatch.candidate_id])["entries"]
            event = event[0] if event and action is not None else {"candidate_id": dispatch.candidate_id,
                    "family": family, "dispatch_id": dispatch.dispatch_id,
                    "state": "failed", "system_reason": dispatch.system_reason,
                    "requested_config": None}
            if existing is None:
                row = event
                starts = {d.dispatch_id: d for d in dispatch_by_worker.get(key, []) if d.status == "started"}
                if key and len(starts) == 1:
                    start = next(iter(starts.values()))
                    row["dispatch_id"] = start.dispatch_id
                    row["system_reason"] = deepcopy(start.system_reason)
                    row["dispatch_failures"] = [{"dispatch_id": dispatch.dispatch_id,
                                                 "system_reason": deepcopy(dispatch.system_reason)}]
                if key:
                    row["execution"] = {"worker_launch_key": key, "identity_status": "recorded"}
                row["selected_for"] = ["failure"]
                added.append(row)
                by_dispatch[dispatch.dispatch_id] = row
                by_dispatch[row["dispatch_id"]] = row
                if key:
                    by_worker[(family, key)] = row
            else:
                row = existing
                primary = row.get("dispatch_id")
                if primary and primary != dispatch.dispatch_id:
                    events = row.setdefault("dispatch_failures", [])
                    if not any(e["dispatch_id"] == dispatch.dispatch_id for e in events):
                        events.append({"dispatch_id": dispatch.dispatch_id,
                                       "system_reason": deepcopy(dispatch.system_reason)})
                    excluded = {"family", "requested_config", "dispatch_id", "system_reason"}
                else:
                    excluded = {"family", "requested_config"}
                if row.get("state") == "dispatch_record_unavailable":
                    excluded.add("state")  # Terminal evidence must not hide a missing explicit start anchor.
                row.update({k: v for k, v in event.items() if k not in excluded})
                by_dispatch[dispatch.dispatch_id] = row
                row["selected_for"] = list(dict.fromkeys([*row.get("selected_for", []), "failure"]))
            row_actions.append((row, action))
        rows.extend(reversed(added))

    parents = {}
    def add_parent(row, action):
        if action is None:
            return
        contract = action.intent_contract or {}
        named = contract.get("execution_parent_ref")
        parent_id = action.parent_result_id
        if named is not None:
            try:
                ref = RecordRef.from_json(named)
            except ValueError:
                row["parent_context_status"] = "invalid_recorded_parent_reference"
                return
            if ref.archive_id != origin or ref.kind != "result":
                row["parent_context_status"] = "unavailable_parent_namespace"
                return
            parent_id = ref.local_id
        elif parent_id in raw:
            ref = raw[parent_id][0]
        else:
            if parent_id:
                row["parent_context_status"] = "unavailable_parent_record"
            return
        refs = row.setdefault("execution_parent_refs", [])
        if ref.to_dict() not in refs:
            refs.append(ref.to_dict())
        ident = digest(ref.to_dict())
        if ident in parents:
            return
        source = raw.get(parent_id)
        if source is None or source[0] != ref:
            parents[ident] = {"ref": ref.to_dict(), "status": "unavailable_recorded_revision"}
            return
        parent = results[parent_id]
        generator = resolve_generating_record(parent, by_result_id=results, spawning_actions=spawning)
        parent_action = spawning.get(generator.result_id)
        config, status = recorded_launch_configuration(generator.bins.get("effective_launch_config"))
        parents[ident] = {"ref": ref.to_dict(), "status": "recorded", "family": parent.method_family,
            "metrics": deepcopy(parent.metrics), "observation_profile": parent.bins.get("observation_profile"),
            "recorded_result_gpu_h": parent.gpu_h,
            "generating_setup": {"family": generator.method_family,
                "requested_config": deepcopy(parent_action.config_delta) if parent_action else None,
                "configuration": {"status": status, "value": config}}}
    for row, action in row_actions:
        add_parent(row, action)
    records["parents"] = parents
    represented = {row.get("candidate_id") for row in rows if row.get("candidate_id")}
    records["omitted_actions"] = max(0, records["total_actions"] - len(represented & set(candidates)))
    records["scope"] = "current_work_and_selected_execution_examples"
    records["interpretation"] = (
        "All captured current work first; history reuses the configured recent/failure/SU execution examples. "
        "Dispatch failures separately use the same failure display count. Exact physical worker keys or "
        "dispatch IDs merge rows; candidate identity alone never merges retries. A known start keeps "
        "dispatch_id; dispatch_failures carries each exact terminal dispatch ID and its own reason. Parent rows are shared "
        "by exact reference. Recorded process costs and SU ownership are unchanged; a shared parent "
        "does not create another SU or another parent charge. Missing measurements are unknown. "
        + records["interpretation"])
    return records
