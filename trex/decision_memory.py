"""Rebuildable committed-decision episodes, never LLM-derived execution authority."""
from __future__ import annotations

from collections import Counter

from .identity import RecordRef, digest
from .schemas import hypothesis_comparison_refs


def _requested_observations(state, decision_id, refs):
    """``evaluate_more`` observation requests of one decision and what they returned (requested X -> got Y).

    Read from the advisory observation records (each keeps the decision/request IDs that admitted
    or reused it). Advisory and non-blocking: listed beside the episode, never part of its status.
    Blinded observation records and tau-calibration repeats are left out, as in task_context.
    """
    from .proton import blinding
    visible = blinding.visible_observation_state(state)
    out = []
    for oid, record in sorted((visible.get("advisory_observations") or {}).items()):
        if record.get("kind") == blinding.CALIBRATION_KIND:
            continue
        for request in record.get("requests", []):
            if request.get("decision_id") != decision_id:
                continue
            item = {"request_id": request.get("request_id"), "hypothesis_id": request.get("hypothesis_id"),
                    "observation_id": oid, "kind": record.get("kind"), "protocol_id": record.get("protocol_id"),
                    "molecule_key": record.get("molecule_key"), "input_ref": request.get("input_ref"),
                    "status": record.get("status"), "failure_reason": record.get("failure_reason"),
                    "detail_ref": refs.get("observation:" + oid)}
            if record.get("status") == "complete":
                from .observations.memory import receipt_body
                body = receipt_body(record) or {}
                if record.get("kind") == "complex_prediction":
                    item["outcome"] = {"pose_support": body.get("pose_support"),
                                       "per_model_aggregate": {m: e.get("aggregate") for m, e in
                                                               ((body.get("support") or {}).get("models") or {}).items()},
                                       "invalid_samples": len(body.get("invalid_samples") or [])}
                else:
                    item["outcome"] = {"metrics": body.get("metrics")}
            out.append(item)
    return out


def _merged_requests(state, visible, decision, action):
    """Structural campaigns: requests of one evaluate_more that reused an existing observation/L key.

    Read from the committed decision's own responses; the status is the record's current one
    (blinded observation records are left out, as in task_context).
    """
    if action.get("action") != "evaluate_more" or "observation_requests" not in action:
        return []
    response = (decision.get("responses") or {}).get(action.get("request_id")) or {}
    out = []
    for item in response.get("observation_requests") or []:
        if not item.get("reused"):
            continue
        if item.get("observation_id") is not None:
            record = visible.get(item["observation_id"])
            if record is None:
                continue
            out.append({"request_id": item.get("request_id"), "outcome": "merged_into_existing",
                        "observation_id": item["observation_id"], "status": record.get("status")})
        elif item.get("obligation_id") is not None:
            obligation = state["obligations"].get(item["obligation_id"]) or {}
            out.append({"request_id": item.get("request_id"), "outcome": "merged_into_existing",
                        "obligation_id": item["obligation_id"], "status": obligation.get("status")})
    return out[:16]


def nonrejected_actions(decision):
    """Project non-rejected proposals. Keep all raw proposals on the source decision."""
    actions = decision["actions"]
    if not decision.get("rejections"):
        return actions
    rejected = {r["details"]["action_index"] for r in decision["rejections"]
                if "action_index" in (r.get("details") or {})}
    responses = decision["responses"]
    matched = [a for i, a in enumerate(actions) if i not in rejected
               and isinstance(a, dict) and isinstance(a.get("request_id"), str)
               and a["request_id"] in responses]
    # A response keyed by a shared ID cannot identify its proposal on its own.
    counts = Counter(a["request_id"] for a in matched)
    return [a for a in matched if counts[a["request_id"]] == 1]


def _action_view(state, visible, decision, action):
    view = {"action": action["action"], "subject_ref": action["subject_ref"],
            "reason": action.get("reason"), "reason_refs": action.get("reason_refs", [])}
    merged = _merged_requests(state, visible, decision, action) if visible is not None else []
    if merged:
        view["observation_outcomes"] = merged
    return view


def episodes(origin, state, summary, entries, *, target_profile, evaluator, candidate_family=None,
             source_hypotheses=None):
    """Decision episode capsules over committed decisions and their batches.

    A batch reserved by ``TrancheLedger.reserve_wave`` (fixed qualification wave)
    records no ``method_family``; ``candidate_family(candidate_id)`` (the archived
    ActionCandidate) supplies it, else the family stays unrecorded (``None``,
    never guessed) and is left out of ``families``.
    """
    available = {digest(ref.to_dict()) for ref, _ in entries}
    from .candidate_hypotheses import candidate_intent_contracts
    if source_hypotheses is None:
        source_hypotheses = {(ref.local_id, ref.row_sha256): row for ref, row in entries
            if ref.kind == "hypothesis" and digest(row) == ref.row_sha256}
    available_refs = {ref.local_id: ref.to_dict() for ref, _ in entries
                      if ref.kind == "receipt" and str(ref.local_id).startswith("observation:")}
    from .decision_rule_profiles import a5x_decision_rules
    from .proton import blinding
    visible = ((blinding.visible_observation_state(state).get("advisory_observations") or {})
               if a5x_decision_rules() else None)  # merge feedback (structural campaigns)
    capsules, sources = [], []
    for decision_id, decision in state.get("scientific_decisions", {}).items():
        actions = nonrejected_actions(decision)
        batch_ids = list(dict.fromkeys([*decision["approved_candidate_ids"],
            *(a["subject_ref"]["local_id"] for a in actions if a["subject_ref"]["kind"] == "batch")]))
        observations, batches, dependencies, questions = [], {}, [], []
        unresolved = False
        for bid in batch_ids:
            batch, counts = state["batches"][bid], summary["batches"][bid]
            unresolved |= (not counts["obligation_closed"] or not batch["batch_sealed"]
                           or batch["dispatch_state"] in {"reserved", "claimed"})
            candidate = batch.get("approved_candidate", {})
            try:
                contexts = candidate_intent_contracts(candidate, source_hypotheses, archive_id=origin)
            except ValueError as exc:
                unresolved = True
                contexts = []
                stored = candidate.get("intent_contract")
                if isinstance(stored, dict):
                    dependencies.extend(stored[key] for key in ("execution_parent_ref", "primary_comparison_ref")
                                        if stored.get(key))
                questions.append({"batch_id": bid, "source_intent_status": "unavailable", "reason": str(exc)})
            for contract in contexts:
                contract = contract if isinstance(contract, dict) else {}
                dependencies.extend(hypothesis_comparison_refs(contract))
                if contract.get("execution_parent_ref"):
                    dependencies.append(contract["execution_parent_ref"])
                questions.append({"batch_id": bid, "intent": contract.get("intent"),
                                  **({"reference_origin": contract["reference_origin"]} if contract.get("reference_origin") else {}),
                                  "description": contract.get("description")})
            family = batch.get("method_family")
            batches[bid] = {"method_family": family,
                "dispatch_state": batch["dispatch_state"], "coverage": counts,
                "native_charged_GPU_h": batch["charged_gpu_h"]}
            if family is None:
                family = candidate_family(bid) if candidate_family is not None else None
                batches[bid].update(method_family=family, method_family_source=(
                    "archived_action_candidate" if family is not None else "unrecorded_fixed_wave_batch"))
            for oid in batch["observation_ids"]:
                obs = state["obligations"][oid]
                observations.append({"obligation_id": oid, "status": obs["status"],
                    "receipt_ref": obs.get("receipt_ref"), "failure_reason": obs.get("failure_reason"),
                    "evaluation_key": obs.get("evaluation_key"),
                    "charged_GPU_h": sum(a["charged_gpu_h"] for a in obs["attempts"])})
        outcome_refs = list({digest(o["receipt_ref"]): o["receipt_ref"] for o in observations
                             if o["receipt_ref"]}.values())
        dependencies = list({digest(r): r for r in dependencies}.values())
        missing = [r for r in [*dependencies, *outcome_refs] if digest(r) not in available]
        failing = [o for o in observations if o["status"] == "incomplete" or o["failure_reason"]]
        # Only the failing obligations' own receipts are protected evidence of
        # an operational failure; the episode's other (successful) outcomes stay pageable.
        failure_refs = list({digest(o["receipt_ref"]): o["receipt_ref"] for o in failing
                             if o["receipt_ref"]}.values())
        has_failure = bool(failing)
        has_failure |= any(b["coverage"]["invalid_final_rows"] for b in batches.values())
        if unresolved or missing:
            status = "unresolved"
        elif not batches:
            status = "control_committed_effect_unassessed"
        elif has_failure:
            status = "closed_with_execution_or_measurement_failures"
        elif not outcome_refs:
            status = "closed_without_new_measurements"
        else:
            status = "admitted_measurements_complete"
        row = {"schema": "decision_episode_v1", "decision_id": decision_id,
            "archive_id": origin, "source_decision": decision,
            "source_basis": "Committed decision and current batch/obligation projection; enclosing context binds the ledger revision/hash.",
            "scope": {"target_profile_sha256": digest(target_profile),
                      "evaluator_profile_sha256": digest(evaluator)},
            "questions": questions, "batches": batches, "observations": observations,
            "advisory_observations": _requested_observations(state, decision_id, available_refs),
            "dependencies": dependencies, "outcome_refs": outcome_refs,
            "unresolved_refs": missing, "status": status,
            "control_effect": "unassessed; commitment is not execution confirmation",
            "experimental_endpoints": "unmeasured",
            "cost_semantics": "Batch-to-date; overlapping episodes must not be summed."}
        ref = RecordRef(origin, "receipt", "episode:" + digest(decision_id), digest(row))
        sources.append((ref, row))
        capsules.append({"decision_id": decision_id, "detail_ref": ref.to_dict(),
            **({"reference_origin": decision["reference_origin"]} if decision.get("reference_origin") else {}),
            "source_snapshot_id": decision["snapshot_id"], "status": status,
            "questions": questions, "actions": [_action_view(state, visible, decision, a) for a in actions],
            "families": sorted({b["method_family"] for b in batches.values() if b["method_family"] is not None}),
            "batch_coverage": {bid: b["coverage"] for bid, b in batches.items()},
            "dependencies": dependencies, "outcome_refs": outcome_refs,
            "failure_refs": failure_refs,
            "failure_counts": {"failing_obligations": len(failing),
                               "invalid_final_rows": sum(b["coverage"]["invalid_final_rows"] for b in batches.values())},
            "unresolved_refs": missing, "has_execution_or_measurement_failure": bool(has_failure),
            "interpretation": "Committed action and receipt coverage, not hypothesis support or assay success."})
    return capsules, sources


def outcome_contexts(state, sources):
    """Join a displayed outcome to the public decision that requested it.

    Existing episode rows own the exact committed source. This is a view index,
    not a second decision store or a command to enforce an earlier conditional.
    Observation joins require the request's decision, ID, input and protocol;
    a same-parent or latest-decision match cannot substitute for them.
    """
    by_batch, by_observation = {}, {}
    decisions = {row["decision_id"]: (ref.to_dict(), row["source_decision"])
                 for ref, row in sources}

    def context(decision_id, action):
        ref, decision = decisions[decision_id]
        return {"decision_id": decision_id, "detail_ref": ref,
                "source_snapshot_id": decision["snapshot_id"],
                "subject_ref": action.get("subject_ref"), "request_id": action.get("request_id"),
                "reason": action.get("reason"), "reason_refs": action.get("reason_refs", []),
                "meaning": "Original public expectation/conditions for these results; reconsider in the current decision, not an enforced stop."}

    actions_by_decision = {did: nonrejected_actions(decision) for did, (_, decision) in decisions.items()}
    for did, (_, decision) in decisions.items():
        approved = set(decision.get("approved_candidate_ids", []))
        for action in actions_by_decision[did]:
            subject = action.get("subject_ref") or {}
            if (action.get("action") == "continue" and subject.get("kind") == "candidate"
                    and subject.get("local_id") in approved):
                value = context(did, action)
                expectation = (decision.get("launch_expectations") or {}).get(subject["local_id"])
                if expectation:
                    value["launch_expectation"] = expectation
                by_batch.setdefault(subject["local_id"], []).append(value)
    for record in (state.get("advisory_observations") or {}).values():
        linked = []
        for request in record.get("requests", []):
            did = request.get("decision_id")
            if did not in decisions:
                continue  # automatic request or unavailable decision, never guessed
            matches = [action for action in actions_by_decision[did]
                       if any(item.get("request_id") == request.get("request_id")
                              and item.get("input_ref") == request.get("input_ref")
                              and item.get("kind") == record.get("kind")
                              and item.get("protocol_id") == record.get("protocol_id")
                              for item in action.get("observation_requests", []))]
            if len(matches) == 1:
                value = {**context(did, matches[0]), "input_ref": request.get("input_ref"),
                         "observation_request_id": request.get("request_id")}
                if value not in linked:
                    linked.append(value)
        by_observation[record["observation_id"]] = linked
    return by_batch, by_observation


def working_episodes(capsules, limit=16):
    """Preserve open work and each route's latest operational counterexample."""
    reasons = {}
    for item in capsules:
        if item["status"] == "unresolved":
            reasons.setdefault(item["decision_id"], []).append("unresolved_episode")
    last_failure = {}
    for item in capsules:
        if item["has_execution_or_measurement_failure"]:
            for family in item["families"]:
                last_failure[family] = item["decision_id"]
    for key in last_failure.values():
        reasons.setdefault(key, []).append("latest_route_operational_failure")
    # A standby commit (``<decision_id>:standby:<candidate>``) belongs to its planning
    # decision; the recent window counts planning decisions, not commits.
    parent = lambda decision_id: decision_id.split(":standby:", 1)[0]
    recent = []
    for item in reversed(capsules):
        if parent(item["decision_id"]) not in recent:
            if len(recent) == limit:
                break
            recent.append(parent(item["decision_id"]))
    for item in capsules:
        if parent(item["decision_id"]) in recent:
            reasons.setdefault(item["decision_id"], []).append("recent_episode")
    selected = [{**item, "retention_reasons": reasons[item["decision_id"]]}
                for item in capsules if item["decision_id"] in reasons]
    return {"items": selected, "shown": len(selected), "total": len(capsules),
            "omitted": len(capsules) - len(selected),
            "policy": "all_unresolved_latest_failure_per_route_and_recent",
            "scope": "Operational episodes; biological lessons and causal attribution are not inferred."}


# ---------------------------------------------------------------------------
# Always-on supply signals
# ---------------------------------------------------------------------------

SUPPLY_PROFILE = "always_on_supply_signals_v1"
PH_SUPPLY_FIELDS = ("PH_admissible_parents", "PH_admissible_distinct_roots",
                    "pilot_coverage_shortfall", "cost_gpu_h_per_new_eligible_root")
NEAR_MISS_AXES = ("pLDDT", "iPAE", "binder_scRMSD")


def measured(value, **extra):
    return {"value": value, "status": "measured", **extra}


def unknown(reason, **extra):
    return {"value": None, "status": "unknown", "reason": reason, **extra}


def _measure_value(value):
    import math
    if isinstance(value, dict):
        return bool(value) and all(_measure_value(v) for v in value.values())
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def normalize_ph_supply(summary) -> dict:
    """Accept {field: {value, status}} or {field: value, field_status: status}.

    Anything not explicitly measured with a finite nonnegative value is unknown;
    a missing provider value never becomes zero.
    """
    out = {}
    for key in PH_SUPPLY_FIELDS:
        raw = summary.get(key) if isinstance(summary, dict) else None
        if isinstance(raw, dict) and "status" in raw and "value" not in raw:
            # Composite value (pilot_coverage_shortfall: {parents:{value,status}, root_clusters:{...},
            # status}): measured only when the composite and every component are measured.
            parts = {k: v for k, v in raw.items() if isinstance(v, dict) and "status" in v}
            value = {k: v.get("value") for k, v in parts.items()} or None
            status = (raw["status"] if not parts or all(v["status"] == "measured" for v in parts.values())
                      else "unknown")
            reason = raw.get("reason") or next((f"{k}:{v.get('reason') or v['status']}" for k, v in parts.items()
                                                if v["status"] != "measured"), None)
        elif isinstance(raw, dict) and "status" in raw:
            value, status, reason = raw.get("value"), raw.get("status"), raw.get("reason")
        else:
            value = raw
            status = summary.get(f"{key}_status") if isinstance(summary, dict) else None
            reason = None
        counts_only = key != "cost_gpu_h_per_new_eligible_root" and not isinstance(value, dict)
        if status == "measured" and _measure_value(value) and (not counts_only or type(value) is int):
            out[key] = measured(value)
        else:
            out[key] = unknown(reason or ("provider_reported_unknown" if status == "unknown"
                                          else "missing_or_invalid_provider_value"))
    return out


def root_supply(roots, input_rows) -> dict:
    """Distinct original-parent roots at the receipt's root TM; unknown roots are never counted."""
    receipt = roots.receipt
    coverage = receipt["coverage"]
    status = receipt["status"]
    scope = {"tm_threshold": receipt["tm_threshold"], "pool_scope": receipt["pool_scope"],
             "receipt_sha256": receipt["receipt_sha256"]}
    if coverage["root_designs"] == 0:
        distinct = measured(0, complete=True)
    elif status == "ok":
        distinct = measured(coverage["distinct_root_clusters"],
                            complete=coverage["root_designs_clustered"] == coverage["root_designs"],
                            unclustered_root_designs=coverage["root_designs"] - coverage["root_designs_clustered"])
    else:
        distinct = unknown(f"root_clustering_{status}")
    by_class = {"complete_canonical_L": set(), "strict": set()}
    unknown_rows = {"complete_canonical_L": 0, "strict": 0}
    for row in input_rows:
        state = (row.get("structural_progress") or {}).get("status")
        if state not in {"strict", "valid_nonstrict"}:
            continue
        cluster = roots.cluster_of(row["ref"])
        for name in ("complete_canonical_L", "strict"):
            if name == "strict" and state != "strict":
                continue
            if cluster is None:
                unknown_rows[name] += 1
            else:
                by_class[name].add(cluster)
    def counted(name):
        if distinct["status"] != "measured":
            return unknown(distinct["reason"])
        return measured(len(by_class[name]), rows_with_unknown_root=unknown_rows[name],
                        complete=unknown_rows[name] == 0)
    return {"distinct_root_clusters": distinct,
            "distinct_root_clusters_with_complete_canonical_L": counted("complete_canonical_L"),
            "distinct_root_clusters_with_strict": counted("strict"),
            "root_designs": measured(coverage["root_designs"]),
            "records_with_unknown_origin": measured(coverage["records"] - coverage["records_with_known_origin"]),
            "scope": scope}


def near_miss_supply(input_rows) -> dict:
    """Per-axis deficits of canonical L near misses (native/advisory rows excluded)."""
    import statistics
    from .success_criteria import is_near_miss
    from .evaluation_policy import record_policy
    rows = [row for row in input_rows
            if (row.get("structural_progress") or {}).get("status") == "valid_nonstrict"
            and is_near_miss(row.get("metrics") or {}, policy=record_policy(row))]
    axes = {}
    for axis in NEAR_MISS_AXES:
        gaps = [row["structural_progress"]["axes"][axis] for row in rows]
        failing = [a for a in gaps if not a["meets_target"]]
        values = [a["gap_to_boundary"] for a in failing]
        axes[axis] = {"n_failing": measured(len(failing)),
                      "n_exclusive_boundary_unmet": measured(sum(a["exclusive_boundary_unmet"] for a in failing)),
                      "min_gap_to_boundary": measured(min(values)) if values else unknown("no_failing_near_miss_rows"),
                      "median_gap_to_boundary": measured(statistics.median(values)) if values else unknown("no_failing_near_miss_rows"),
                      "unit": failing[0]["unit"] if failing else None}
    return {"n_near_miss_canonical_evaluations": measured(len(rows)), "axes": axes,
            "scope": "complete canonical primary L near misses; gaps in native units, never summed"}


def _flatten(value, prefix=""):
    if isinstance(value, dict) and value.get("status") in {"measured", "unknown"} and "value" in value:
        return {prefix: value}
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            out.update(_flatten(item, f"{prefix}.{key}" if prefix else key))
        return out
    return {}


def change_vs_previous(current, previous) -> dict:
    """Deltas only between two measured scalar values; otherwise unknown."""
    if not previous:
        return {"status": "unknown", "reason": "no_previous_snapshot_supply"}
    before, after = _flatten(previous), _flatten(current)
    changes = {}
    for path, now in after.items():
        then = before.get(path)
        if then is None:
            changes[path] = unknown("absent_in_previous_snapshot")
        elif (now["status"] == then["status"] == "measured" and type(now["value"]) in (int, float)
              and type(then["value"]) in (int, float)):
            changes[path] = measured(now["value"] - then["value"])
        else:
            changes[path] = unknown("not_measured_in_both_snapshots")
    return {"status": "measured", "items": changes}


def previous_context(adapter, evidence):
    from .campaign_profiles import goal_profile
    from .schemas import EvidenceSummary
    previous = None
    for row in adapter.archive.iter_records(EvidenceSummary, copy_records=False):
        prior = row.task_context
        if row.target_id == evidence.target_id and prior.get("profile") == goal_profile():
            previous = prior
    # The selected result stays owned; unrelated history need not be copied.
    from copy import deepcopy
    return deepcopy(previous)


_UNSET = object()


def lane_ph_supply(adapter, context) -> dict:
    """The single PH supply source of a snapshot.

    The Proton lane's own admission pass (``parent_supply.supply_summary``,
    computed once in ``campaign_runtime.proton_lane``) is normalized here; the
    supply is never recomputed. A configured lane whose admission was not
    assessed reports every value unknown with the lane reasons.
    """
    if not adapter.config.get("proton"):
        return {key: unknown("ph_lane_not_configured") for key in PH_SUPPLY_FIELDS}
    supply = context.get("parent_supply") or {}
    summary = supply.get("supply_summary")
    if not summary:
        reasons = "; ".join(supply.get("lane_reasons") or []) or "admission_not_assessed"
        return {key: unknown(f"ph_lane_admission_unassessed: {reasons}"[:300]) for key in PH_SUPPLY_FIELDS}
    return normalize_ph_supply(summary)


def supply_signals(adapter, evidence, context, *, roots=_UNSET, root_error=None, previous=_UNSET) -> dict:
    """Always-on planning-snapshot supply evidence; every value measured|unknown.

    ``roots`` is the snapshot's one root map (``campaign_runtime._root_map``);
    when it could not be computed the root values are unknown with the reason,
    never an aborted projection. ``previous`` is the previous archived
    decision context when the caller already scanned for it.
    """
    from .identity import atomic_json
    if roots is _UNSET:
        from .structural_roots import adapter_root_clusters
        try:  # The same root-map call as the Proton lane.
            roots = adapter_root_clusters(adapter)
        except Exception as exc:  # noqa: BLE001 - supply evidence never halts planning
            roots, root_error = None, f"{type(exc).__name__}: {exc}"
    rows = context.get("input_rows", [])
    receipt = None
    if roots is not None:
        directory = adapter.archive.root / "structural_root_receipts"
        directory.mkdir(exist_ok=True)
        receipt_path = directory / f"{roots.receipt['receipt_sha256']}.json"
        if not receipt_path.exists():
            atomic_json(receipt_path, roots.receipt)
        receipt = {"sha256": roots.receipt["receipt_sha256"],
                   "path": str(receipt_path.relative_to(adapter.archive.root))}
        root_values = root_supply(roots, rows)
    else:
        reason = f"root_map_unavailable: {root_error or 'unknown'}"[:300]
        root_values = {key: unknown(reason) for key in (
            "distinct_root_clusters", "distinct_root_clusters_with_complete_canonical_L",
            "distinct_root_clusters_with_strict", "root_designs", "records_with_unknown_origin")}
    current = {"roots": root_values, "near_miss": near_miss_supply(rows)}
    if "proton_pottsmpnn_redesign" in (context.get("capabilities") or context.get("methods") or {}):
        current = {"ph": lane_ph_supply(adapter, context), **current}
    if previous is _UNSET:
        previous = previous_context(adapter, evidence)
    prior = (previous or {}).get("supply_signals")
    return {"profile": SUPPLY_PROFILE, **current,
            "change_vs_previous": change_vs_previous(current, {k: prior[k] for k in current if k in prior}
                                                     if isinstance(prior, dict) else None),
            "root_receipt": receipt,
            **({"ph_source": "Proton lane admission pass of this snapshot (parent_supply.supply_summary); "
                             "not recomputed"} if "ph" in current else {}),
            "meaning": ("Supply evidence for the next decision; unknown is never zero, "
                        "and none of these values is SU credit or an experimental outcome.")}
