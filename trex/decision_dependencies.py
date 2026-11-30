"""Contract evidence supplied to a role, not scientific truth or positive outcomes.

The source is the validated frozen controller context. Required row components use
the existing compact renderer. Enrichment is bounded and a new model response is
required; collecting data in the controller never upgrades an earlier response.
"""
from copy import deepcopy
import json

from .identity import RecordRef, digest
from .method_lookup_view import verified_lookup_row
from .candidate_hypotheses import candidate_intent_contracts

PROFILE = "contract_dependencies"
KEY = "context_dependency_evidence"


def enabled(context):
    from .context_profiles import uses_evidence_links
    return uses_evidence_links(context)


def _items(value):
    # Dependency discovery precedes schema validation. Never coerce or repair a
    # malformed model field; its existing validator owns the local rejection.
    return value if isinstance(value, list) else []


def _refs(contract):
    if isinstance(contract, list):
        unique = {digest(ref): ref for item in contract for ref in _refs(item)}
        return list(unique.values())
    if not isinstance(contract, dict):
        return []
    comparisons = _items(contract.get("comparison_refs"))
    refs = [entry.get("ref") if isinstance(entry, dict) and "ref" in entry
            and not set(entry) - {"ref", "primary"} else entry for entry in comparisons]
    refs.extend(contract[k] for k in ("primary_comparison_ref", "execution_parent_ref") if contract.get(k))
    refs.extend(proposal["execution_parent_ref"] for proposal in _items(contract.get("proposals"))
                if isinstance(proposal, dict) and proposal.get("execution_parent_ref"))
    for request in _items(contract.get("requested_observations")):
        if isinstance(request, dict) and request.get("input_ref"):
            refs.append(request["input_ref"])
    unique = {}
    for ref in refs:
        try:
            parsed = RecordRef(**ref)
        except (ValueError, TypeError, KeyError):
            continue  # existing intent/ref validation rejects malformed choices
        unique[digest(parsed.to_dict())] = parsed.to_dict()
    return list(unique.values())


def _proposals(obj, role, candidates, *, source_hypotheses=None, archive_id=None):
    if not isinstance(obj, dict):
        return []
    if role == "planner":
        return [(f"cards:{i}", c, None, None) for i, c in enumerate(_items(obj.get("cards"))) if isinstance(c, dict)]
    result = []
    known = {c.candidate_id: c for c in candidates or []}
    resolved = {}
    def contracts(candidate):
        cid = candidate.candidate_id
        if cid not in resolved:
            try:
                views = candidate_intent_contracts(candidate, source_hypotheses, archive_id=archive_id)
                from .schemas import ActionCandidate
                stored = candidate.intent_contract
                if (type(candidate) is ActionCandidate and isinstance(stored, dict)
                        and not any(key in stored for key in ("snapshot_id", "execution_parent_ref"))):
                    # Source-free system comparison metadata imposes no
                    # proposal-evidence requirement, so its comparison ref is dropped here.
                    views = [{key: value for key, value in view.items() if key != "primary_comparison_ref"}
                             if isinstance(view, dict) else view for view in views]
                resolved[cid] = (views, None)
            except ValueError as exc:
                resolved[cid] = (None, str(exc))
        return resolved[cid]
    continued = {a["subject_ref"].get("local_id") for a in _items(obj.get("actions"))
                 if isinstance(a, dict) and a.get("action") == "continue"
                 and isinstance(a.get("subject_ref"), dict)
                 and a["subject_ref"].get("kind") == "candidate"
                 and isinstance(a["subject_ref"].get("local_id"), str)}
    for i, choice in enumerate(_items(obj.get("candidate_decisions"))):
        if not isinstance(choice, dict):
            continue
        cid = choice.get("candidate_id")
        candidate = known.get(cid) if isinstance(cid, str) else None
        if candidate is not None and (cid in continued or choice.get("startup_grant") is not None):
            views, error = contracts(candidate)
            result.append((f"candidate_decisions:{i}", views, candidate.candidate_id, error))
    for i, action in enumerate(_items(obj.get("actions"))):
        if not isinstance(action, dict):
            continue
        subject = action.get("subject_ref") or {}
        if not isinstance(subject, dict):
            continue
        local = subject.get("local_id")
        candidate = known.get(local) if subject.get("kind") == "candidate" and isinstance(local, str) else None
        if action.get("action") == "continue" and candidate is not None:
            views, error = contracts(candidate)
            result.append((f"actions:{i}", views, candidate.candidate_id, error))
        elif action.get("action") == "evaluate_more":
            result.append((f"actions:{i}", {"requested_observations": action.get("observation_requests") or []}, None, None))
    return result


def _facts(row):
    """Applicable measured values/status; no demand that values exist or pass."""
    row = deepcopy(row)
    bins = row.get("bins") or {}
    # Common baseline/input contract only. pH admission and geometry diagnostics
    # are still supplied by their existing lane views/validators; they are not
    # universal prerequisites for structural generation or a new observation.
    common_scope = {"observation_profile", "canonical_observation_profile", "scoring_protocol_sha256",
                    "canonical_evaluation_class", "evaluation_status"}
    scope = {k: bins[k] for k in sorted(common_scope) if k in bins}
    metrics = row.get("metrics") or {}
    facts = {"metrics": {k: metrics[k] for k in ("pLDDT", "iPAE", "binder_scRMSD") if k in metrics},
             "scope": scope}
    if row.get("advisory"):
        facts["advisory"] = row["advisory"]
    if "requested_interpretation" in row:
        facts["requested_interpretation"] = row["requested_interpretation"]
    if "execution_history" in row:
        facts["execution_history"] = {k: v for k, v in row["execution_history"].items() if k != "detail_ref"}
    return facts


def _ref_key(value):
    try:
        return digest(RecordRef(**value).to_dict())
    except (TypeError, ValueError, KeyError):
        return None


def _receipt_advisory(ref, row):
    """Project shown receipt facts without reconstructing unshown AF2 consistency."""
    from .observations.memory import mouse_metrics_view, row_view
    row = deepcopy(row)  # Caller has already verified the original row hash.
    entry = {**row, "detail_ref": ref}
    body = row.get("receipt_body")
    if isinstance(body, dict):
        if row.get("kind") == 'mouse_refold':
            entry["mouse"] = {
                **mouse_metrics_view({**body, "protocol_id": row.get("protocol_id")}),
                "cross_reactivity": body.get("cross_reactivity")}
        elif row.get("kind") == "complex_prediction":
            r = {"pose_support": body.get("pose_support")}
            if body.get("target_panel"):
                r.update(target_panel=body["target_panel"],
                         comparison=body.get("comparison"),
                         state_failures=body.get("state_failures", {}))
            samples = body.get("samples", [])
            if isinstance(samples, list) and all(isinstance(s, dict) for s in samples):
                r["invalid_samples"] = sum(s.get("mapping_status") != "complete" for s in samples)
            entry["complex_prediction"] = r
    return row_view(entry) if isinstance(entry.get("kind"), str) else None


def _visible_advisories(body, wanted, source_expansions=()):
    """Known shown layouts only; a citation without its values is insufficient."""
    if not wanted:
        return
    context = body.get("task_context") or {}
    observations = context.get("advisory_observations")
    for item in _items(observations.get("items") if isinstance(observations, dict) else None):
        if isinstance(item, dict) and _ref_key(item.get("detail_ref")) in wanted:
            yield item
    from .observations.memory import row_view
    evidence = body.get("evidence") or {}
    for name in ("advisory_prediction_designs", "advisory_mouse_designs"):
        collection = evidence.get(name)
        for item in _items(collection.get("items") if isinstance(collection, dict) else None):
            if not isinstance(item, dict) or _ref_key(item.get("detail_ref")) not in wanted:
                continue
            try:
                yield row_view(item)
            except (KeyError, TypeError, ValueError, AttributeError):
                continue  # Invalid optional projection cannot supply required facts.
    for expanded in body.get("context_expansions") or []:
        ref, row = expanded.get("ref"), verified_lookup_row(expanded, source_expansions)
        if (isinstance(ref, dict) and ref.get("kind") == "receipt" and _ref_key(ref) in wanted
                and row is not None):
            try:
                projected = _receipt_advisory(ref, row)
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
            if projected is not None:
                yield projected


def _advisory_covers(shown, required, alternatives):
    if not isinstance(required, list):
        return _covers(shown, required)
    inline = shown if isinstance(shown, list) else []
    for item in required:
        ref_key = _ref_key(item.get("detail_ref")) if isinstance(item, dict) else None
        options = [*inline, *(alternatives.get(ref_key, []) if ref_key else [])]
        if not any(_covers(option, item) for option in options):
            return False
    return True


def _visible_rows(body, source_expansions=()):
    from .decision_context import BATCH_CONDITIONS
    context = body.get("task_context") or {}
    common = ((context.get("input_row_coverage") or {}).get("common_bins") or {})
    shown_conditions = context.get(BATCH_CONDITIONS) or {}
    for row in context.get("input_rows") or []:
        if isinstance(row, dict) and isinstance(row.get("ref"), dict):
            restored = deepcopy(row)
            restored["bins"] = {**common, **(row.get("bins") or {})}
            if row.get("batch_id") in shown_conditions:  # shown once per batch, cited by batch_id
                restored["requested_interpretation"] = shown_conditions[row["batch_id"]]
            # Existing emergency row stubs lift scope fields to the top level.
            for key in ("canonical_evaluation_class", "observation_profile"):
                if key in row:
                    restored["bins"][key] = row[key]
            yield row["ref"], _facts(restored)
    bundle = body.get(KEY) or {}
    for row in bundle.get("rows") or []:
        if isinstance(row, dict) and isinstance(row.get("ref"), dict):
            yield row["ref"], row.get("facts") or {}
    for result in body.get("context_scope_results") or []:
        for row in result.get("rows") or []:
            if isinstance(row.get("ref"), dict) and "facts" in row:
                yield row["ref"], row["facts"]
    for expanded in body.get("context_expansions") or []:
        ref, row = expanded.get("ref"), verified_lookup_row(expanded, source_expansions)
        if isinstance(ref, dict) and row is not None:
            yield ref, _facts(row)
    # A canonical metric index or field page can supply an existing component;
    # do not fetch a full row merely because the same facts used another layout.
    index = context.get("input_row_index") or {}
    legend = index.get("legend") or {}
    columns = legend.get("columns") or []
    for values in index.get("rows") or []:
        if isinstance(values, dict) and isinstance(values.get("ref"), dict):
            yield values["ref"], {"metrics": {k: values[k] for k in ("pLDDT", "iPAE", "binder_scRMSD")
                                             if values.get(k) is not None}}
            continue
        if not isinstance(values, list) or len(values) != len(columns):
            continue
        entry = dict(zip(columns, values))
        ref = {k: entry.get(k, legend.get(k)) for k in ("archive_id", "kind", "local_id", "row_sha256")}
        if all(ref.values()):
            yield ref, {"metrics": {k: entry[k] for k in ("pLDDT", "iPAE", "binder_scRMSD")
                                     if entry.get(k) is not None}}
    for page in body.get("context_pages") or []:
        from .evidence_pages import page_field_path, verify_page
        request = page.get("request") or {}
        verify_page(page, context.get("snapshot_id"), request)
        field = page_field_path(request["field"])
        if field == ("metrics",) and isinstance(page.get("data"), dict):
            yield request["ref"], {"metrics": deepcopy(page["data"])}
        elif field == ("bins",) and isinstance(page.get("data"), dict):
            yield request["ref"], {"scope": deepcopy(page["data"])}


def assess(obj, *, role, context, payload, candidates=(), source_hypotheses=None, source_expansions=()):
    """Known snapshot refs only. Absence from snapshot is rejected by existing validators."""
    original_body = json.loads(payload)
    # Normalize owned presentation only. Exact lookup rows/pages retain their
    # original bytes until their existing source/hash checks have passed.
    body = dict(original_body)
    for key in ("task_context", "evidence", KEY, "context_scope_results"):
        if isinstance(body.get(key), (dict, list)):
            body[key] = deepcopy(body[key])
    rows = {digest(r["ref"]): r for r in context.get("input_rows") or []}
    visible = {}
    for ref, facts in _visible_rows(body, source_expansions):
        facts = deepcopy(facts)
        entry = visible.setdefault(digest(ref), {})
        for key, value in facts.items():
            if key == "advisory" and isinstance(value, list):
                previous = entry.get(key)
                entry[key] = [*(previous if isinstance(previous, list) else []), *value]
            elif isinstance(value, dict):
                entry.setdefault(key, {}).update(value)
            else:
                entry[key] = value
    proposals = _proposals(obj, role, candidates, source_hypotheses=source_hypotheses,
                           archive_id=context.get("archive_id"))
    required_rows = {digest(ref) for _, contract, _, _ in proposals for ref in _refs(contract)}
    wanted = {_ref_key(item.get("detail_ref"))
              for key in required_rows for item in _items((rows.get(key) or {}).get("advisory"))
              if isinstance(item, dict)} - {None}
    alternatives = {}
    for item in _visible_advisories(body, wanted, source_expansions):
        key = _ref_key(item.get("detail_ref"))
        if key:
            alternatives.setdefault(key, []).append(deepcopy(item))
    supplied_coverages = [(body.get(KEY) or {}).get("history_coverage"),
                         (body.get("task_context") or {}).get("parent_history_coverage"),
                         *(r.get("history_coverage") for r in body.get("context_scope_results") or [])]
    supplied_coverages = [deepcopy(value) for value in supplied_coverages]
    coverage = deepcopy(context.get("parent_history_coverage"))
    findings = []
    for proposal, contract, candidate_id, source_error in proposals:
        missing, required = [], []
        for ref in _refs(contract):
            key = digest(ref)
            if key not in rows:
                continue
            facts = deepcopy(_facts(rows[key]))
            shown = visible.get(key, {})
            components = [name for name, value in facts.items()
                          if (not _advisory_covers(shown.get(name), value, alternatives) if name == "advisory"
                              else name not in shown or not _covers(shown[name], value))]
            if "execution_history" in facts and coverage is not None and coverage not in supplied_coverages:
                components.append("history_coverage")
            required.append({"ref": ref, "components": list(facts)})
            if components:
                missing.append({"ref": ref, "components": components})
        findings.append({"proposal": proposal, "candidate_id": candidate_id, "required": required,
                         "missing": missing, "eligible": not missing and source_error is None,
                         **({"source_unavailable": source_error} if source_error is not None else {})})
    return {"schema": PROFILE, "role": role, "snapshot_id": context["snapshot_id"],
            "effective_view_sha256": digest(original_body), "proposals": findings,
            "meaning": "Required scoped row components supplied; not scientific correctness or launch authority."}


def _covers(shown, required):
    if isinstance(required, dict):
        return isinstance(shown, dict) and all(k in shown and _covers(shown[k], v) for k, v in required.items())
    if isinstance(required, list):
        return (isinstance(shown, list) and len(shown) == len(required)
                and all(_covers(s, r) for s, r in zip(shown, required)))
    return type(shown) is type(required) and shown == required


def enrich(body, context, assessment, *, max_refs):
    """Retrieve bounded components from the frozen context, not a new archive scan."""
    if digest({k: v for k, v in context.items() if k != "context_sha256"}) != context.get("context_sha256"):
        raise ValueError("Dependency source context hash mismatch")
    rows = {digest(r["ref"]): r for r in context.get("input_rows") or []}
    needed = {}
    for proposal in assessment["proposals"]:
        for item in proposal["missing"]:
            needed.setdefault(digest(item["ref"]), item["ref"])
    if not needed:
        return None
    old = body.get(KEY) or {}
    kept = {digest(r["ref"]): r for r in old.get("rows") or []}
    selected = list(needed.items())[:max_refs]
    for key, ref in selected:
        kept[key] = {"ref": ref, "facts": _facts(rows[key])}
    bundle = {"schema": PROFILE, "snapshot_id": context["snapshot_id"],
              "source_context_sha256": context["context_sha256"], "rows": list(kept.values()),
              "history_coverage": context.get("parent_history_coverage"),
              "instruction": "Required evidence was added. Reconsider and return a new decision on this input; prior proposals are not approved."}
    if old == bundle:
        return None
    return {**body, KEY: bundle}


def defer(obj, assessment):
    """Drop affected proposals only; keep raw text separately and audit every deferral."""
    out = deepcopy(obj)
    blocked = {p["proposal"] for p in assessment.get("proposals", []) if not p["eligible"]}
    for field in ("cards", "candidate_decisions", "actions"):
        if isinstance(out.get(field), list):
            out[field] = [v for i, v in enumerate(out[field]) if f"{field}:{i}" not in blocked]
    # Removing a choice leaves rank gaps. Preserve the model's relative order;
    # do not turn the local deferral into a spurious whole-response repair call.
    # The current decision contract has one global rank.
    original = obj.get("candidate_decisions")
    if isinstance(original, list) and original and len(out.get("candidate_decisions", [])) != len(original):
        ranks = [d.get("global_rank") for d in original if isinstance(d, dict)]
        if (len(ranks) == len(original) and all(type(r) is int for r in ranks)
                and sorted(ranks) == list(range(1, len(ranks) + 1))):
            remaining = out["candidate_decisions"]
            for rank, d in enumerate(sorted(remaining, key=lambda d: d["global_rank"]), 1):
                d["global_rank"] = rank
    return out
