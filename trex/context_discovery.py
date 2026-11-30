"""Bounded parent, route and excluded-evaluation discovery in the existing immutable snapshot.

Selectors read identities and existing observations; they never grant execution
authority. Method/config filters describe prior recorded attempts, not inferred
scientific suitability. A config-delta hash is not an effective-config hash.
"""
from copy import deepcopy

from .identity import RecordRef, digest, require_digest

KEY = "context_scope_results"
REQUEST = "needs_context_scopes"
PROFILE = "snapshot_scope_results"


def validate(request):
    if not isinstance(request, dict) or set(request) != {"collection", "where", "offset", "limit"}:
        raise ValueError("Scope lookup needs collection, where, offset and limit")
    if request["collection"] not in {"parents", "routes", "results"} or not isinstance(request["where"], dict):
        raise ValueError("Only snapshot parents, routes and excluded evaluations are searchable")
    where = request["where"]
    if request["collection"] == "routes":
        from .evidence.route_views import validate_route_where
        validate_route_where(where)
    elif request["collection"] == "results":
        fields = {"family", "protocol_sha256", "target_scope_sha256", "critic_usage", "verification"}
        if (set(where) != fields or where.get("verification") != "excluded_unverified"
                or any(not isinstance(v, str) or not v or len(v) > 256 for v in where.values())):
            raise ValueError("Result lookup needs an exact evaluation group and excluded_unverified")
        require_digest(where["target_scope_sha256"])
    elif set(where) - {"local_id", "attempt_method", "config_delta_sha256"}:
        raise ValueError("Unknown scope selector")
    if request["collection"] == "parents" and any(not isinstance(v, str) or not v or len(v) > 256 for v in where.values()):
        raise ValueError("Selectors must be bounded exact strings")
    if "config_delta_sha256" in where:
        require_digest(where["config_delta_sha256"])
    if type(request["offset"]) is not int or request["offset"] < 0:
        raise ValueError("Scope offset must be a nonnegative integer")
    from .decision_context import LIMITS
    if type(request["limit"]) is not int or not 1 <= request["limit"] <= LIMITS["max_refs_per_lookup"]:
        raise ValueError("Scope limit exceeds the shared ref budget")
    return deepcopy(request)


def resolve(request, context, snapshot):
    from .decision_dependencies import _facts
    request = validate(request)
    if not enabled(context, request["collection"]):
        raise ValueError("Scoped discovery is not enabled")
    if request["collection"] == "routes":
        return _routes(request, context, snapshot)
    if request["collection"] == "results":
        return _results(request, context, snapshot)
    where, matches = request["where"], []
    for row in context.get("input_rows") or []:
        if where.get("local_id") is not None and row["ref"]["local_id"] != where["local_id"]:
            continue
        if "attempt_method" in where or "config_delta_sha256" in where:
            ref = (row.get("execution_history") or {}).get("detail_ref")
            attempts = snapshot.resolve(RecordRef(**ref)).get("attempts", []) if ref else []
            if not any(("attempt_method" not in where or a.get("method_family") == where["attempt_method"])
                       and ("config_delta_sha256" not in where or a.get("config_delta_sha256") == where["config_delta_sha256"])
                       for a in attempts):
                continue
        matches.append(row)
    matches.sort(key=lambda r: (r["ref"]["archive_id"], r["ref"]["local_id"], r["ref"]["row_sha256"]))
    offset, limit = request["offset"], request["limit"]
    if offset > len(matches):
        raise ValueError("Scope offset outside available coverage")
    rows = []
    for row in matches[offset:offset + limit]:
        snapshot.resolve(RecordRef(**row["ref"]))  # exact original revision
        rows.append({"ref": row["ref"], "family": row.get("family"), "facts": _facts(row)})
        history_ref = (row.get("execution_history") or {}).get("detail_ref")
        if history_ref:
            rows[-1]["history_ref"] = history_ref
        if row.get("lineage_returns"):
            rows[-1]["lineage_returns"] = row["lineage_returns"]
    out = {"schema": PROFILE, "snapshot_id": context["snapshot_id"], "request": request,
           "source_context_sha256": context["context_sha256"], "rows": rows,
           "total_matching": len(matches), "shown": len(rows),
           "next_offset": offset + len(rows) if offset + len(rows) < len(matches) else None,
           "history_coverage": context.get("parent_history_coverage"),
           "meaning": "Within this frozen context and recorded attempt coverage; absence is not proof of never tried."}
    return {**out, "bundle_sha256": digest(out)}


def verify(bundle, context, request):
    validate(request)
    if (bundle.get("schema") != PROFILE or bundle.get("snapshot_id") != context["snapshot_id"]
            or bundle.get("source_context_sha256") != context["context_sha256"]
            or bundle.get("request") != request or len(bundle.get("rows", [])) > request["limit"]
            or bundle.get("bundle_sha256") != digest({k: v for k, v in bundle.items() if k != "bundle_sha256"})):
        raise ValueError("Scope result does not match its frozen context/request/hash")
    if request["collection"] == "routes" and (
            bundle.get("source_ref") != context.get("summary_ref")
            or bundle.get("source_field") != "route_ledger"):
        raise ValueError("Route history source differs from its frozen summary")



def enabled(context, collection):
    from .decision_dependencies import enabled as parent_enabled
    return collection in {"routes", "results"} or (collection == "parents" and parent_enabled(context))


def _results(request, context, snapshot):
    from .methods.evidence import _binder_hash, _evaluation_groups, _excluded_unverified
    from .schemas import ResultRecord

    records, refs = [], {}
    for row in context.get("input_rows") or []:
        ref = RecordRef.from_json(row["ref"])
        if ref.kind != "result":
            raise ValueError("Result lookup source must be a result ref")
        record = ResultRecord(**snapshot.resolve(ref))
        records.append(record)
        refs[record.result_id] = ref.to_dict()
    _, groups = _evaluation_groups(records)
    where = request["where"]
    key = tuple(where[k] for k in ("family", "protocol_sha256", "target_scope_sha256", "critic_usage"))
    matches = []
    for record in groups.get(key, {}).get("rows", []):
        sequence = _binder_hash(record)
        if _excluded_unverified(record, sequence):
            matches.append({"ref": refs[record.result_id], "family": record.method_family,
                            "facts": {"scope": {k: record.bins[k] for k in
                                ("output_chain_identity", "scoring_protocol_status") if k in record.bins},
                                "binder_sequence_sha256": sequence or None}})
    matches.sort(key=lambda row: (row["ref"]["archive_id"], row["ref"]["local_id"], row["ref"]["row_sha256"]))
    offset, limit = request["offset"], request["limit"]
    if offset > len(matches):
        raise ValueError("Scope offset outside available coverage")
    rows = matches[offset:offset + limit]
    out = {"schema": PROFILE, "snapshot_id": context["snapshot_id"], "request": request,
           "source_context_sha256": context["context_sha256"], "rows": rows,
           "total_matching": len(matches), "shown": len(rows),
           "next_offset": offset + len(rows) if offset + len(rows) < len(matches) else None,
           "meaning": "Excluded result records in this frozen context, not recent executions. "
                      "Missing binder hash or unverified protocol excludes a measurement; "
                      "validation facts are not model measurements or parent qualification. "
                      "Use the exact result ref for original mapping, metrics and execution provenance."}
    return {**out, "bundle_sha256": digest(out)}


def _routes(request, context, snapshot):
    from .evidence.route_views import query_routes
    source = RecordRef.from_json(context["summary_ref"])
    row = snapshot.resolve(source)
    if not isinstance(row, dict):
        raise ValueError("Route history source is not a recorded summary")
    selection = query_routes(row.get("route_ledger"), request["where"],
                             offset=request["offset"], limit=request["limit"])
    out = {"schema": PROFILE, "snapshot_id": context["snapshot_id"], "request": request,
           "source_context_sha256": context["context_sha256"],
           "source_ref": source.to_dict(), "source_field": "route_ledger", **selection}
    return {**out, "bundle_sha256": digest(out)}


def legend(context=None):
    from .decision_context import LIMITS
    collections = {"routes": {
        "where": {"family": "optional exact method family",
                  "config": "optional complete explicit requested config; not a subset; omitted values stay omitted",
                  "execution_scope": "optional exact recorded input scope; null means de novo; omit for all scopes",
                  "route_id": "optional exact recorded route ID"},
        "source": "Same frozen EvidenceSummary.route_ledger; full table before the display cap"}}
    collections["results"] = {"where": {
        "family": "required exact evaluation-group family",
        "protocol_sha256": "required exact group's protocol_sha256; recorded unrecorded token is allowed",
        "target_scope_sha256": "required exact group's target_scope_sha256",
        "critic_usage": "required exact group's critic_usage",
        "verification": "excluded_unverified (required)"},
        "source": "Same frozen result rows; limit counts excluded records, not recent events. "
                  "Returns exact refs and validation facts; use refs for original metrics and execution provenance."}
    if enabled(context or {}, "parents"):
        collections["parents"] = {"where": {"local_id": "optional exact local ID",
            "attempt_method": "optional prior method", "config_delta_sha256": "optional prior delta hash"}}
    return {"request_key": REQUEST,
            "request": {"collection": "routes", "where": {"family": "method family"},
                        "offset": 0, "limit": LIMITS["max_refs_per_lookup"]},
            "collections": collections,
            "envelope": "Only snapshot_id, needs_context_scopes:[one request], rationale. Omit unused where keys.",
            "meaning": "Optional lookup for Planner and Supervisor inside the existing shared rounds/time/byte budget. "
                       "Route limit counts matching setups in recorded order, not recent executions. "
                       "Requested and observed effective settings remain distinct; no match is not proof of never tried."}
