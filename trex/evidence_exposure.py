"""Audit what survived packing, separately from full controller evidence.

This records supplied representations, not model comprehension or scientific
sufficiency. Projection paths are view-relative JSON pointers, NOT assertions
that derived view fields exist in the original row. A proposal dependency gate
must use explicit source-to-view mappings before consuming this inventory.
"""
from __future__ import annotations

import hashlib
import json

from .identity import RecordRef, digest
from .method_lookup_view import verified_lookup_row

REF_FIELDS = ("archive_id", "kind", "local_id", "row_sha256")
_MISSING = object()
# These declared template positions describe field types; they name no record.
SCHEMA_PATHS = {"/task_context/action_schema/reason_ref_fields",
                "/task_context/presentation/detail_ref_catalog/ref_shape"}


def _pointer(part):
    return str(part).replace("~", "~0").replace("/", "~1")


def _leaves(value, prefix=""):
    if isinstance(value, dict) and value:
        return [p for key, child in value.items() for p in _leaves(child, prefix + "/" + _pointer(key))]
    if isinstance(value, list) and value:
        return [p for i, child in enumerate(value) for p in _leaves(child, prefix + "/" + str(i))]
    return [prefix or "/"]


def inventory(request, *, source_expansions=()):
    """Use pack_request's effective wire view, never its uncompressed input body.

    Static members were already merged back at their transmitted paths by the
    packer. Index/page summaries and exact lookup rows keep distinct semantics.
    The receipt is audit data only and must not be inserted into a model prompt.
    Projected lookups additionally need the controller's raw source rows; a
    display marker alone cannot establish their source binding.
    """
    body = json.loads(request["validation_payload"])
    context = body.get("task_context") or {}
    records, invalid = {}, []

    def add(ref, path, representation="identity_only", projection=_MISSING, **metadata):
        try:
            parsed = RecordRef(**{k: ref[k] for k in REF_FIELDS})
        except (KeyError, TypeError, ValueError):
            invalid.append(path)
            return
        item = records.setdefault(digest(parsed.to_dict()), {"ref": parsed.to_dict(), "occurrences": []})
        shown = {"path": path, "representation": representation, **metadata}
        if projection is not _MISSING:
            shown.update(projection_field_paths=sorted(_leaves(projection)),
                         projection_sha256=digest(projection))
        item["occurrences"].append(shown)

    def walk(value, path=""):
        if path in SCHEMA_PATHS:
            return
        if isinstance(value, dict):
            if all(k in value for k in REF_FIELDS):
                add(value, path)
            for key, child in value.items():
                walk(child, path + "/" + _pointer(key))
        elif isinstance(value, list):
            for i, child in enumerate(value):
                walk(child, path + "/" + str(i))

    walk(body)
    bundle = body.get("context_dependency_evidence") or {}
    for i, row in enumerate(bundle.get("rows") or []):
        if isinstance(row, dict) and isinstance(row.get("ref"), dict):
            add(row["ref"], f"/context_dependency_evidence/rows/{i}/facts", "contract_projection",
                row.get("facts"), source_context_sha256=bundle.get("source_context_sha256"))
    for i, row in enumerate(context.get("input_rows") or []):
        if isinstance(row, dict) and isinstance(row.get("ref"), dict):
            # Compact/stub metrics are still supplied; neither form is a full row.
            projection = {k: v for k, v in row.items() if k != "ref"}
            common = (context.get("input_row_coverage") or {}).get("common_bins")
            shared = ({"shared_bins_source": {"path": "/task_context/input_row_coverage/common_bins",
                                               "sha256": digest(common)}} if isinstance(common, dict) and common else {})
            add(row["ref"], f"/task_context/input_rows/{i}", "row_projection", projection, **shared)
    index = context.get("input_row_index") or {}
    legend = index.get("legend") or {}
    columns = legend.get("columns") or []
    for i, values in enumerate(index.get("rows") or []):
        if isinstance(values, dict) and isinstance(values.get("ref"), dict):
            add(values["ref"], f"/task_context/input_row_index/rows/{i}", "index_projection",
                {k: v for k, v in values.items() if k != "ref"}, null_semantics=legend.get("metrics"))
            continue
        if not isinstance(values, list) or len(values) != len(columns):
            invalid.append(f"/task_context/input_row_index/rows/{i}")
            continue
        projection = dict(zip(columns, values))
        ref = {"archive_id": legend.get("archive_id"), "kind": legend.get("kind"),
               "local_id": projection.get("local_id"), "row_sha256": projection.get("row_sha256")}
        add(ref, f"/task_context/input_row_index/rows/{i}", "index_projection", projection,
            null_semantics=legend.get("metrics"))
    for i, expanded in enumerate(body.get("context_expansions") or []):
        if isinstance(expanded, dict) and isinstance(expanded.get("ref"), dict) and "row" in expanded:
            row, ref = expanded["row"], expanded["ref"]
            exact = digest(row) == ref.get("row_sha256")
            verified = exact or verified_lookup_row(expanded, source_expansions) is not None
            representation = "full_row" if exact else "row_projection" if verified else "unverified_row"
            add(ref, f"/context_expansions/{i}/row", representation, row, exact_source_hash=exact)
            if not verified:
                invalid.append(f"/context_expansions/{i}")
    for i, bundle in enumerate(body.get("context_scope_results") or []):
        if isinstance(bundle.get("source_ref"), dict) and bundle.get("source_field") == "route_ledger":
            add(bundle["source_ref"], f"/context_scope_results/{i}/rows", "route_history",
                bundle.get("rows"), source_field="route_ledger",
                source_context_sha256=bundle.get("source_context_sha256"))
        for j, row in enumerate(bundle.get("rows") or []):
            if isinstance(row.get("ref"), dict) and "facts" in row:
                add(row["ref"], f"/context_scope_results/{i}/rows/{j}/facts", "contract_projection",
                    row["facts"], source_context_sha256=bundle.get("source_context_sha256"))
    for i, page in enumerate(body.get("context_pages") or []):
        if not isinstance(page, dict):
            continue
        source = page.get("request") or {}
        if isinstance(source.get("ref"), dict) and "data" in page:
            add(source["ref"], f"/context_pages/{i}/data", "field_page", page.get("data"),
                source_field=source.get("field"), offset=source.get("offset"),
                complete_field=page.get("complete_field"), complete_record=False)
    messages = request.get("messages", [{"role": "user", "content": request["payload"]}])
    receipt = {"schema": "trex.evidence-exposure.v1", "snapshot_id": context.get("snapshot_id"),
               "source": request.get("exposure_source", "final_packed_effective_view"),
               "records": [records[k] for k in sorted(records)],
               "invalid_locations": sorted(set(invalid)), "inventory_valid": not invalid,
               "effective_view_sha256": digest(body),
               "system_sha256": hashlib.sha256(request["system"].encode()).hexdigest(),
               "user_payload_sha256": hashlib.sha256(request["payload"].encode()).hexdigest(),
               "messages_sha256": digest(messages),
               "meaning": "Supplied representations only; not comprehension, dependency sufficiency or execution authority."}
    sharing = (request.get("receipt") or {}).get("decision_value_sharing")
    if sharing:
        receipt["decision_sharing"] = {
            "source": "context_packing.decision_value_sharing",
            "changes_sha256": digest(sharing.get("changes")),
            "representation": "Owning-field paths reconstructed from exact values shared in the same transmitted input."}
    if request.get("reference_transport"):
        receipt["reference_view_id"] = request["reference_transport"]["reference_view_id"]
        receipt["effective_view_representation"] = "shown facts with controller-restored canonical reference identities"
    return {**receipt, "manifest_sha256": digest(receipt)}
