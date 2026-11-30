"""Deterministic partial views of controller-verified immutable evidence rows.

A page hash binds the returned transport payload, not a Merkle proof. The trusted
controller resolves and verifies the complete source row before selecting a page.
Pages are presentation only; they never establish complete comparison coverage.
"""
from __future__ import annotations

import copy

from .identity import RecordRef, digest, require_digest


def page_field_path(field) -> tuple[str, ...]:
    """Resolve an exact key selector; strings remain literal top-level keys."""
    if isinstance(field, str):
        path = (field,)
    elif isinstance(field, list):
        path = tuple(field)
    else:
        raise ValueError("Page field must be an exact key or a nonempty list of exact keys")
    if not path or any(not isinstance(key, str) or not 1 <= len(key) <= 128 for key in path):
        raise ValueError("Page field must be an exact key or a nonempty list of exact keys")
    return path


def validate_request(request):
    if not isinstance(request, dict) or set(request) != {"ref", "field", "offset", "limit"}:
        raise ValueError("Page request needs ref, field, offset and limit only")
    try:
        RecordRef.from_json(request["ref"])
    except ValueError as exc:
        raise ValueError(f"Page ref needs an exact typed record reference: {exc}") from exc
    page_field_path(request["field"])
    if type(request["offset"]) is not int or request["offset"] < 0:
        raise ValueError("Page offset must be a nonnegative integer")
    if type(request["limit"]) is not int or not 1 <= request["limit"] <= 16:
        raise ValueError("Page limit must be an integer from 1 to 16")
    result = copy.deepcopy(request)
    return result


def project_page(snapshot_id, request, row, *, diagnostic_report=None):
    """Page a verified row, or its controller-verified attached base diagnostic metrics."""
    request = validate_request(request)
    require_digest(snapshot_id)
    if digest(row) != request["ref"]["row_sha256"]:
        raise ValueError("Page source row hash mismatch")
    field, offset, limit = (request[key] for key in ("field", "offset", "limit"))
    path = page_field_path(field)
    artifact_sha = None
    if diagnostic_report is not None:
        if request['ref']['kind'] != 'result' or path[:3] != ('artifacts', 'target_diagnostics', 'metrics'):
            raise ValueError('Diagnostic artifact pages require an exact result metric field')
        artifact_sha = require_digest((row.get('artifacts') or {}).get('target_diagnostics_sha256'))
        if diagnostic_report.get('artifact_sha256') != artifact_sha:
            raise ValueError('Diagnostic artifact is not bound to this result revision')
        value = {'metrics': diagnostic_report['metrics']}
        path = path[2:]
    else:
        value = row
    for key in path:
        if not isinstance(value, dict) or key not in value:
            raise ValueError("Page field is absent; missing is not empty evidence")
        value = value[key]
    if isinstance(value, dict):
        keys = sorted(value)
        total = len(keys)
        data = {key: value[key] for key in keys[offset:offset + limit]}
        kind = "object"
    elif isinstance(value, list):
        total, data, kind = len(value), value[offset:offset + limit], "array"
    else:
        if offset != 0 or limit != 1:
            raise ValueError("Scalar field requires offset 0 and limit 1")
        total, data, kind = 1, value, "scalar"
    if offset >= total and not (total == 0 and offset == 0):
        raise ValueError("Page offset is outside field coverage")
    end = min(offset + limit, total)
    page = {"schema": "evidence_field_page_v1", "snapshot_id": snapshot_id,
            "request": request, "field_kind": kind, "data": copy.deepcopy(data),
            "total_items": total, "returned_items": end - offset,
            "next_offset": end if end < total else None,
            "complete_field": offset == 0 and end == total, "complete_record": False,
            "authority": "presentation_only_controller_verified_source"}
    if artifact_sha is not None:
        page["artifact_sha256"] = artifact_sha
    return {**page, "page_sha256": digest(page)}


def verify_page(page, snapshot_id, request):
    """Check controller response binding; source verification is in project_page."""
    request = validate_request(request)
    if (not isinstance(page, dict) or page.get("schema") != "evidence_field_page_v1"
            or page.get("snapshot_id") != snapshot_id or validate_request(page.get("request")) != request
            or page.get("complete_record") is not False
            or page.get("authority") != "presentation_only_controller_verified_source"
            or page.get("page_sha256") != digest({k: v for k, v in page.items() if k != "page_sha256"})):
        raise ValueError("Context page does not match its frozen request/payload hash")
