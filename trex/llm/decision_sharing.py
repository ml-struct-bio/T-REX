"""Lossless sharing of repeated values in the current decision input only.

No archive, dependency evidence row, execution authority, scientific value or selection changes.
Render from the canonical input again whenever the packer changes that input.
"""
from __future__ import annotations

from copy import deepcopy
import json

SHARED = "decision_shared"
from ..decision_sharing_contract import LEGEND


def _json(value):
    """Type-sensitive JSON identity; do not coerce non-JSON inputs."""
    def valid(item):
        if isinstance(item, dict):
            return all(type(k) is str and valid(v) for k, v in item.items())
        if isinstance(item, list):
            return all(valid(v) for v in item)
        return item is None or type(item) in (str, int, float, bool)
    if not valid(value):
        return None
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (ValueError, TypeError):
        return None


def _size(value):
    encoded = _json(value)
    return None if encoded is None else len(json.dumps(encoded).encode())


def _path(parts):
    path = "input:"
    for i, part in enumerate(parts):
        if type(part) is int:
            path += f"[{part}]"
        elif part and not any(c in part for c in ".[]"):
            path += ("." if i else "") + part
        else:
            path += "[" + json.dumps(part) + "]"
    return path


def _parts(path):
    if not isinstance(path, str) or not path.startswith("input:"):
        raise ValueError("Malformed decision sharing input path")
    text, result, pos = path[6:], [], 0
    decoder = json.JSONDecoder()
    while pos < len(text):
        if text[pos] == "[":
            try:
                part, length = decoder.raw_decode(text[pos + 1:])
            except (ValueError, TypeError) as exc:
                raise ValueError("Malformed decision sharing input path") from exc
            pos += length + 1
            if pos >= len(text) or text[pos] != "]" or type(part) not in (str, int):
                raise ValueError("Malformed decision sharing input path")
            if type(part) is int and part < 0:
                raise ValueError("Malformed decision sharing input path")
            result.append(part)
            pos += 1
        else:
            if result:
                if text[pos] != ".":
                    raise ValueError("Malformed decision sharing input path")
                pos += 1
            start = pos
            while pos < len(text) and text[pos] not in ".[":
                pos += 1
            if start == pos:
                raise ValueError("Malformed decision sharing input path")
            result.append(text[start:pos])
    if not result:
        raise ValueError("Malformed decision sharing input path")
    return result


def _resolve(body, parts):
    value = body
    try:
        for part in parts:
            if isinstance(value, list):
                if type(part) is not int or part < 0:
                    raise ValueError("Invalid decision sharing list index")
            elif not isinstance(value, dict) or type(part) is not str:
                raise ValueError("Invalid decision sharing source")
            value = value[part]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Missing decision sharing source") from exc
    return value


def _histories(body):
    candidates = body.get("candidates")
    if isinstance(candidates, list):
        for index, candidate in enumerate(candidates):
            history = candidate.get("recorded_setup_history") if isinstance(candidate, dict) else None
            if isinstance(history, dict):
                yield ("candidates", index, "recorded_setup_history"), history


def _ledger_row(body, route_id):
    evidence = body.get("evidence")
    ledger = evidence.get("route_ledger") if isinstance(evidence, dict) else None
    if not isinstance(ledger, dict) or not isinstance(ledger.get("routes"), dict):
        return None
    columns, row = ledger.get("columns"), ledger["routes"].get(route_id)
    if (not isinstance(columns, (list, tuple)) or not columns
            or any(type(c) is not str for c in columns) or len(set(columns)) != len(columns)
            or not isinstance(row, list) or len(row) != len(columns)):
        return None
    mapped = dict(zip(columns, row))
    # The existing candidate-history renderer omits only this empty compatibility key.
    if mapped.get("operator_id") is None:
        mapped.pop("operator_id", None)
    return mapped


def _reserved(body):
    if SHARED in body:
        return True
    return any("row_ref" in history for _, history in _histories(body))


def present(body):
    """Return a private wire view and metadata, sharing only exact duplicates.

    The caller owns profile gating. Historical similarly named fields stay intact.
    All savings include the shared-value table and its explanatory legend.
    """
    out = deepcopy(body)
    metadata = {"changed": False, "changes": [], "saved_transmitted_bytes": 0}
    if not isinstance(body, dict):
        return out, metadata
    if _reserved(body):
        return out, metadata
    before = _size(body)
    if before is None:
        return out, metadata
    shared, changes = {"meaning": LEGEND}, []

    # Exact candidate-bound route history can share a shown columnar row, or one
    # mapping when multiple candidates repeat a route missing from the shown ledger.
    repeated_routes = {}
    for path, history in _histories(out):
        rid, row = history.get("route_id"), history.get("row")
        signature = _json(row)
        if isinstance(rid, str) and rid and isinstance(row, dict) and signature is not None:
            repeated_routes.setdefault((rid, signature), []).append((path, history))
    for (rid, signature), members in repeated_routes.items():
        row = members[0][1]["row"]
        shown = _ledger_row(out, rid)
        if shown is not None and _json(shown) == signature:
            source = _path(("evidence", "route_ledger", "routes", rid))
            if _size({"row_ref": source}) >= _size({"row": row}):
                continue
        else:
            if len(members) < 2:
                continue
            table = shared.get("route_rows", {})
            key = f"r{len(table) + 1}"
            entry = {"route_id": rid, "row": deepcopy(row)}
            source = _path((SHARED, "route_rows", key, "row"))
            old_size = sum(_size({"row": row}) for _ in members)
            new_size = sum(_size({"row_ref": source}) for _ in members) + _size({key: entry})
            if new_size >= old_size:
                continue
            shared.setdefault("route_rows", {})[key] = entry
        for path, history in members:
            del history["row"]
            history["row_ref"] = source
            changes.append({"path": _path((*path, "row")), "source": source})
    if not changes:
        return out, metadata
    out[SHARED] = shared
    saved = before - _size(out)
    if saved <= 0:
        return deepcopy(body), metadata
    return out, {"changed": True, "changes": changes, "saved_transmitted_bytes": saved}


def expand(body):
    """Return a private exact reconstruction of our known wire representation.

    Never resolve dependency evidence or historical similarly named fields. Invalid
    generated aliases fail explicitly rather than inventing a value or taking a
    different candidate/route/configuration as the source.
    """
    out = deepcopy(body)
    shared = out.get(SHARED) if isinstance(out, dict) else None
    if not isinstance(shared, dict) or shared.get("meaning") != LEGEND:
        return out
    if set(shared) - {"meaning", "route_rows"}:
        raise ValueError("Unknown decision sharing table")
    for _, history in _histories(out):
        if "row_ref" not in history:
            continue
        parts, rid = _parts(history["row_ref"]), history.get("route_id")
        if "row" in history or not isinstance(rid, str) or not rid:
            raise ValueError("Conflicting candidate route source")
        if len(parts) == 4 and parts[:3] == ["evidence", "route_ledger", "routes"] and parts[3] == rid:
            row = _ledger_row(out, rid)
        elif len(parts) == 4 and parts[:2] == [SHARED, "route_rows"] and parts[3] == "row":
            entry = _resolve(out, parts[:3])
            if not isinstance(entry, dict) or entry.get("route_id") != rid:
                raise ValueError("Candidate route identity mismatch")
            row = entry.get("row")
        else:
            raise ValueError("Invalid candidate route source")
        if not isinstance(row, dict) or _json(row) is None:
            raise ValueError("Missing or malformed candidate route row")
        history["row"] = deepcopy(row)
        del history["row_ref"]
    del out[SHARED]
    return out
