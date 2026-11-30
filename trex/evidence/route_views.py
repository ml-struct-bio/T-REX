"""Shared read-only projections of the complete recorded route table.

No native imports, mutable archive reads or inferred default configurations.
Stored family observations omit the three counts derived from these rows.
"""
from copy import deepcopy
import json

FAMILY_COUNTS = ("owned_su", "strict_rows", "near_miss_rows")


def stored_family_accounting(accounting):
    if not isinstance(accounting, dict):
        return deepcopy(accounting)
    return {family: ({key: deepcopy(value) for key, value in entry.items()
                      if key not in FAMILY_COUNTS} if isinstance(entry, dict) else deepcopy(entry))
            for family, entry in accounting.items()}


def complete_routes(ledger):
    """Decode a complete table; a capped/unavailable table cannot supply totals."""
    if not isinstance(ledger, dict) or not isinstance(ledger.get("routes"), dict):
        raise ValueError("Complete route history is unavailable")
    rows, columns = ledger["routes"], ledger.get("columns")
    if (not isinstance(columns, (list, tuple)) or not columns
            or any(type(c) is not str for c in columns)
            or len(set(columns)) != len(columns) or "family" not in columns):
        raise ValueError("Route columns are unavailable or invalid")
    if ledger.get("omitted_routes") or any(
            key in ledger and (type(ledger[key]) is not int or ledger[key] != len(rows))
            for key in ("total", "shown")):
        raise ValueError("Route history is a partial view")
    decoded = []
    for rid, values in rows.items():
        if not isinstance(rid, str) or not isinstance(values, list) or len(values) != len(columns):
            raise ValueError("Invalid recorded route row")
        row = dict(zip(columns, values))
        if not isinstance(row["family"], str) or not row["family"]:
            raise ValueError("Recorded route family is missing")
        decoded.append((rid, row))
    return decoded


def family_accounting(evidence):
    """Present existing observations plus counts from this exact full summary."""
    out = stored_family_accounting(evidence.get("family_route_accounting") or {})
    try:
        rows = complete_routes(evidence.get("route_ledger"))
    except ValueError:
        rows = None
    families = set(out)
    if rows is not None:
        families.update(row["family"] for _, row in rows)
    for family in sorted(families):
        entry = out.setdefault(family, {})
        if not isinstance(entry, dict):
            continue
        for key in FAMILY_COUNTS:
            values = [row.get(key) for _, row in rows if row["family"] == family] if rows is not None else None
            entry[key] = (sum(values) if values is not None
                          and all(type(value) is int and value >= 0 for value in values)
                          else None)
    return out


def validate_route_where(where):
    if not isinstance(where, dict) or set(where) - {"family", "config", "execution_scope", "route_id"}:
        raise ValueError("Unknown route selector")
    for key in ("family", "route_id"):
        if key in where and (type(where[key]) is not str or not where[key]):
            raise ValueError("Route identities must be nonempty exact strings")
    if "config" in where and not isinstance(where["config"], dict):
        raise ValueError("Route config must be an exact recorded parameter mapping")
    if "execution_scope" in where and where["execution_scope"] is not None and not isinstance(where["execution_scope"], dict):
        raise ValueError("Execution scope must be an exact recorded mapping or null for de novo")
    try:
        json.dumps(where, sort_keys=True, allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise ValueError("Route selectors must be finite JSON values") from exc
    return deepcopy(where)



def _same_value(left, right):
    if type(left) in (int, float) and type(right) in (int, float):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same_value(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_same_value(a, b) for a, b in zip(left, right))
    return left == right


def query_routes(ledger, where, *, offset=0, limit=None):
    """Exact requested-config/input matching in the recorded table's order."""
    where = validate_route_where(where)
    if type(offset) is not int or offset < 0 or (limit is not None and (type(limit) is not int or limit < 1)):
        raise ValueError("Invalid route history page")
    rows = complete_routes(ledger)
    matches = []
    for rid, row in rows:
        if "route_id" in where and where["route_id"] != rid:
            continue
        if "family" in where and where["family"] != row["family"]:
            continue
        scope = row.get("execution_scope")
        if "config" in where and isinstance(scope, dict) and scope.get("status") == "unrecorded_candidate":
            continue  # An unrecorded config is not evidence that native defaults ran.
        # Same numeric values (8/8.0) match; booleans and strings remain distinct.
        if any(key not in row or not _same_value(row[key], where[key])
               for key in ("config", "execution_scope") if key in where):
            continue
        shown = deepcopy(row)
        if shown.get("operator_id") is None:
            shown.pop("operator_id", None)
        matches.append({"route_id": rid, "row": shown})
    if offset > len(matches):
        raise ValueError("Route offset outside available coverage")
    selected = matches[offset:offset + limit] if limit is not None else matches[offset:]
    end = offset + len(selected)
    return {"rows": selected, "total_matching": len(matches), "shown": len(selected),
            "next_offset": end if end < len(matches) else None,
            "order": ledger.get("order"),
            "meaning": "Exact requested config, not a subset or an effective-config match. "
                       "Omitted scope spans the displayed input scopes; null selects de novo. "
                       "Order is the recorded route order, not execution recency. "
                       "No match is not proof that the setup was never tried."}
