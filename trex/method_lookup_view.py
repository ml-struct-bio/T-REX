"""Private metadata displays of controller-verified lookup responses.

The resolver and dialogue keep raw rows/pages for integrity and deduplication.
Only the packer's private transmitted copy uses these method projections.
"""
from __future__ import annotations

from copy import deepcopy

from .identity import digest
from .evidence_pages import page_field_path
from .method_view import merge_method_view
from .target_context_view import normalize_context

_CARD_SCHEMAS = frozenset({"trex.method-card-view"})
_NOTES_SCHEMA = "trex.capability-notes.v1"


def _cards_valid(cards):
    return (isinstance(cards, list)
            and all(isinstance(card, dict) and isinstance(card.get("method_family"), str)
                    and card["method_family"] for card in cards)
            and len({card["method_family"] for card in cards}) == len(cards))


def _marker(schema, ref):
    return {
        "source_schema": schema,
        "source_row_sha256": ref["row_sha256"],
        "meaning": "Derived display. The exact ref binds the archived source row, not this displayed row.",
    }


def _full(entry):
    if not isinstance(entry, dict) or "row_projection" in entry:
        return entry
    row, ref = entry.get("row"), entry.get("ref")
    if (not isinstance(row, dict) or not isinstance(ref, dict)
            or digest(row) != ref.get("row_sha256")):
        return entry
    schema = row.get("schema")
    if schema in _CARD_SCHEMAS and _cards_valid(row.get("cards")):
        source, shape = {"method_cards": row["cards"]}, "cards"
    elif (schema == _NOTES_SCHEMA and isinstance(row.get("families"), dict)
            and all(isinstance(family, str) and isinstance(notes, dict)
                    for family, notes in row["families"].items())):
        source, shape = {"capabilities": row["families"]}, "families"
    elif (isinstance(row.get("observation_id"), str) and
          any(key in row for key in ("protocol_id", "receipt_body", "kind"))):
        result = deepcopy(entry)
        result["row"] = deepcopy(row)
        result["row_projection"] = _marker(schema or "observation_record", ref)
        return result
    elif (ref.get("kind") == "result" and isinstance(row.get("metrics"), dict)
          and isinstance(row.get("bins"), dict)):
        result = deepcopy(entry)
        result["row"] = deepcopy(row)
        result["row_projection"] = _marker(schema or "result_record", ref)
        return result

    else:
        return entry
    result = deepcopy(entry)
    result["row"] = {key: deepcopy(value) for key, value in row.items()
                     if key not in {"schema", shape}}
    result["row"]["methods"] = deepcopy(normalize_context(merge_method_view(source)))["methods"]
    result["row_projection"] = _marker(schema, ref)
    return result


def _top_level_page_field(request):
    """Recognize top-level displays without treating nested paths as field names."""
    if not isinstance(request, dict):
        return None
    try:
        path = page_field_path(request.get("field"))
    except ValueError:
        return None
    return path[0] if len(path) == 1 else None


def _page(page):
    if (not isinstance(page, dict) or "row_projection" in page
            or page.get("schema") != "evidence_field_page_v1"
            or page.get("authority") != "presentation_only_controller_verified_source"
            or page.get("complete_record") is not False):
        return page
    request = page.get("request")
    ref = request.get("ref") if isinstance(request, dict) else None
    if (not isinstance(ref, dict) or ref.get("kind") != "receipt"
            or not isinstance(ref.get("local_id"), str)
            or not ref["local_id"].startswith("method_cards:")
            or _top_level_page_field(request) != "cards" or page.get("field_kind") != "array"
            or not _cards_valid(page.get("data"))
            or page.get("page_sha256") != digest({key: value for key, value in page.items()
                                                if key != "page_sha256"})):
        return page
    methods = deepcopy(normalize_context(merge_method_view({"method_cards": page["data"]})))["methods"]
    result = deepcopy(page)
    # The source page's list order, request and coverage remain unchanged.
    result["data"] = [{"method_family": card["method_family"],
                       **methods[card["method_family"]]} for card in page["data"]]
    result["row_projection"] = {
        **_marker(page["schema"], ref),
        "source_page_sha256": page["page_sha256"],
        "meaning": "Derived method-card page. The ref binds the archived row; source_page_sha256 binds the original page; page_sha256 binds this displayed page.",
    }
    result["page_sha256"] = digest({key: value for key, value in result.items()
                                   if key != "page_sha256"})
    return result


def _observation_page(page):
    if (not isinstance(page, dict) or "row_projection" in page
            or page.get("schema") != "evidence_field_page_v1"
            or page.get("authority") != "presentation_only_controller_verified_source"
            or page.get("complete_record") is not False):
        return page
    request = page.get("request")
    ref = request.get("ref") if isinstance(request, dict) else None
    field = _top_level_page_field(request)
    allowed = {"observation_protocols", "advisory_observations", "advisory_prediction_designs",
               "advisory_mouse_designs", "advisory_observation_summary"}
    if (not isinstance(ref, dict) or field not in allowed
            or not isinstance(page.get("data"), (dict, list))
            or page.get("page_sha256") != digest({k: v for k, v in page.items() if k != "page_sha256"})):
        return page
    result = deepcopy(page)
    data = page["data"]
    if field == "observation_protocols":
        if isinstance(data, dict):
            data = deepcopy(data)
        elif all(isinstance(row, dict) and set(row) >= {"key", "value"} for row in data):
            data = [{**deepcopy(row), "key": (row["key"]),
                     "value": deepcopy(row["value"])} for row in data]
        else:
            return page
    else:
        data = deepcopy(data)
    result["data"] = data
    result["request"]["field"] = (request["field"])
    result["row_projection"] = {
        **_marker(page["schema"], ref),
        "source_page_sha256": page["page_sha256"],
        "meaning": "Public observation display. The ref and source_page_sha256 bind the original row/page; page_sha256 binds this display.",
    }
    result["page_sha256"] = digest({k: v for k, v in result.items() if k != "page_sha256"})
    return result


def project_expansions(body):
    """Copy supported metadata displays without fetching rows or granting authority.

    Only recognized, hash-bound responses are projected. Other or malformed rows
    remain unchanged for their existing integrity consumer, without a new gate.
    """
    result = deepcopy(body)
    if isinstance(result, dict):
        for key, project in (("context_expansions", _full), ("context_pages", _page)):
            if isinstance(result.get(key), list):
                result[key] = [(_observation_page(project(entry)) if key == "context_pages" else project(entry))
                               for entry in result[key]]
    return result


def verified_lookup_row(expanded, source_expansions=()):
    """Accept raw rows or exact displays re-derived from controller-owned raw rows."""
    if not isinstance(expanded, dict):
        return None
    ref, row = expanded.get("ref"), expanded.get("row")
    if not isinstance(ref, dict) or not isinstance(row, dict):
        return None
    if digest(row) == ref.get("row_sha256"):
        return row
    if not isinstance(expanded.get("row_projection"), dict):
        return None
    for source in source_expansions:
        if (not isinstance(source, dict) or source.get("ref") != ref
                or "row_projection" in source or not isinstance(source.get("row"), dict)
                or digest(source["row"]) != ref.get("row_sha256")):
            continue
        expected = project_expansions({"context_expansions": [source]})["context_expansions"][0]
        if ("row_projection" in expected
                and digest(row) == digest(expected["row"])
                and digest(expanded["row_projection"]) == digest(expected["row_projection"])):
            return row
    return None
