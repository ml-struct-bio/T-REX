"""One route row owns its selected diagnostic feedback.

Value and feedback selections keep their independent order and limits. Projection
never promotes an unselected route's numerical values into the feedback view.
"""
from copy import deepcopy
from dataclasses import replace

SHARED_IDENTITY = ("strategy_key", "family", "root_family", "parent_strategy_key", "config_delta")
IDENTITY_KEYS = frozenset((*SHARED_IDENTITY, "scope", "route_id", "strategy_id",
                           "parent_strategy_id", "config_visibility"))


def attach_feedback(routes, feedback):
    """Join exact strategy keys; preserve every original value and list order."""
    index = {}
    for row in routes:
        if row.scope == "route":
            if row.strategy_key in index:
                raise ValueError(f"Duplicate feedback route: {row.strategy_key}")
            index[row.strategy_key] = row
    payloads = {}
    for order, item in enumerate(feedback):
        key = item["strategy_key"]
        row = index.get(key)
        if row is None or key in payloads:
            raise ValueError(f"Feedback requires one exact route: {key}")
        if any(item[name] != getattr(row, name) for name in SHARED_IDENTITY):
            raise ValueError(f"Feedback route identity differs: {key}")
        payloads[key] = {"selection_order": order, **{
            name: deepcopy(value) for name, value in item.items() if name not in SHARED_IDENTITY}}
    return [replace(row, feedback=payloads[row.strategy_key])
            if row.scope == "route" and row.strategy_key in payloads else row for row in routes]


def feedback_rows(rows):
    """Rows carrying selected feedback, in its original selection order."""
    return sorted((row for row in rows if isinstance(row.get("feedback"), dict)),
                  key=lambda row: row["feedback"]["selection_order"])


def value_rows(rows):
    """A feedback-only projection contains identity, never value measurements."""
    return [row for row in rows if "feedback" not in row or
            any(key not in IDENTITY_KEYS and key != "feedback" for key in row)]


def project_rows(values, feedback):
    """Union of already-selected views, with shared identity once per source row.

    Membership uses the source objects, not shortened/display IDs. Thus neither
    a duplicate label nor a later snapshot can substitute for a selected row.
    """
    selected = {id(row) for row in feedback}
    seen = set()
    out = []
    for row in values:
        item = {key: deepcopy(value) for key, value in row.items() if key != "feedback"}
        if id(row) in selected:
            item["feedback"] = deepcopy(row["feedback"])
        out.append(item)
        seen.add(id(row))
    for row in feedback:
        if id(row) not in seen:
            out.append({key: deepcopy(value) for key, value in row.items()
                        if key in IDENTITY_KEYS or key == "feedback"})
            seen.add(id(row))
    return out


def bounded_routes(rows, limit=16):
    """Bound the value and feedback selections independently (the last ``limit`` rows of each)."""
    values = value_rows(rows)
    feedback = feedback_rows(rows)
    selected_values = values[-limit:] if limit else []
    selected_feedback = feedback[-limit:] if limit else []
    shown = project_rows(selected_values, selected_feedback)
    return {"items": shown, "shown": len(shown), "total": len(rows),
            "value_shown": len(selected_values), "feedback_shown": len(selected_feedback),
            "feedback_total": len(feedback)}
