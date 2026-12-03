"""Exact tables for goal-relevant returns, not another evidence/memory authority.

Applied after ordinary selection/packing. Values and omitted/missing distinctions
are preserved; the validation projection reconstructs only transmitted values.
No archive reads, scientific labels, arithmetic, action policy or row selection.
"""
from copy import deepcopy
import json

from .context_profiles import GOAL_RETURNS_TABLE, goal_table_name, uses_goal_context

PROFILE = GOAL_RETURNS_TABLE
ORDER = ("scope", "action_family", "family", "operator_id", "config_delta",
         "completed_evidence_status", "marginal_status", "new_su", "strict_count",
         "record_recent_new_su", "record_recent_route_gpu_h", "route_gpu_h", "generator_gpu_h",
         "canonical_refilter_gpu_h", "execution_exact_route_launches",
         "execution_family_launches", "detail_ref", "root_ref", "total", "recent")
LEGEND = ("Exact tables: each row = common + columns zipped with rows[i] + extras[i]. "
          "Missing keys remain missing; null is unknown, not zero. keys restores map keys; "
          "windows uses keys total/recent by the same rule. Cite the original item paths. "
          "Total includes middle history; recent has its stated window and pending coverage. "
          "Low recent SU is not a method ban. Root lineage is not a strict Foldseek cluster; "
          "recorded process cost is not allocated worker-wall GPU-h.")


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _table(rows, *, keys=None):
    if len(rows) < 2 or any(not isinstance(row, dict) for row in rows):
        return None
    try:
        intersection = set.intersection(*(set(row) for row in rows))
        shared = {k: deepcopy(rows[0][k]) for k in sorted(intersection)
                  if all(_json(row[k]) == _json(rows[0][k]) for row in rows[1:])}
        varying = intersection - set(shared)
        columns = [k for k in ORDER if k in varying] + sorted(varying - set(ORDER))
        out = {"format": PROFILE, "common": shared, "columns": columns,
               "rows": [[deepcopy(row[k]) for k in columns] for row in rows],
               "extras": [{k: deepcopy(v) for k, v in row.items() if k not in intersection}
                          for row in rows]}
        if keys is not None:
            out["keys"] = list(keys)
        original = dict(zip(keys, rows)) if keys is not None else rows
        return out if len(_json(out)) < len(_json(original)) else None
    except (TypeError, ValueError):
        return None  # non-JSON/nonfinite input remains untouched for existing validation


def _expand(table):
    if not isinstance(table, dict) or goal_table_name(table.get("format")) != PROFILE:
        return table
    columns, rows, extras = table["columns"], table["rows"], table["extras"]
    if len(rows) != len(extras) or any(len(row) != len(columns) for row in rows):
        raise ValueError("Malformed goal table")
    out = [{**deepcopy(table["common"]), **dict(zip(columns, deepcopy(row))), **deepcopy(extra)}
           for row, extra in zip(rows, extras)]
    keys = table.get("keys")
    if keys is not None:
        if len(keys) != len(out) or len(set(keys)) != len(keys):
            raise ValueError("Malformed goal table map keys")
        return dict(zip(keys, out))
    return out


def compact(body):
    context = body.get("task_context") or {}
    if not uses_goal_context(context):
        return []
    # Aliases have their own wire-path codec. Keep that independently tested
    # representation rather than stacking two coordinate systems for references.
    if context.get("reference_profile", "full_refs") != "full_refs":
        return []
    changes = []
    routes = (body.get("evidence") or {}).get("route_values")
    if isinstance(routes, dict) and isinstance(routes.get("items"), list):
        table = _table(routes["items"])
        if table:
            routes["items"] = table
            changes.append("evidence.route_values.items")
    lineages = context.get("lineage_return_summaries")
    if isinstance(lineages, dict) and isinstance(lineages.get("items"), dict):
        items = lineages["items"]
        if goal_table_name(items.get("format")) != PROFILE:
            values = deepcopy(list(items.values()))
            window_keys = []
            for key, item in zip(items, values):
                if (isinstance(item, dict) and "windows" not in item
                        and isinstance(item.get("total"), dict) and isinstance(item.get("recent"), dict)):
                    windows = _table([item["total"], item["recent"]], keys=["total", "recent"])
                    if windows:
                        del item["total"], item["recent"]
                        item["windows"] = windows
                        window_keys.append(key)
            table = _table(values, keys=list(items))
            if table:
                table["window_keys"] = window_keys
                lineages["items"] = table
                changes.append("task_context.lineage_return_summaries.items")
    if changes:
        context["goal_table_legend"] = LEGEND
    return changes


def expand(body):
    """Expand known wire paths only. Never interpret table-looking raw dependency evidence rows."""
    context = body.get("task_context") or {}
    if not uses_goal_context(context):
        return
    routes = (body.get("evidence") or {}).get("route_values")
    if isinstance(routes, dict) and "items" in routes:
        routes["items"] = _expand(routes["items"])
    lineages = context.get("lineage_return_summaries")
    if isinstance(lineages, dict) and "items" in lineages:
        packed = isinstance(lineages["items"], dict) and goal_table_name(lineages["items"].get("format")) == PROFILE
        window_keys = lineages["items"].get("window_keys", []) if packed else []
        lineages["items"] = _expand(lineages["items"])
        for key in window_keys:
            item = lineages["items"][key]
            item.update(_expand(item.pop("windows")))
