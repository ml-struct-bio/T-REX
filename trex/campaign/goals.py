"""Prompt-free campaign goal helpers: typed allocation, secondary goals and their tool bindings.

``trex.campaign_objective`` re-exports them; keeping them here lets observation
protocols read goal tool bindings without importing prompt text.
"""
from __future__ import annotations

from copy import deepcopy

PROFILE = "su_per_worker_gpu_hour"


def secondary_goals(data):
    """Explicit optional endpoints; omission is inactive, as is an empty list.

    Order is authored priority. These records describe desired outcomes, not
    measurements or numerical rewards. Optional tool bindings request availability
    in the common pool, not automatic execution or use exclusive to that goal.
    Qualification and native input contracts still govern execution.
    """
    objectives = data.get("objectives") or {}
    if "secondary_goals" not in objectives:
        return None
    return normalize_secondary_goals(objectives["secondary_goals"])

def normalize_secondary_goals(goals):
    """Validate current goals and return a private copy of their authored text and bindings."""
    if not isinstance(goals, list):
        raise ValueError("secondary_goals must be an explicit list (empty means SU only)")
    ids = set()
    required = {"id", "description"}
    optional = {"tools", "criteria"}
    normalized = []
    for goal in goals:
        if not isinstance(goal, dict) or not required <= set(goal) or set(goal) - required - optional:
            raise ValueError("Each secondary goal needs id and description; optional tools and criteria")
        if any(not isinstance(goal[k], str) or not goal[k].strip() for k in required):
            raise ValueError("Secondary goal identity and description must be explicit")
        if goal["id"] in ids:
            raise ValueError("Secondary goal IDs must be unique")
        ids.add(goal["id"])
        if 'criteria' in goal:
            import json
            value = goal['criteria']
            if not isinstance(value, dict) or any(not isinstance(k, str) or not k.strip() for k in value):
                raise ValueError('Secondary goal criteria must be a named mapping of declared assay requirements')
            try:
                json.dumps(value, allow_nan=False)
            except (ValueError, TypeError):
                raise ValueError('Secondary goal criteria must be finite JSON values') from None
        tools = goal.get("tools", [])
        if (not isinstance(tools, list) or any(not isinstance(x, str) or not x.strip() for x in tools)
                or len(set(tools)) != len(tools)):
            raise ValueError("Goal tools must be distinct nonempty method/protocol IDs")
        normalized.append(deepcopy(goal))
    return normalized

def goal_tools(goals):
    """Union of explicit availability bindings; None leaves tool selection unspecified.

    IDs and descriptions never select a tool by substring or target name. A tool
    shared by multiple goals is available once, for any LLM-selected use within
    its existing native capability and execution contract.
    """
    secondary_goals({"objectives": {"secondary_goals": goals}})
    if not any("tools" in goal for goal in goals):
        return None
    return {(tool) for goal in goals for tool in goal.get("tools", [])}

def allocation(data):
    value = (data.get("objectives") or {}).get("allocation")
    if not isinstance(value, dict) or "profile" not in value:
        return None  # untyped allocation text stays non-authoritative
    value = {**value, "profile": (value["profile"])}
    if value != {"profile": PROFILE}:
        raise ValueError("Unsupported typed campaign allocation profile")
    return value

def configured(target_id=None):
    from ..campaign_profiles import goal_profile
    goal_profile()  # profile validation: raises on an unsupported value
    from ..target_context import active_context
    active = active_context(target_id)
    if active is None or allocation(active[0]) is None:
        return None
    data, sha = active
    return _allocation_goal(data, sha)

def _allocation_goal(data, sha=None):
    goals = secondary_goals(data) or []
    return {"profile": PROFILE, **({"source_sha256": sha} if sha is not None else {}),
            "primary": "canonical strict unique structures per live worker-wall GPU-hour",
            "denominator": "allocated_worker_gpu_h_total",
            "secondary_goals": goals,
            **({'assay_conditions': data['objectives']['assay_conditions']}
               if 'assay_conditions' in data['objectives'] else {}),
            "experimental_endpoints": "unmeasured", "beyond_threshold_bonus": False,
            "SU_role": "primary computational allocation objective; no biological success claim"}


def validate_diagnostic_groups(groups):
    """Validate the existing diagnostic implementations without selecting methods."""
    if (not isinstance(groups, list)
            or any(not isinstance(group, str) or group not in ("ph_geometry", "mouse_conservation") for group in groups)
            or len(set(groups)) != len(groups)):
        raise ValueError("Unknown or duplicate diagnostic group; a new measurement needs an implementation")
    return list(groups)

def diagnostic_groups(data):
    """Select explicitly authored optional diagnostics only for declared goals.

    Omission and SU-only select none. Goal names never infer a measurement.
    """
    diagnostics = data.get("diagnostics", {})
    if not isinstance(diagnostics, dict):
        raise ValueError("diagnostics must be an object")
    groups = set(validate_diagnostic_groups(diagnostics["enabled_groups"])) if "enabled_groups" in diagnostics else set()
    return groups if secondary_goals(data) else set()

def execution_scope(data):
    """Explicit next-main exclusions, never inferred from a method's description."""
    value = (data.get("objectives") or {}).get("execution_scope")
    if value is None:
        return None
    keys = {"post_only_methods", "post_only_observations"}
    if allocation(data) is None or not isinstance(value, dict) or set(value) != keys:
        raise ValueError("execution_scope requires typed allocation and explicit POST method/protocol lists")
    for key in keys:
        items = value[key]
        if (not isinstance(items, list) or any(not isinstance(x, str) or not x for x in items)
                or len(set(items)) != len(items)):
            raise ValueError(f"execution_scope.{key} must be distinct nonempty IDs")
    return {key: [(item) if key == "post_only_observations" else item
                  for item in value[key]] for key in sorted(keys)}
