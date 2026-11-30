"""Typed, hash-bound allocation choice; scientific priors do not set policy."""
from __future__ import annotations
from copy import deepcopy
from .prompt_resources import text as _prompt_text
from .campaign.goals import (  # noqa: F401 - re-exported; the goal helpers live in a prompt-free module
    PROFILE, _allocation_goal, allocation, configured, diagnostic_groups, execution_scope, goal_tools,
    normalize_secondary_goals, secondary_goals, validate_diagnostic_groups,
)


def goal_for_prompt(goal):
    """A private goal view; original source identities and metadata stay bound."""
    result = deepcopy(goal)
    if isinstance(result, dict) and "secondary_goals" in result:
        result["secondary_goals"] = normalize_secondary_goals(result["secondary_goals"])
    return result


def selected_goal_features(context=None, *, target_id=None):
    """Derive optional context from authored goals and tool/diagnostic bindings.

    This is a transient view, never a new stored flag or a goal-text classifier.
    """
    from .target_context import active_context
    context = context or {}
    active = active_context(target_id)
    data = active[0] if active else {}
    goal = context.get("goal")
    goals = (goal.get("secondary_goals") if isinstance(goal, dict) else secondary_goals(data)) or []
    if not goals:
        return set()
    tools = goal_tools(goals)
    methods = context.get("methods") or context.get("capabilities") or {}
    selected = set()
    proton = "proton_pottsmpnn_redesign"
    if (proton in methods and (tools is None or proton in tools)) or proton in (tools or ()):
        selected.update(("proton", "ph"))
    groups = diagnostic_groups(data)
    if groups:
        selected.add("target_diagnostics")
    if "ph_geometry" in groups:
        selected.add("ph")
    if "mouse_conservation" in groups:
        selected.add("mouse")
    feature_by_kind = {"mouse_refold": "mouse", "energy_decomposition": "ph"}
    observations = context.get("observation_protocols") or {}
    selected.update(feature_by_kind[p["kind"]] for pid, p in observations.items()
                    if isinstance(p, dict) and p.get("kind") in feature_by_kind
                    and (tools is None or pid in tools))
    if tools:
        from .observations import protocols
        selected.update(feature_by_kind[protocols.spec(tool)["kind"]] for tool in tools
                        if tool in protocols.registered() and protocols.spec(tool).get("kind") in feature_by_kind)
    return selected


def target_frame_goal():
    """Use the bound authored goals, or the common SU-only default when none exist."""
    from .target_context import active_context
    active = active_context()
    if active is not None:
        data = deepcopy(active[0])
        objectives = data.setdefault("objectives", {})
        if not isinstance(objectives, dict):
            raise ValueError("Target objectives must be an object")
        allocation(data)  # Keep the existing typed allocation validation authoritative.
        objectives.setdefault("secondary_goals", [])
        return _allocation_goal(data, active[1])
    return _allocation_goal({"objectives": {"secondary_goals": []}})


def prompt():
    """One generic objective; optional instructions follow explicit context bindings."""
    return _prompt_text('objective.common') + _prompt_text('objective.declared_endpoints')
