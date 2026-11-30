"""Fixtures and helpers that ``test_goal_tool_availability.py`` shares with other test modules."""

import json
import yaml


def _goal(identity, tools):
    return {"id": identity, "description": "Operator-declared endpoint", "tools": tools}


def _with_goal_tools(path, goals, *, variant="target_goals"):
    goal_file = path.parent / "selected_goals.json"
    goal_file.write_text(json.dumps(goals))
    raw = yaml.safe_load(path.read_text())
    raw["variant"] = {"selected": variant,
                      "target_goals": {"secondary_goals": goal_file.name}}
    path.write_text(yaml.safe_dump(raw))
    return path
