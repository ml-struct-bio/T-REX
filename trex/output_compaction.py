"""Current output instructions and content-identity audit receipts."""
from .prompt_resources import text as _prompt_text
from copy import deepcopy
from string import Template
from .context_profiles import (SUPERVISOR_EXPLANATION, EXPLICIT_EXPLANATION,
                               output_profile_name, uses_supervisor_explanation)
from .identity import digest


def _parsed_digest(value):
    try:
        return digest(value)
    except (ValueError, TypeError):
        return None


def normalize_planner(obj):
    """Record output identity without supplying or rewriting any model fields."""
    out = deepcopy(obj)
    return out, {"profile": EXPLICIT_EXPLANATION, "raw_parsed_sha256": _parsed_digest(obj),
                 "normalized_sha256": _parsed_digest(out), "semantic_preserving_changes": [],
                 "policy_defaults_applied": []}


def explicit_trace(decision):
    trace = decision.get("reasoning_trace")
    return isinstance(trace, str) and bool(trace.strip())


def adapt_supervisor(obj, candidates, *, profile=SUPERVISOR_EXPLANATION, archive_id=None):
    """Record current output identity; validation owns all field requirements."""
    out = deepcopy(obj)
    return out, {"profile": profile, "raw_parsed_sha256": _parsed_digest(obj),
                 "adapted_sha256": _parsed_digest(out), "derived_fields": []}


def supervisor_prompt(prompt, *, profile=SUPERVISOR_EXPLANATION):
    if not uses_supervisor_explanation(profile):
        raise ValueError("Unknown compact output profile")
    return prompt + Template(_prompt_text('output.supervisor_text')).substitute(profile=output_profile_name(profile))


def planner_prompt(prompt):
    return prompt + _prompt_text('output_compaction.planner_prompt.7')
