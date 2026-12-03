"""Presentation choices named by behavior, independent of scientific/execution profiles.

Each authored behavior has one current spelling. Research presentation choices
remain independently selectable. Records always carry full typed references
(``reference_profile: full_refs``).
"""

LEGACY = "legacy"
COMPACT = "compact"
SHARED_EVIDENCE = "shared_evidence"
GOAL_CONTEXT = "goal_context"
SUPERVISOR_EXPLANATION = "supervisor_explanation"
EXPLICIT_EXPLANATION = "explicit_explanation"
ADVISORY_ASSESSMENT = "advisory"
FULL_REFS = "full_refs"
GOAL_RETURNS_TABLE = "goal_returns_table"

def _name(value):
    return value if isinstance(value, str) else None


def context_profile_name(value):
    return _name(value)


def output_profile_name(value):
    return _name(value)


def assessment_profile_name(value):
    return _name(value)


def reference_profile_name(value):
    return _name(value)


def goal_table_name(value):
    return _name(value)


# A preset expands once into the four independent presentation fields.
PRESENTATION_FIELDS = ("context_profile", "output_profile", "reference_profile",
                       "assessment_profile")
PRESETS = {
    "core": (SHARED_EVIDENCE, EXPLICIT_EXPLANATION, FULL_REFS, LEGACY),
    "goals": (GOAL_CONTEXT, EXPLICIT_EXPLANATION, FULL_REFS, LEGACY),
    # Full-context baseline remains a real presentation choice.
    "legacy": (LEGACY, LEGACY, FULL_REFS, LEGACY),
}


def resolve_preset(value):
    """One authored source; explicit research variants use individual fields."""
    name = value.get("context_preset")
    if name is None:
        return dict(value)
    if not isinstance(name, str) or name not in PRESETS:
        raise ValueError("Unknown execution.context_preset")
    if set(value) & set(PRESENTATION_FIELDS):
        raise ValueError("context_preset cannot be combined with individual presentation fields")
    return {**value, **dict(zip(PRESENTATION_FIELDS, PRESETS[name]))}


def preset_record(execution):
    """Resolved identity, not a claim of provider/production qualification."""
    from .identity import digest
    values = {k: getattr(execution, k) for k in PRESENTATION_FIELDS}
    name = execution.context_preset
    if name is not None and values != dict(zip(PRESENTATION_FIELDS, PRESETS[name])):
        raise ValueError("Resolved fields no longer match the authored context_preset")
    return {"authored_preset": name, "kind": "preset" if name is not None else "custom",
            "resolved": values, "resolved_sha256": digest(values)}


def configured_profile(config):
    value = (config.get("campaign") or {}).get("context_profile", LEGACY)
    if context_profile_name(value) not in {LEGACY, COMPACT, SHARED_EVIDENCE, GOAL_CONTEXT}:
        raise ValueError(f"Unknown campaign.context_profile: {value!r}")
    return value


def efficient(context):
    return context_profile_name(context.get("context_efficiency_profile")) in {COMPACT, SHARED_EVIDENCE, GOAL_CONTEXT}


def uses_evidence_links(context):
    """Preserve dependency, discovery and exact-sharing contracts."""
    return context_profile_name(context.get("context_efficiency_profile")) in {SHARED_EVIDENCE, GOAL_CONTEXT}


def uses_goal_context(context):
    return context_profile_name(context.get("context_efficiency_profile")) == GOAL_CONTEXT


def uses_supervisor_explanation(value):
    return output_profile_name(value) in {SUPERVISOR_EXPLANATION, EXPLICIT_EXPLANATION}


def uses_explicit_explanation(value):
    return output_profile_name(value) == EXPLICIT_EXPLANATION


def configured_output_profile(config):
    value = (config.get("campaign") or {}).get("output_profile", LEGACY)
    if output_profile_name(value) not in {LEGACY, SUPERVISOR_EXPLANATION, EXPLICIT_EXPLANATION}:
        raise ValueError(f"Unknown campaign.output_profile: {value!r}")
    return value


def configured_reference_profile(config):
    """``full_refs`` is the only reference profile; the key stays accepted for existing files."""
    value = (config.get("campaign") or {}).get("reference_profile", FULL_REFS)
    if reference_profile_name(value) != FULL_REFS:
        raise ValueError(f"campaign.reference_profile {value!r} is not available; use {FULL_REFS!r} or omit the key")
    return value


def required_memory(item, kind):
    if kind == "question":
        return item.get("retention_reason") == "pending_execution"
    return bool(set(item.get("retention_reasons", [])) & {
        "unresolved_episode", "latest_route_operational_failure"})


def retain_memory(items, keep, kind, *, stub=None):
    """Keep all mandatory members in their current form, cap only optional ones."""
    room = max(0, keep - sum(required_memory(item, kind) for item in items))
    retained = []
    for item in items:
        if required_memory(item, kind):
            retained.append(item)
        elif room:
            retained.append(stub(item) if stub else item)
            room -= 1
    return retained
