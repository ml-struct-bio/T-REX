"""Exact metadata-wording substitutions between pinned prompt snapshots and current prompts.

These are test expectations only. Biological instructions, numerical contracts,
method settings and pinned specification digest constants are not substituted.
"""
METHOD_WORDING_CHANGES = (
    ("Method cards describe mechanisms and limitations; they are not performance evidence.",
     "Method descriptions explain mechanisms; they are not performance evidence."),
    ("Use only the current capability manifest to decide which actions are executable.",
     "Use the current task_context.methods entries to decide which methods are executable."),
    ("from the current capability.", "from the current method entry."),
    ("Use shared method cards and CURRENT capabilities. Only methods marked executable can execute.",
     "Use task_context.methods for method behavior and current settings. Only methods marked executable can execute."),
    ("in the current capability. Keep operator, evaluation, resource and preservation",
     "in the current method entry. Keep operator, evaluation, resource and preservation"),
    ("listed in that capability's omitted_parameter_defaults",
     "listed in that method's omitted_parameter_defaults"),
    ("state labels summarize evidence, method cards describe",
     "state labels summarize evidence, method descriptions explain"),
    ("mechanisms and limitations (not performance)", "mechanisms (not performance)"),
    ("task_context.capabilities (methods, native domains)",
     "task_context.methods (methods, native domains)"),
    ("The current capability manifest\n", "The current task_context.methods\n"),
    ("determines what can execute; describe unsupported ideas as proposals in description.",
     "entries determine what can execute; describe unsupported ideas as proposals in description."),
    ("when those parameters are in the current capability.",
     "when those parameters are in the current method entry."),
)


def approved_method_wording(text, *, reverse=False):
    """Apply only the explicitly enumerated prose changes, without fuzzy matches."""
    for old, new in METHOD_WORDING_CHANGES:
        text = text.replace(new, old) if reverse else text.replace(old, new)
    return text
