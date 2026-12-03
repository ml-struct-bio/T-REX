"""One-hop sharing of exact question prose in the final model view.

Only text is shared: identities, observations, status, revisions and recorded
reference origins stay on their own records. This is not a memory merger.
"""
import json
import re

from .context_profiles import uses_evidence_links

PROFILE = "exact_description_text"
TEXT = "description"
LINK = "description_text_ref"
_ALIAS = re.compile(r"\bR[1-9][0-9]*\b")


def _members(value, path):
    if isinstance(value, dict):
        value, path = value.get("items"), path + ".items"
    if isinstance(value, list):
        for i, row in enumerate(value):
            if isinstance(row, dict):
                yield row, f"{path}[{i}]"


def questions(body):
    context = body.get("task_context") or {}
    yield from _members(context.get("active_question_memory"), "task_context.active_question_memory")
    for key in ("active_hypotheses", "hypotheses"):
        yield from _members(body.get(key), key)
    for episode, path in _members(context.get("decision_episode_memory"), "task_context.decision_episode_memory"):
        yield from _members(episode.get("questions"), path + ".questions")


def compact(body):
    """Mutate a final presentation only; keep the literal source for each link.

Never inspect dependency evidence rows or replace raw archive records. Call after all packing
reductions, so the source cannot subsequently be trimmed. Text with R<n>-style labels
and no recorded reference_origin is left inline.
"""
    if not uses_evidence_links(body.get("task_context") or {}):
        return []
    sources, changes = {}, []
    for row, path in questions(body):
        text = row.get(TEXT)
        if not isinstance(text, str) or not text or LINK in row:
            continue
        origin = row.get("reference_origin")
        if _ALIAS.search(text) and (not isinstance(origin, dict) or origin.get("status") == "unrecorded"):
            continue
        # Preserve missing vs null origins as well as distinct source views.
        key = (text, "reference_origin" in row, json.dumps(origin, sort_keys=True))
        source = sources.get(key)
        if source is None:
            sources[key] = "input:" + path + "." + TEXT
            continue
        # Account for the longer field name and escaped wire representation.
        original = json.dumps({TEXT: text}, ensure_ascii=True)
        shared = json.dumps({LINK: source}, ensure_ascii=True)
        if len(json.dumps(shared)) >= len(json.dumps(original)):
            continue
        del row[TEXT]
        row[LINK] = source
        changes.append({"path": path + "." + TEXT, "source": source})
    return changes
