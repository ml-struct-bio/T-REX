"""Select one whole outer response; never stitch, fill, or prefer by position."""
from copy import deepcopy
import json

from .context_blocks import LOOKUP_REQUEST_KEYS


def outer_objects(text):
    decoder = json.JSONDecoder()
    objects, end = [], 0
    text = text or ""
    while True:
        starts = [i for token in ("{", "[") if (i := text.find(token, end)) >= 0]
        if not starts:
            return objects
        start = min(starts)
        if text[start] == '[' and any(c.isalpha() for c in text[end:start]):
            close = text.find(']', start + 1)
            # Scalar bracket annotations in prose (including numeric citations)
            # are not a response array. Never skip a container holding an object
            # or another array, so nested decisions cannot escape validation.
            if close >= 0 and not any(c in '{}[]' for c in text[start + 1:close]):
                end = close + 1
                continue
        following = text[start + 1:].lstrip()
        json_like = (following.startswith(('"', '}')) if text[start] == '{' else
                     following.startswith(('"', '{', '[', ']', '-', *'0123456789', 'true', 'false', 'null')))
        if not json_like:
            # A prose annotation such as [brief] or {not JSON}; skip its entire
            # balanced span so a nested object cannot be salvaged from it.
            stack, end = [text[start]], start + 1
            while end < len(text) and stack:
                token = text[end]
                if token in '{[':
                    stack.append(token)
                elif token in '}]' and token == {'{': '}', '[': ']'}[stack[-1]]:
                    stack.pop()
                end += 1
            continue
        obj, end = decoder.raw_decode(text, start)
        if not isinstance(obj, dict):
            raise ValueError("outer_response_must_be_object")
        objects.append(obj)


def select(text, *, role, validate, restore=None):
    """A single proposal can proceed to unit-local validation. Competing whole
    proposals require exactly one complete valid object, checked on private copies.
    Lookup and decision outputs cannot be combined into one model action.
    """
    receipt = {"rule": "unique_complete_outer_response", "role": role}
    try:
        objects = outer_objects(text)
    except (ValueError, TypeError) as exc:
        return None, {**receipt, "reason": "invalid_outer_json", "detail": str(exc)}
    receipt["top_level_objects"] = len(objects)
    # An object repeated verbatim is one choice, not a competing one: keep its first copy.
    forms = [json.dumps(obj, sort_keys=True) for obj in objects]
    distinct = [i for i, form in enumerate(forms) if forms.index(form) == i]
    if len(distinct) < len(objects):
        receipt["repeated_objects"] = len(objects) - len(distinct)
    decision_keys = {"cards"} if role == "planner" else {"candidate_decisions", "actions"}
    decisions = [i for i in distinct if decision_keys.intersection(objects[i])]
    lookups = [i for i in distinct if set(LOOKUP_REQUEST_KEYS).intersection(objects[i])]
    if lookups:
        chosen = lookups[0] if len(lookups) == 1 and not decisions else None
    elif len(decisions) > 1:
        complete, checked = [], []
        for i in decisions:
            candidate = deepcopy(objects[i])
            try:
                if restore is not None:
                    candidate = restore(candidate)
                valid = validate(candidate)
                accepted = valid[0] if isinstance(valid, tuple) else valid
                checked.append({"index": i, "valid": bool(accepted),
                                "reason": valid[1] if isinstance(valid, tuple) else ""})
                if accepted:
                    complete.append(i)
            except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
                checked.append({"index": i, "valid": False, "reason": f"{type(exc).__name__}: {exc}"})
        receipt["complete_indices"] = complete
        receipt["validation_results"] = checked
        chosen = complete[0] if len(complete) == 1 else None
    else:
        chosen = decisions[0] if decisions else (distinct[0] if len(distinct) == 1 else None)
    if chosen is None:
        return None, {**receipt, "reason": "ambiguous_or_missing_complete_response"}
    return objects[chosen], {**receipt, "selected_index": chosen}


def validate_in_input(obj, payload, allowed, validate, *, source_expansions=()):
    """Apply the same lossless input-reference decoding as the final consumer.
    Checks use a private representation; the selected response/raw text is unchanged.
    No missing choices, reasons, or scientific fields are supplied here.
    """
    from ..evidence_refs import normalize_input_references
    canonical, _, invalid = normalize_input_references(
        deepcopy(obj), payload, allowed, source_expansions=source_expansions)
    return (False, f"unresolved_input_evidence_refs:{invalid[:3]}") if invalid else validate(canonical)


def selected_output(text, usage, fallback):
    if "reference_restored_output" in usage:
        return usage["reference_restored_output"]
    receipt = usage.get("output_object_selection")
    if receipt is None:
        return fallback(text)
    index = receipt.get("selected_index")
    if type(index) is not int:
        return None
    try:
        return outer_objects(text)[index]
    except (ValueError, IndexError):
        return None
