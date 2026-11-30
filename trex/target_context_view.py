"""One lossless target view for decision inputs; never an execution configuration.

The physical target profile and actual TargetConstraint remain independently frozen
at their existing owners. This module only combines their displayed facts.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json

from .identity import digest

STANDARD_MEANING = "Actual frozen generator conditioning. A historical target_id label is not a hotspot identifier."


def _same(left, right):
    """Compare JSON values without Python's bool/int/float equality coercions."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return type(left) is type(right) and left == right


def _merge(target, source, owner):
    for name, value in source.items():
        key = "chain_ids" if name == "target_chains" else name
        if key in target and not _same(target[key], value):
            raise ValueError(f"Conflicting target field {key!r} in {owner}")
        target[key] = deepcopy(value)


def canonical_target(profile, conditioning=None):
    """Return a private flat target preserving actual conditioning and identity.

    ``chain_ids`` is the single displayed chain field. Constraint hashes bind the
    ORIGINAL constraint dictionary, before display aliases or physical fields are
    merged. Missing historical conditioning stays unavailable; no hotspot, surface
    or scientific default is reconstructed. The caller owns profile selection.
    """
    if profile is None:
        profile = {}
    if not isinstance(profile, dict):
        raise ValueError("Target profile must be a mapping")
    if conditioning is not None and not isinstance(conditioning, dict):
        raise ValueError("Generation conditioning must be a mapping or absent")
    result = {}
    _merge(result, profile, "physical profile")
    # A second rendering consumes the already unified wire view, not another
    # constraint source. Hashing the merged fields would change the bound object.
    if not conditioning and result.get("conditioning_status") in ("recorded", "unavailable"):
        return result
    conditioning = conditioning or {}
    constraint = conditioning.get("target_constraint")
    if constraint is not None and not isinstance(constraint, dict):
        raise ValueError("generation_conditioning.target_constraint must be a mapping or absent")
    constraint_hash = None
    if constraint is not None:
        constraint_hash = digest(constraint)
        if ("target_constraint_sha256" in conditioning
                and not _same(conditioning["target_constraint_sha256"], constraint_hash)):
            raise ValueError("target_constraint_sha256 differs from the original target_constraint")
        _merge(result, constraint, "actual target constraint")
    metadata = {}
    for key, value in conditioning.items():
        if key == "target_constraint" or (key == "meaning" and value == STANDARD_MEANING):
            continue
        name = "conditioning_meaning" if key == "meaning" else key
        _merge(metadata, {name: value}, "conditioning metadata")
    _merge(result, metadata, "conditioning metadata")
    if constraint_hash is not None:
        _merge(result, {"target_constraint_sha256": constraint_hash}, "original constraint digest")
    _merge(result, {"conditioning_status": "recorded" if constraint is not None else "unavailable"},
           "conditioning availability")
    return result


def normalize_context(context):
    """Return a private context with one target owner and no conditioning sibling."""
    if not isinstance(context, dict):
        raise ValueError("Task context must be a mapping")
    return normalize_owned_context(deepcopy(context))


def normalize_owned_context(result):
    """Normalize a privately owned context dictionary in place."""
    if "target" in result or "generation_conditioning" in result:
        conditioning = result.pop("generation_conditioning", None)
        result["target"] = canonical_target(result.get("target"), conditioning)
    cards = result.get("method_cards")
    for card in cards if isinstance(cards, list) else ():
        if not isinstance(card, dict) or not isinstance(card.get("inputs"), str):
            continue
        inputs = card["inputs"].replace("generation_conditioning.target_constraint", "task_context.target")
        if inputs == card["inputs"]:
            continue
        if "source_card_sha256" not in card and "card_sha256" in card:
            card["source_card_sha256"] = card["card_sha256"]
        card["inputs"] = inputs
        # Match MethodCard's displayed-content digest, keeping its frozen source
        # card and the enclosing method_cards_sha256 separate from this view.
        content = {k: v for k, v in card.items() if k != "card_sha256"}
        card["card_sha256"] = hashlib.sha256(json.dumps(
            content, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    # A merged method entry carries its description source hash, not a digest of
    # the combined live execution contract. Rewrite only the displayed input path.
    methods = result.get("methods")
    for entry in methods.values() if isinstance(methods, dict) else ():
        if isinstance(entry, dict) and isinstance(entry.get("inputs"), str):
            entry["inputs"] = entry["inputs"].replace(
                "generation_conditioning.target_constraint", "task_context.target")
    return result
