"""Which campaign goal profiles carry the shared planning decision rules.

Kept out of ``campaign_profiles`` because that module is part of the AF2 evaluator
runner source set: a validator/controller switch must not change the evaluator profile.
"""
from __future__ import annotations

from .campaign_profiles import goal_profile, STRUCTURAL_GOAL_PROFILE

#: The decision rules apply to structural_campaign (the default).
#: target_frame_campaign keeps its own validator/controller behaviour.
A5X_DECISION_RULE_PROFILES = frozenset({STRUCTURAL_GOAL_PROFILE})


def a5x_decision_rules() -> bool:
    """True when the shared decision rules are in force (current goal profile)."""
    return goal_profile() in A5X_DECISION_RULE_PROFILES
