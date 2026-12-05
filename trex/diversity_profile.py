"""Explicit structural-diversity feedback with one primary clustering threshold.

``legacy``         the default when no profile is set; ``active_profile`` resolves it to
                   ``tm_score_0_6``. It has no auxiliary fine-diversity channel.
``tm_score_0_6``   single-threshold feedback at Foldseek TM 0.6: SU, collapse/duplicate detection, the near-miss pool and structural
                   roots all at 0.6; the optional TM0.8 fine split is off. Used by target-frame
                   and every campaign run that does not name another profile.
``su_tm08_v1``     the same single-threshold feedback at Foldseek TM 0.8 for every pool (SU, collapse/duplicate, near-miss pool, structural roots; fine
                   split off). No current campaign uses it; it remains a selectable profile.

A running controller sets ``configured_su_tm`` to the run's ``policy.foldseek_su_tm_score``; that value
then replaces the profile's TM for every pool (SU, near-miss pool, structural roots and the prompt label).
The collapse/duplicate pool clusters at ``policy.foldseek_collapse_tm_score``, which defaults to the SU TM.
"""
import os

LEGACY = "legacy"
TM06_ONLY = "tm_score_0_6"
SU_TM08 = "su_tm08_v1"
PROFILES = (LEGACY, TM06_ONLY, SU_TM08)
#: Single-threshold profiles: one Foldseek TM per feedback pool, no auxiliary fine split.
PROFILE_THRESHOLDS = {
    TM06_ONLY: {"su": 0.6, "collapse": 0.6, "near_miss_pool": 0.6, "structural_root": 0.6},
    SU_TM08: {"su": 0.8, "collapse": 0.8, "near_miss_pool": 0.8, "structural_root": 0.8},
}
#: Normative false metadata: neither primary profile has an auxiliary fine-split pass.
FINE_SPLIT = {TM06_ONLY: False, SU_TM08: False}
#: The run's configured SU TM (set by the controller at start); None keeps the profile's values.
configured_su_tm: float | None = None


def active_profile() -> str:
    """The configured profile; a run without an explicit one uses ``tm_score_0_6``."""
    value = (os.environ.get("TREX_STRUCTURAL_DIVERSITY_PROFILE", LEGACY))
    if value not in PROFILES:
        raise ValueError("Unknown structural diversity profile")
    if value == LEGACY:
        from .campaign_profiles import goal_profile
        goal_profile()  # profile validation: raises on an unsupported value
        return TM06_ONLY
    return value


def single_threshold() -> bool:
    """True under a single-threshold profile (``tm_score_0_6``, or the unused ``su_tm08_v1``)."""
    return active_profile() in PROFILE_THRESHOLDS


# Compatibility name: callers read it as "the single-threshold feedback is active".
tm06_only = single_threshold


def thresholds(profile: str | None = None) -> dict:
    """Foldseek TM per feedback pool of a single-threshold profile (``{}`` for ``legacy``);
    the configured SU TM, when set, for every pool."""
    values = dict(PROFILE_THRESHOLDS.get(active_profile() if profile is None else profile, {}))
    return dict.fromkeys(values, configured_su_tm) if values and configured_su_tm is not None else values


def su_tm_threshold(profile: str | None = None) -> float | None:
    """The SU (strict clustering) TM of a single-threshold profile, else None (no claimed value)."""
    return thresholds(profile).get("su")


def tm_label(value) -> str:
    """``TM0.6`` / ``TM0.8`` for prompt text."""
    return f"TM{float(value):g}"
