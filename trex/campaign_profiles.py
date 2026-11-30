"""Named target-specific contracts; these names never confer qualification."""
import os

STRUCTURAL_GOAL_PROFILE = "structural_campaign"
STRUCTURAL_BINDER_PROFILE = "canonical_af2_binder_aligned"
SIMPLE_CONTROLLER_FAMILIES = (
    "complexa_beam", "complexa_best_of_n", "complexa_fk_steering", "complexa_mcts",
    "bindcraft2", "rfd4_proteina", "pxdesign", "esmfold2_design",
    "proteinmpnn_redesign", "structure_refilter")
BINDER_ALIGNED_PROFILES = frozenset({STRUCTURAL_BINDER_PROFILE})
CANONICAL_OBSERVATION_PROFILES = frozenset({"canonical_af2_target_aligned", STRUCTURAL_BINDER_PROFILE})
GOAL_PROFILES = frozenset({"target_frame_campaign", STRUCTURAL_GOAL_PROFILE})
LEGACY_GOAL_PROFILE_REMOVED = "campaign_goal_profile legacy is not supported; use structural_campaign"


_UNSET = object()


def modern_reasoning(profile=_UNSET):
    """Shared current reasoning contracts; target biology is deliberately excluded."""
    return (goal_profile() if profile is _UNSET else (profile)) in {STRUCTURAL_GOAL_PROFILE}
#: Generator families whose finals start a de novo lineage (no parent result).
CAMPAIGN_DE_NOVO_GENERATORS = frozenset({
    "complexa_beam", "complexa_best_of_n", "complexa_fk_steering", "complexa_mcts",
    "bindcraft2", "rfdiffusion3", "pxdesign", "esmfold2_design", "rfd4_proteina"})


def goal_profile():
    value = (os.environ.get("TREX_CAMPAIGN_GOAL_PROFILE", STRUCTURAL_GOAL_PROFILE))
    if value == "legacy":
        raise ValueError(LEGACY_GOAL_PROFILE_REMOVED)
    if value not in GOAL_PROFILES:
        raise ValueError("Unknown campaign goal profile")
    return value


def observation_for_goal(value, observation_profile=None):
    """Resolve the explicitly versioned evaluator (observation profile) of a goal profile.

    Config validation passes its profile explicitly; runtime uses the prepared env.
    Without an allowed opt-in, each goal profile maps to its default evaluator.
    """
    default = {"target_frame_campaign": "canonical_af2_target_aligned",
               STRUCTURAL_GOAL_PROFILE: STRUCTURAL_BINDER_PROFILE}[value]
    allowed = {default}
    if observation_profile is not None:
        if observation_profile not in allowed:
            raise ValueError("Campaign and observation target profiles differ")
        return observation_profile
    selected = (os.environ.get("TREX_CANONICAL_OBSERVATION_PROFILE"))
    return selected if selected in allowed else default


def implemented_rmsd_definition(profile):
    """Identity of the existing evaluator branch, not an editable algorithm label."""
    if profile not in CANONICAL_OBSERVATION_PROFILES:
        raise ValueError("Unknown canonical observation profile")
    if profile in BINDER_ALIGNED_PROFILES:
        return "binder_cofold_self_aligned_CA_RMSD_A"
    return "target_aligned_binder_CA_RMSD_A"


def rmsd_definition(profile):
    """Strict scRMSD axis definition per canonical observation profile.

    ``canonical_af2_target_aligned`` uses the binder Ca RMSD after superposing the target;
    the binder-cofold self-aligned fit is a diagnostic only there.
    ``canonical_af2_binder_aligned`` instead uses binder-only cofold alignment.
    """
    if profile not in CANONICAL_OBSERVATION_PROFILES:
        raise ValueError("Unknown canonical observation profile")
    from .evaluation_policy import baseline
    return dict(baseline().rmsd_definitions)[profile]
