"""Named target-specific contracts; these names never confer qualification."""
import os

STRUCTURAL_GOAL_PROFILE = "structural_campaign"
STRUCTURAL_BINDER_PROFILE = "canonical_af2_binder_aligned"
#: Structural-campaign evaluator (the default): strict binder scRMSD is the binder self-aligned
#: CA RMSD (as canonical_af2_binder_aligned and the Proteina-Complexa benchmark), one drawn
#: AF2-Multimer model per judgement, and Complexa designs judged by Complexa's own AF2 check.
STRUCTURAL_DEFAULT_PROFILE = "canonical_af2_structural"
SIMPLE_CONTROLLER_FAMILIES = (
    "bindcraft2", "rfd4_proteina", "pxdesign", "complexa_beam", "complexa_best_of_n",
    "complexa_fk_steering", "complexa_mcts", "proteinmpnn_redesign", "solublempnn_redesign",
    "structure_refilter")
BINDER_ALIGNED_PROFILES = frozenset({STRUCTURAL_BINDER_PROFILE, STRUCTURAL_DEFAULT_PROFILE})
#: Observation profiles a structural campaign may select (its default and the explicit alternative).
STRUCTURAL_PROFILES = frozenset({STRUCTURAL_BINDER_PROFILE, STRUCTURAL_DEFAULT_PROFILE})
CANONICAL_OBSERVATION_PROFILES = frozenset({"canonical_af2_target_aligned", *STRUCTURAL_PROFILES})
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
               STRUCTURAL_GOAL_PROFILE: STRUCTURAL_DEFAULT_PROFILE}[value]
    allowed = set(STRUCTURAL_PROFILES) if value == STRUCTURAL_GOAL_PROFILE else {default}
    if observation_profile is not None:
        if observation_profile not in allowed:
            raise ValueError("Campaign and observation target profiles differ")
        return observation_profile
    selected = (os.environ.get("TREX_CANONICAL_OBSERVATION_PROFILE"))
    return selected if selected in allowed else default


def unconfigured_observation_profile():
    """The observation profile of a reader without a configured profile (an archive or tool that
    records none): the goal's evaluator of archives that predate an explicit profile, which for a
    structural campaign is the binder-aligned evaluator, never the newer structural default."""
    goal = goal_profile()
    return STRUCTURAL_BINDER_PROFILE if goal == STRUCTURAL_GOAL_PROFILE else {
        "target_frame_campaign": "canonical_af2_target_aligned"}[goal]


def observation_scope_matches(wanted, campaign_profile):
    """Whether a protocol scoped to ``wanted`` runs in a campaign evaluated under ``campaign_profile``.

    Protocols scoped to the structural evaluator name it by its binder-aligned id; they
    run under every structural campaign profile (their frozen specifications are unchanged).
    """
    return (wanted is None or campaign_profile == wanted
            or (wanted == STRUCTURAL_BINDER_PROFILE and campaign_profile in STRUCTURAL_PROFILES))


def observation_axes_profile(spec_axes_profile, campaign_profile):
    """Axes of a structural advisory observation follow the campaign's structural profile."""
    if spec_axes_profile == STRUCTURAL_BINDER_PROFILE and campaign_profile in STRUCTURAL_PROFILES:
        return campaign_profile
    return spec_axes_profile


#: Evaluation source of a Complexa final judged by Complexa's own launch-pinned AF2 check.
COMPLEXA_INLINE_SOURCE = "complexa_inline"
COMPLEXA_INLINE_SCORE_SOURCE = "complexa_af2folding_canonical"


def complexa_inline_profile(profile) -> bool:
    """Whether this observation profile judges Complexa finals by Complexa's own AF2 check."""
    return profile == STRUCTURAL_DEFAULT_PROFILE


def structural_observation_profile(policy=None):
    """The structural evaluator a bound policy names; the structural default without one."""
    profile = getattr(policy, "observation_profile", policy)
    return profile if profile in STRUCTURAL_PROFILES else STRUCTURAL_DEFAULT_PROFILE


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
    ``canonical_af2_binder_aligned`` and ``canonical_af2_structural`` (structural campaigns)
    instead use binder-only cofold alignment; the target-superposed value is a diagnostic there.
    """
    if profile not in CANONICAL_OBSERVATION_PROFILES:
        raise ValueError("Unknown canonical observation profile")
    from .evaluation_policy import baseline
    return dict(baseline().rmsd_definitions)[profile]
