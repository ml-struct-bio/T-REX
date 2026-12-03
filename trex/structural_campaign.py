"""Target-independent presentation of the existing structural campaign contract.

Target facts come from the frozen target context. Optional goals are declarations;
the capability/observation manifests, not this module, authorize their tools.
"""
from .prompt_resources import text as _prompt_text
from .campaign_profiles import (STRUCTURAL_BINDER_PROFILE, STRUCTURAL_GOAL_PROFILE, complexa_inline_profile,
                                rmsd_definition, structural_observation_profile)
from .success_criteria import STRICT_SUCCESS
from string import Template


def method_context():
    """Load independently authored mechanisms; runtime support stays in the registry."""
    from .methods.cards import context
    from .backend_extensions import get_backend_adapter
    body = context('structural')
    if get_backend_adapter('arcrefine') is not None:
        from .arcrefine_adapter import method_card
        body['cards'].append(method_card())
    return body


def specification(policy=None):
    from .evaluation_policy import thresholds
    strict = thresholds(policy.values if policy else None)
    from .campaign_objective import configured
    goal = configured()
    if goal is None:
        raise ValueError("Structural campaign requires an explicit hash-bound SU allocation and target context")
    if 'secondary_goals' not in goal:
        raise ValueError('Structural campaign requires explicit secondary_goals (empty means SU-only)')
    profile = structural_observation_profile(policy)
    return {"campaign_goal": goal,
            "method_context": method_context(),
            "success_hierarchy": {
                "profile": STRUCTURAL_GOAL_PROFILE,
                "default_structural_success": ("canonical_primary_L_strict_or_complexa_inline_strict"
                                               if complexa_inline_profile(profile) else "canonical_primary_L_strict"),
                "observation_profile": profile,
                "strict_thresholds": {axis: {"threshold": value, "direction": direction,
                    "boundary": "exclusive" if axis == "binder_scRMSD" else "inclusive"}
                    for axis, (value, direction) in strict.items()},
                "rmsd_definition": rmsd_definition(profile),
                "strict_required_before_any_other_campaign_work": False,
                "beyond_threshold_structural_bonus": False,
                "experimental_success": "requires actual assay observations"}}


def role_prompt(role, tranche_size, policy=None, *, campaign_context=None):
    from . import campaign_contract as shared
    from .campaign_objective import prompt
    from .decision_context import LIMITS
    from .llm.context_packing import LOOKUP_RESERVE_BYTES
    intro = {
        "planner": _prompt_text('structural.intro.planner'),
        "supervisor": _prompt_text('structural.intro.supervisor')}[role]
    from .evaluation_policy import thresholds
    strict = thresholds(policy.values if policy else None)
    p, ip, r = (strict[axis][0] for axis in ("pLDDT", "iPAE", "binder_scRMSD"))
    from .evaluation_policy import is_default
    custom = not is_default(policy)
    supervisor_tail = ((campaign_context or {}).get("evaluation_state") or {}).get("evaluation_tail_policy") == "supervisor"
    tail_rule = _prompt_text('structural.tail.supervisor' if supervisor_tail else 'structural.tail.automatic')
    profile = structural_observation_profile(policy)
    facts_block = 'structural.facts' if profile == STRUCTURAL_BINDER_PROFILE else 'structural.facts.canonical_af2_structural'
    facts = Template(_prompt_text(facts_block)).substitute(STRUCTURAL_BINDER_PROFILE=(STRUCTURAL_BINDER_PROFILE),
        STRUCTURAL_PROFILE=profile,
        p=format(p, '.17g' if custom else 'g'), ip=format(ip, '.17g' if custom else '.12g'),
        r=format(r, '.17g' if custom else 'g'), tranche_size=tranche_size, tail_rule=tail_rule)
    lookup = shared.REFS_AND_LOOKUP_TEMPLATE.substitute(
        rows=LIMITS["max_expanded_bytes"], lookup=LOOKUP_RESERVE_BYTES)
    output = (shared.planner_output_section(profile)
              if role == "planner" else shared.SUPERVISOR_OUTPUT)
    # The evidence presentation contract (principles 5/7/8), without a
    # species-specific confidence/pose statement or an added rule.
    presentation = _prompt_text('evidence.labels') + _prompt_text('evidence.presentation')
    decisions = shared.decision_guidance(campaign_goal=True)
    # The refs block below carries the citation syntax (no second copy), and this
    # campaign states a campaign goal (``campaign_goal=True``). The allocation sentence is
    # the Supervisor's.
    addendum = shared.campaign_addendum()
    if not supervisor_tail:
        addendum = shared.full_launch_addendum(addendum)
    if role == "planner":
        addendum = shared.planner_addendum(addendum)
    return (intro + "\n" + prompt() + facts + shared.EVIDENCE_RULES_HEAD + shared.EVIDENCE_RULES_TAIL + shared.diagnostic_guidance(campaign_context)
            + addendum + presentation + decisions + lookup + output)
