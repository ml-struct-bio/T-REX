"""Campaign-visible model critics, never implicit held-out or gradient evidence."""
from __future__ import annotations

CONTRACT = "trex.campaign-critic.v1"
USAGES = ("evaluation_only", "outer_loop_selection")


def critic_policy(launch):
    protocol = launch["protocol"]
    contract = protocol.get("critic_contract")
    if contract is None:
        return None  # A protocol without a critic contract has no critic policy.
    if contract != CONTRACT:
        raise ValueError("Unknown critic contract")
    parameters = protocol.get("search_parameters", {})
    if launch.get("search_parameters", {}) != parameters:
        raise ValueError("Critic parameters differ from the hashed protocol")
    usage = parameters.get("critic_usage", "evaluation_only")
    if usage not in USAGES:
        raise ValueError("Unsupported critic usage; direct gradient guidance is not implemented")
    return {"schema": CONTRACT, "usage": usage,
            "scope": "campaign_outer_loop", "visible_to_planner": True,
            "held_out_evaluation": False, "differentiated_through": False,
            "numeric_reward_added": False, "canonical_SU_unchanged": True}
