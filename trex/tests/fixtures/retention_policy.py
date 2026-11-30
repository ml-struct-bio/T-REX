"""Fixtures and helpers that ``test_retention_policy.py`` shares with other test modules."""

import json
from trex import campaign_contract, planner, supervisor
from trex.tests.fixtures import prompt_growth as growth


PRODUCTION = dict(n_rows=3000, n_decisions=50, n_failing=15, n_open=30, n_cards=50, n_groups=12,
                  n_plans=40, n_admitted=4)


def role_body(role, scale):
    context = growth.build_context(**scale)
    evidence = growth.evidence(context)
    if role == "planner":
        body = json.loads(planner.build_user_prompt(evidence, growth.active_cards(scale["n_cards"]), []))
    else:
        hypotheses, candidates = growth.supervisor_inputs(context, families_per_card=2)
        body = json.loads(supervisor.build_user_prompt(evidence, hypotheses, candidates))
    return context, body, campaign_contract.system_prompt(role)
