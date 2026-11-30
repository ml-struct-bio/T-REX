"""Fixtures and helpers that ``test_context_blocks.py`` shares with other test modules."""

import json
from trex.tests.fixtures import prompt_growth as growth


def _body(role, *, n_rows=200, n_decisions=12, n_cards=10, budget_kb=None):
    from trex import campaign_contract, planner, supervisor
    context = growth.build_context(n_rows=n_rows, n_decisions=n_decisions, n_cards=n_cards)
    if budget_kb is not None:
        from trex.identity import digest
        context["context_budget_kb"] = budget_kb
        context["context_sha256"] = digest({k: v for k, v in context.items() if k != "context_sha256"})
    evidence = growth.evidence(context)
    if role == "planner":
        body = json.loads(planner.build_user_prompt(evidence, growth.active_cards(n_cards), []))
    else:
        hypotheses, candidates = growth.supervisor_inputs(context, families_per_card=2)
        body = json.loads(supervisor.build_user_prompt(evidence, hypotheses, candidates))
    return body, campaign_contract.system_prompt(role)
