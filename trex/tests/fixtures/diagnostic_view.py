"""Fixtures and helpers that ``test_diagnostic_view.py`` shares with other test modules."""

import json
from trex import campaign_contract, planner, supervisor
from trex.context_profiles import SHARED_EVIDENCE
from trex.identity import digest
from trex.reference_transport import PROFILE as ALIASES
from trex.tests.fixtures import prompt_growth as growth


def make_body(role):
    context = growth.build_context(n_rows=100, n_decisions=8, n_failing=2, n_open=3, n_cards=8, n_groups=2, n_plans=4, n_admitted=1)
    context.update(context_efficiency_profile=SHARED_EVIDENCE, reference_profile=ALIASES)
    context['context_sha256'] = digest({k: v for (k, v) in context.items() if k != 'context_sha256'})
    evidence = growth.evidence(context)
    if role == 'planner':
        raw = planner.build_user_prompt(evidence, growth.active_cards(8), [])
    else:
        (hypotheses, candidates) = growth.supervisor_inputs(context, families_per_card=2)
        raw = supervisor.build_user_prompt(evidence, hypotheses, candidates)
    return (context, json.loads(raw), campaign_contract.system_prompt(role))
