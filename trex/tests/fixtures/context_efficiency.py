"""Fixtures and helpers that ``test_context_efficiency.py`` shares with other test modules."""

from trex.context_profiles import COMPACT
from trex.tests.fixtures import prompt_growth as growth


def protected_context():
    ctx = growth.build_context(n_rows=100, n_decisions=40, n_failing=5, n_open=35, n_cards=40, n_groups=0, n_plans=0, n_admitted=0)
    ctx['context_efficiency_profile'] = COMPACT
    for (i, question) in enumerate(ctx['active_question_memory']):
        question['dependencies'] = [ctx['input_rows'][i]['ref']]
        question['retention_reason'] = 'pending_execution'
    return ctx
