"""Fixtures and helpers that ``test_llm_role_call_boundaries.py`` shares with other test modules."""

import copy
import json
from trex.tests.fixtures.output_compaction import compact_output
from trex.tests.fixtures.output_contract_v2 import profile
from trex.tests.fixtures import prompt_growth as growth


def _trace_v2_supervisor_inputs(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.delenv('TREX_CROSS_CAMPAIGN_MEMORY', raising=False)
    context = growth.build_context(n_rows=100, n_decisions=8, n_failing=0, n_open=1, n_cards=2, n_groups=0, n_plans=0, n_admitted=0)
    evidence = profile(growth.evidence(context))
    (hypotheses, candidates) = growth.supervisor_inputs(context, families_per_card=1)
    return (evidence, hypotheses, candidates)


def _with_usage(obj, **usage):
    from trex.llm.base import LLMResponse
    return LLMResponse(text=json.dumps(obj), usage={'resolved_model_status': 'verified', **usage})


def _bad_and_good(candidates):
    good = compact_output(candidates[0].candidate_id)
    bad = copy.deepcopy(good)
    bad['candidate_decisions'][0]['candidate_id'] = candidates[0].candidate_id + 'x'
    return (bad, good)
