"""Fixtures and helpers that ``test_supervisor_duplicate_priority.py`` shares with other test modules."""
from __future__ import annotations

from trex.schemas import ActionCandidate
from unittest.mock import MagicMock
from trex.schemas import ActionCandidate, HypothesisCard


def _dec(cid: str, mode: str, rank: int=1):
    return {'candidate_id':cid,'mode':mode,'global_rank':rank,'evidence_refs':['e1'],
            'reasoning_trace':'The measured evidence motivates this next experiment and its expected discriminating observation.'}


def _fake_response(text: str, usage_in: int=10, usage_out: int=20):
    r = MagicMock()
    r.text = text
    r.usage = {'prompt_tokens': usage_in, 'completion_tokens': usage_out}
    r.tool_calls = []
    r.stop_reason = 'end_turn'
    return r


def _hyp_and_cand(cid: str, fam: str='complexa_beam'):
    h = HypothesisCard(hypothesis_id=f'h_{cid}', tick_created=0, evidence_refs=['e1'], description='claim', proposals=[{'method_family': family, 'config_delta': {}.get(family, {})} for family in [fam]])
    a = ActionCandidate(candidate_id=cid, parent_result_id=None, method_family=fam, config_delta={}, hypothesis_refs=[])
    return (h, a)
