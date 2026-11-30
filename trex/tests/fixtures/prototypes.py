"""Fixtures and helpers that ``test_prototypes.py`` shares with other test modules."""
from __future__ import annotations

from trex.schemas import ActionCandidate
from trex.candidate_comparisons import result_ref
from trex.schemas import ActionCandidate, HypothesisCard, ResultRecord


def _card(hid: str, mode: str) -> HypothesisCard:
    return HypothesisCard(hypothesis_id=hid, tick_created=0, evidence_refs=[], description=f'claim {hid}', proposals=[{'method_family': family, 'config_delta': {}.get(family, {})} for family in ['complexa_beam']])


ORIGIN = '11111111-1111-4111-8111-111111111111'


def _action(cid: str, family: str, *, parent_result_id: str | None=None, comparison_result: ResultRecord | None=None) -> ActionCandidate:
    return ActionCandidate(candidate_id=cid, parent_result_id=parent_result_id,
        method_family=family, config_delta={}, hypothesis_refs=[],
        refilter_role='canonical_score_conversion' if family == 'structure_refilter' else None,
        intent_contract={'primary_comparison_ref': result_ref(comparison_result, archive_id=ORIGIN).to_dict()}
                        if comparison_result is not None else {})


def _rec(rid, parents, **metrics):
    return ResultRecord(result_id=rid, parent_ids=parents, target_id='t', method_family='complexa_beam',  metrics=metrics,   gpu_h=0.1, exit_status='ok', bins={})
