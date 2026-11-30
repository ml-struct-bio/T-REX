"""Fixtures and helpers that ``test_live_tick.py`` shares with other test modules."""
from __future__ import annotations

from trex.refilter_roles import CANONICAL_SCORE_CONVERSION
from trex.schemas import HypothesisCard, PlannerOutput, ResultRecord, SupervisorOutput


# The structural campaign pair (structural_campaign <-> canonical_af2_binder_aligned). Under it SU
# comes only from complete, primary canonical structure_refilter L rows, so the score-conversion
# rows below carry those bins (attribution.is_canonical_su_record).
STRUCTURAL_PAIR = {'TREX_CAMPAIGN_GOAL_PROFILE': 'structural_campaign',
                   'TREX_CANONICAL_OBSERVATION_PROFILE': 'canonical_af2_binder_aligned'}


CANONICAL_L_BINS = {'observation_profile': 'canonical_af2_binder_aligned', 'evaluation_status': 'complete',
                    'canonical_primary': 'true', 'canonical_evaluation_class': 'strict'}


def _result(rid: str, *, parent_ids: list[str] | None=None, pLDDT: float | None=85.0, iPAE: float | None=0.3, scRMSD: float | None=1.5, target: str='t1', family: str='complexa_beam') -> ResultRecord:
    m = {}
    if pLDDT is not None:
        m['pLDDT'] = pLDDT
    if iPAE is not None:
        m['iPAE'] = iPAE
    if scRMSD is not None:
        m['binder_scRMSD'] = scRMSD
    return ResultRecord(result_id=rid, parent_ids=parent_ids or [], target_id=target, method_family=family,  metrics=m,   gpu_h=0.4, exit_status='ok')


def _planner_ok(cards: list[HypothesisCard] | None=None) -> PlannerOutput:
    return PlannerOutput(valid=True, abstain=False,  fail_reason=None, cards=cards or [], rationale='x', raw_text='{"cards": []}', usage={})


def _sup_ok(decisions=None) -> SupervisorOutput:
    return SupervisorOutput(valid=True, abstain=False,  fail_reason=None, mode_mixture={'exploit': 0.5, 'rescue': 0.4, 'explore': 0.1}, candidate_decisions=decisions or [], rationale='y', raw_text='{"mode_mixture": {}}', usage={})


def _provided_or_refresh_fixture_clusters(request):
    """Supplied clusters are arithmetic inputs; missing clusters use the real refresh."""
    from trex.evidence.attribution import is_canonical_su_record
    from trex.tests.fixtures.provided_clusters import provided_clustering
    from trex.tick.evidence_clustering import cluster_evidence_results
    strict = [row for row in request.results
              if is_canonical_su_record(row, request.spawning_actions)]
    if strict and all(row.bins.get('foldseek_su') for row in strict):
        return provided_clustering(request)
    return cluster_evidence_results(request)


def _canonical_refilter(rid: str, *, su_bin: str, gpu_h: float, tick: str, source: str='g1') -> ResultRecord:
    return ResultRecord(result_id=rid, parent_ids=[f'chain_t_fake_generator_to_structure_refilter_{rid}', source], target_id='t1', method_family='structure_refilter',  metrics={'pLDDT': 92.0, 'iPAE': 0.2, 'binder_scRMSD': 1.0},   gpu_h=gpu_h, exit_status='ok', bins={**CANONICAL_L_BINS, 'foldseek_su': su_bin, 'refilter_source': source, 'refilter_role': CANONICAL_SCORE_CONVERSION}, tick_id=tick)
