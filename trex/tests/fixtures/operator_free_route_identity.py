"""Fixtures and helpers that ``test_operator_free_route_identity.py`` shares with other test modules."""

from trex.refilter_roles import CANONICAL_SCORE_CONVERSION
from trex.schemas import ActionCandidate, ResultRecord


def candidate(cid='generator', family='rfd4_proteina', config=None, parent=None, role=None):
    return ActionCandidate(candidate_id=cid, hypothesis_refs=[], parent_result_id=parent, method_family=family, config_delta=dict(config or {}), refilter_role=role)


def result(rid, family='rfd4_proteina', cost=2.0, *, source=None, su=None, canonical=None):
    """``canonical``: an observation profile; a scored row then carries that profile's complete canonical L bins."""
    bins = {}
    metrics = {}
    if source is not None:
        bins.update(refilter_source=source, refilter_role=CANONICAL_SCORE_CONVERSION, af2_strict_basis='canonical')
        metrics = {'pLDDT': 92.0, 'iPAE': 0.2, 'binder_scRMSD': 1.0}
        if canonical is not None:
            bins.update(observation_profile=canonical, evaluation_status='complete', canonical_primary='true',
                        canonical_evaluation_class='strict')
    if su is not None:
        bins['foldseek_su'] = su
    return ResultRecord(result_id=rid, parent_ids=[source] if source else [], target_id='toy', method_family=family,  metrics=metrics,   gpu_h=cost, exit_status='ok', bins=bins)
