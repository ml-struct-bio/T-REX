"""Supplied cluster assignments for arithmetic-only tick fixtures; no Foldseek run."""
from trex.evidence.attribution import is_canonical_su_record
from trex.tick.evidence_clustering import ResultClusteringResult

def provided_clustering(request):
    strict = [r for r in request.results if is_canonical_su_record(r, request.spawning_actions)]
    assert all(r.bins.get('foldseek_su') for r in strict)
    return ResultClusteringResult(
        strict_result_ids=frozenset(r.result_id for r in strict),
        foldseek_su_status='ok',
        foldseek_su_coverage=sum(bool(r.bins.get('foldseek_su')) for r in strict) / len(strict) if strict else 1.0,
    )

