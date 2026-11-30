"""Fixtures and helpers that ``test_reference_call_paths.py`` shares with other test modules."""

from dataclasses import replace
from trex.tests.fixtures.campaign_control import campaign
from trex.tests.fixtures.supervisor_duplicate_priority import _hyp_and_cand


def _supervisor_case(campaign):
    from trex.evidence.route_ledger import candidate_route_id
    h,c = _hyp_and_cand('candidate_a')
    adapter,ev = campaign
    from trex.execution import campaign_runtime as runtime
    ev = runtime.project_evidence(adapter, ev)
    rid = candidate_route_id(c)
    table = {'columns':['family','route_id','strict_quality_p25','route_gpu_h','su_per_route_gpu_h'],
        'routes':{rid:[c.method_family,rid,.4,5.,1.]}}
    return replace(ev,route_ledger=table),h,c
