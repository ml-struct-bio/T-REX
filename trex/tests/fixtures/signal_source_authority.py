"""Fixtures and helpers that ``test_signal_source_authority.py`` shares with other test modules."""

from dataclasses import replace
from trex.tests.fixtures.supervisor_duplicate_priority import _hyp_and_cand


def source_revisions():
    source,_=_hyp_and_cand('versioned-source')
    older=replace(source,tick_created=1,description='Exact earlier scientific explanation.')
    latest=replace(older,tick_created=2,description='Current authority has a different explanation.')
    return older,latest


def allocation(output):
    return output.mode_mixture,{d.candidate_id:(d.mode,d.global_rank) for d in output.candidate_decisions}
