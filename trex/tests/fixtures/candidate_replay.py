"""Shared helpers for candidate outbox replay tests.

They live in a fixture module so that no test module imports another test module.
"""
from trex.archive import Archive
from trex.schemas import ActionCandidate, LaunchDecision, to_jsonable


def _admit_fixture_parent(bridge):
    """Offer the native final while its reserved generation wave is still open."""
    from trex.tests.fixtures.tranche_controller import add_final
    (adapter, generator, _) = bridge
    add_final(bridge)
    adapter.observe_generation(generator, cumulative_gpu_h=0.001, final=True)
    return (adapter, generator)


def queue_twice(adapter, candidate):
    original = to_jsonable(candidate)
    adapter.archive.append(candidate)
    adapter.archive = Archive(adapter.archive.root)
    pending = []
    assert candidate.candidate_id in adapter.queue_evaluations(pending)
    first = (adapter.archive.root / 'action_candidates.jsonl').read_bytes()
    assert candidate.candidate_id in adapter.queue_evaluations(pending)
    assert (adapter.archive.root / 'action_candidates.jsonl').read_bytes() == first
    rows = [row for row in adapter.archive.iter_records(ActionCandidate) if row.candidate_id == candidate.candidate_id]
    assert len(rows) == 1 and type(rows[0]) is type(candidate) and (to_jsonable(rows[0]) == original)
    assert pending.count(candidate.candidate_id) == 1
    assert len([row for row in adapter.archive.iter_records(LaunchDecision) if row.candidate_id == candidate.candidate_id]) == 1
