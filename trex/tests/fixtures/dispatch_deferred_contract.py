"""Fixtures and helpers that ``test_dispatch_deferred_contract.py`` shares with other test modules."""

from trex.archive import Archive
from trex.campaign.runtime import WorkerSlot
from trex.execution.dispatch import DispatchQueueDependencies, dispatch_pending_to_free_slots
from trex.schemas import ActionCandidate, LaunchDecision


def _queue_fixture(tmp_path, monkeypatch):
    from trex.execution import tranche_controller
    monkeypatch.setattr(tranche_controller, 'active', lambda archive: None)
    archive = Archive(tmp_path / 'archive')
    candidate = ActionCandidate('C1', [], None, 'rfd4_proteina', {'num_samples': 8})
    launch = LaunchDecision('L1', 'T-selected', 'C1', 'selected', 'explore', None)
    archive.append(candidate)
    archive.append(launch)
    state = {'defer': None, 'calls': []}
    deps = DispatchQueueDependencies(prioritize_pending_queue=lambda *args: None, high_cost_defer_reason=lambda *args: state['defer'], latest_launch_decision=lambda *args: launch, dispatch_record_metadata=lambda **kwargs: {'method_family': candidate.method_family}, short_id=lambda value: 'fixture', process_start_ticks=lambda pid: None)
    slots = [WorkerSlot(slot_id=0, gpu_id='fixture')]
    (pending, retries, audits) = (['C1'], {}, set())

    def run(callback, round_id=1, max_dispatch_retries=3):
        return dispatch_pending_to_free_slots(slots, pending, {'C1': candidate}, archive=archive, target=None, target_pdb=None, archive_root=archive.root, round_id=round_id, dispatch_candidate=callback, dependencies=deps, retry_counts=retries, deferred_audits=audits, max_dispatch_retries=max_dispatch_retries)
    return (archive, candidate, state, slots, pending, retries, audits, run)
