"""Launch annotations do not own fixed evaluation caps or historical replay."""

from trex.tests.fixtures.campaign_control import campaign
from trex.schemas import LaunchDecision
from copy import deepcopy
import hashlib
from types import SimpleNamespace
import pytest
from trex.archive import Archive
from trex.execution.resource_watch import lease_bounds
from trex.execution.tranche_controller import TrancheController
from trex.observations.ledger import records as observation_records
from trex.schemas import ActionCandidate, LaunchDecision, to_jsonable
from trex.tests.fixtures.tranches_ledger_liveness import canary_input, degraded_without_L
from trex.tests.fixtures.tranche_controller import add_final, bridge
from trex.tests.fixtures.observations_request_lifecycle import admitted, obs

def _canonical(bridge):
    (adapter, generator, _) = bridge
    add_final(bridge)
    adapter.observe_generation(generator, cumulative_gpu_h=0.001, final=True)
    [candidate] = adapter.evaluation_candidates()
    return (adapter, candidate)

def _bounds(adapter, candidate, expected):
    slot = SimpleNamespace(cand=candidate, launched_at=1000.0)
    assert lease_bounds(adapter, slot) == (expected, 1000.0 + expected, False)

def _new_launch_and_replay(adapter, candidate):
    state = adapter.ledger.read()
    pending = ['unrelated-pending']
    assert adapter.queue_evaluations(pending) == [candidate.candidate_id]
    assert pending == [candidate.candidate_id, 'unrelated-pending']
    [launch] = [row for row in adapter.archive.iter_records(LaunchDecision) if row.candidate_id == candidate.candidate_id]
    assert launch.launch_id == f'launch:{candidate.candidate_id}'
    assert launch.tick_id == 'tranche_evaluation' and launch.status == 'selected'
    assert launch.mode is None
    assert 'resource_class_concrete' not in to_jsonable(launch)
    [stored] = [row for row in adapter.archive.iter_records(ActionCandidate) if row.candidate_id == candidate.candidate_id]
    assert to_jsonable(stored) == to_jsonable(candidate)
    paths = [adapter.archive.root / name for name in ('action_candidates.jsonl', 'launch_decisions.jsonl')]
    raw = [path.read_bytes() for path in paths]
    assert adapter.queue_evaluations(pending) == [candidate.candidate_id]
    assert pending == [candidate.candidate_id, 'unrelated-pending']
    assert [path.read_bytes() for path in paths] == raw
    assert adapter.ledger.read() == state

def test_new_canonical_launch_omits_attempt_cap_without_changing_authority(bridge):
    """A new canonical launch omits the attempt-cap copy without changing authority."""
    (adapter, candidate) = _canonical(bridge)
    assert adapter.config['canonical_evaluation_attempt_cap_s'] == 60
    state = adapter.ledger.read()
    assert state['L_cap_gpu_h'] == pytest.approx(60 / 3600)
    obligation = state['obligations'][candidate.config_delta['tranche_obligation_id']]
    assert obligation['reserved_gpu_h'] == pytest.approx(2 * 60 / 3600)
    _bounds(adapter, candidate, 60)
    _new_launch_and_replay(adapter, candidate)
    _bounds(adapter, candidate, 60)

def test_new_canary_launch_omits_copy_and_keeps_its_single_fixed_cap(bridge):
    (adapter, _, pdb) = bridge
    degraded_without_L(bridge)
    adapter.qualification_canary_input = canary_input(adapter, pdb)
    assert adapter.service_evaluator_canary()['status'] == 'queued'
    [candidate] = adapter.canary_candidates()
    canary = adapter.ledger.read()['evaluator_canaries'][candidate.config_delta['evaluator_canary_id']]
    assert canary['reserved_gpu_h'] == pytest.approx(60 / 3600)
    _bounds(adapter, candidate, 60)
    _new_launch_and_replay(adapter, candidate)
    _bounds(adapter, candidate, 60)

def test_new_advisory_launch_omits_L_copy_and_keeps_its_distinct_600_second_cap(obs):
    (adapter, oid) = admitted(obs)
    [candidate] = adapter.observation_candidates()
    record = observation_records(adapter.ledger.read())[oid]
    assert adapter.config['canonical_evaluation_attempt_cap_s'] == 60
    assert record['attempt_cap_gpu_h'] == pytest.approx(600 / 3600)
    assert record['reserved_gpu_h'] == pytest.approx(2 * 600 / 3600)
    assert adapter.observation_cap_s(candidate) == pytest.approx(600)
    _bounds(adapter, candidate, 600)
    _new_launch_and_replay(adapter, candidate)
    _bounds(adapter, candidate, 600)

@pytest.mark.parametrize('recorded_cap', [60, 600, None])
def test_old_attempt_cap_mapping_and_hash_survive_real_adapter_resume_and_outbox_replay(bridge, recorded_cap):
    (adapter, candidate) = _canonical(bridge)
    original = LaunchDecision(launch_id=f'launch:{candidate.candidate_id}', tick_id='tranche_evaluation', candidate_id=candidate.candidate_id, status='selected', mode=None, system_reason='Original historical selection')
    adapter.archive.append(original)
    path = adapter.archive.root / 'launch_decisions.jsonl'
    raw = path.read_bytes()
    raw_hash = hashlib.sha256(raw).hexdigest()
    resumed = TrancheController(Archive(adapter.archive.root), target=adapter.target, target_pdb=adapter.target_pdb, config=deepcopy(adapter.config))
    pending = []
    assert resumed.queue_evaluations(pending) == [candidate.candidate_id]
    first_candidates = (resumed.archive.root / 'action_candidates.jsonl').read_bytes()
    assert resumed.queue_evaluations(pending) == [candidate.candidate_id]
    assert pending == [candidate.candidate_id]
    [restored] = [row for row in resumed.archive.iter_records(LaunchDecision) if row.candidate_id == candidate.candidate_id]
    assert to_jsonable(restored) == to_jsonable(original)
    assert path.read_bytes() == raw
    assert hashlib.sha256(path.read_bytes()).hexdigest() == raw_hash
    assert (resumed.archive.root / 'action_candidates.jsonl').read_bytes() == first_candidates
    [stored] = [row for row in resumed.archive.iter_records(ActionCandidate) if row.candidate_id == candidate.candidate_id]
    assert to_jsonable(stored) == to_jsonable(candidate)
    assert resumed.ledger.read()['L_cap_gpu_h'] == pytest.approx(60 / 3600)
    _bounds(resumed, stored, 60)
