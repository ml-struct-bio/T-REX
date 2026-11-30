"""Typed controls and admitted evaluation queues do not depend on a launch flag.

Synthetic CPU fixtures reuse the real campaign, action admission and tranche
owners. No provider, predictor, worker or scheduler executes.
"""

from trex.decision_rule_profiles import a5x_decision_rules
from trex.tests.fixtures.campaign_control import bridge
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import pytest
from trex import campaign_contract
from trex.analysis import validate_archive
from trex.archive import Archive
from trex.archive_schema import archive_layout
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import apply_actions
from trex.execution.tranche_controller import TrancheController
from trex.execution.tranches import MAX_ATTEMPTS
from trex.identity import digest
from trex.reporting.decisions import launch_reasons
from trex.schemas import ActionCandidate, DispatchRecord, LaunchDecision, SupervisorOutput, to_jsonable
from trex.tests.fixtures.campaign_control import action, built, campaign
from trex.tests.fixtures.launch_proposal_execution import _proposed
from trex.tests.fixtures.sequence_tranches import drain, row
from trex.tests.fixtures.observations_request_lifecycle import obs, item, ref_of, request
FIELDS = ['launch_id', 'tick_id', 'candidate_id', 'status', 'mode', 'system_reason']
SYSTEM = 'Reserved evaluation with its own ledger authority.'
LEGACY = 'Original generic historical selection explanation.'
TRACE = 'Preserve the parent and measure this alternative.'

def _review(actions):
    return SupervisorOutput(True, False,  None, {}, [], 'Request another observation', '{}', {'resolved_model_status': 'verified'}, actions=actions)

def _restart(adapter):
    frozen = json.loads((adapter.archive.root / 'tranche_controller_config.json').read_text())
    return TrancheController(Archive(adapter.archive.root), target=adapter.target, target_pdb=adapter.target_pdb, config=frozen)

def _current(index=0):
    return LaunchDecision(f'control-launch-{index}', 'selection-tick', f'control-candidate-{index}', 'selected', 'explore', SYSTEM)

def test_evaluate_more_reports_all_reserved_slots_of_an_open_tail(campaign):
    adapter, evidence = campaign
    ledger = adapter.ledger
    from trex.tests.fixtures.sequence_tranches import reserve
    reserve(ledger, "stream", native_max_outputs=1)
    ledger.offer("stream", rows=[row(ledger, 0), row(ledger, 1)])
    drain(ledger)
    current = replace(evidence, task_context=runtime.project(adapter, replace(evidence, task_context={})))
    proposal = action(current, None, verb="evaluate_more", kind="batch", local="stream")
    proposal["additional_unique_sequences"] = 3
    before = ledger.summary()["reserved_gpu_h"]
    response = apply_actions(adapter, current.task_context, [proposal], [], decision_id="stream-tail").responses[
        proposal["request_id"]]
    assert response["admitted"] == 1 and response["collecting_more"]
    assert response["reserved_L_gpu_h"] == pytest.approx(ledger.summary()["reserved_gpu_h"] - before)
    assert response["reserved_L_gpu_h"] == pytest.approx(3 * MAX_ATTEMPTS * (60 / 3600))


def _bytes(archive, name):
    path = archive.root / name
    return path.read_bytes() if path.exists() else b''

@pytest.mark.parametrize('phase', ['ready', 'deferred'])
def test_evaluate_more_admits_canonical_tail_then_queues_without_flag_and_restarts(campaign, phase):
    (adapter, evidence) = campaign
    (_, candidate) = built(evidence)
    candidate = replace(candidate, config_delta={'num_sequences': 100})
    (output, _) = _proposed(evidence, candidate)
    (selected, _) = campaign_contract.select_launches(evidence, [candidate], output, slots=1, tick_id='tail-generation', fallback_reason=None)
    [selection] = selected
    assert list(to_jsonable(selection)) == FIELDS
    apply_actions(adapter, evidence.task_context, output.actions, [candidate], decision_id='tail-generation', selected_launches=selected, candidate_decisions=output.candidate_decisions)
    (ledger, cid) = (adapter.ledger, candidate.candidate_id)
    ledger.offer(cid, rows=[row(ledger, n) for n in range(20)])
    ledger.charge_generation(cid, cumulative_gpu_h=0.001, final=True, full_launch_evaluation=a5x_decision_rules())
    assert len(ledger.read()['obligations']) == 16
    if phase == 'ready':
        drain(ledger)
    current = replace(evidence, task_context=runtime.project(adapter, replace(evidence, task_context={})))
    proposal = action(current, None, verb='evaluate_more', kind='batch', local=cid)
    proposal['additional_unique_sequences'] = 4
    control = _review([proposal])
    (choices, _) = campaign_contract.select_launches(current, [], control, slots=1, tick_id='tail-review', fallback_reason=None)
    assert choices == []
    response = apply_actions(adapter, current.task_context, control.actions, [], decision_id='tail-review').responses[proposal['request_id']]
    if phase == 'deferred':
        assert response['deferred'] and response['admitted'] == 0
        assert response['reserved_L_gpu_h'] == 0.0
        assert ledger.admit_deferred_tails() == {}
        drain(ledger)
        outcome = ledger.admit_deferred_tails()[proposal['request_id']]
        assert outcome['status'] == 'admitted' and outcome['admitted'] == 4
        assert ledger.admit_deferred_tails() == {}
    else:
        assert response['admitted'] == response['requested'] == 4
        assert response['round_sealed'] and response['remaining_tail'] == 0
        assert response['reserved_L_gpu_h'] == pytest.approx(4 * MAX_ATTEMPTS * (60 / 3600))
    state = ledger.read()
    assert len(state['obligations']) == 20
    assert ledger._launch_evidence(ledger.read(), cid)['required_canonical_evaluations'] == 16
    assert ledger._launch_evidence(ledger.read(), cid)['admitted_canonical_evaluations'] == 20
    queued_obligations = {oid for (oid, value) in state['obligations'].items() if value['status'] == 'queued'}
    assert len(queued_obligations) == 4
    assert state['L_cap_gpu_h'] == pytest.approx(60 / 3600)
    pending = ['unrelated-generation']
    ids = adapter.queue_evaluations(pending)
    assert len(ids) == len(set(ids)) == 4
    assert pending == ids + ['unrelated-generation']
    candidates = {c.candidate_id: c for c in adapter.archive.iter_records(ActionCandidate)}
    assert {candidates[key].config_delta['tranche_obligation_id'] for key in ids} == queued_obligations
    launches = {value.candidate_id: value for value in adapter.archive.iter_records(LaunchDecision)}
    for key in ids:
        launch = launches[key]
        assert type(launch) is LaunchDecision
        assert list(to_jsonable(launch)) == FIELDS
        assert launch.status == 'selected' and launch.tick_id == 'tranche_evaluation'
        assert launch.mode is None
        assert launch.system_reason == 'Reserved mandatory evaluation; independent of native filter status'
    candidate_bytes = _bytes(adapter.archive, 'action_candidates.jsonl')
    launch_bytes = _bytes(adapter.archive, 'launch_decisions.jsonl')
    assert adapter.queue_evaluations(pending) == ids
    assert pending == ids + ['unrelated-generation']
    reopened = _restart(adapter)
    restarted_pending = ['unrelated-generation']
    assert reopened.queue_evaluations(restarted_pending) == ids
    assert restarted_pending == pending
    assert _bytes(reopened.archive, 'action_candidates.jsonl') == candidate_bytes
    assert _bytes(reopened.archive, 'launch_decisions.jsonl') == launch_bytes
    assert reopened.ledger.read()['obligations'] == state['obligations']
    assert list(reopened.archive.iter_records(DispatchRecord)) == []

def test_evaluate_more_advisory_request_still_materializes_queued_observation_launch(obs):
    (adapter, evidence) = obs
    proposal = request(evidence, [item(ref_of(evidence))], 'control-observation')
    control = _review([proposal])
    response = apply_actions(adapter, evidence.task_context, control.actions, [], decision_id='control-observation-review').responses[proposal['request_id']]
    admitted = response['observation_requests'][0]
    assert admitted['created'] and admitted['barrier_contract'] == 'advisory_non_blocking'
    assert admitted['strict_or_SU'] is False
    pending = []
    ids = adapter.queue_evaluations(pending)
    candidates = {c.candidate_id: c for c in adapter.archive.iter_records(ActionCandidate)}
    observed = [key for key in ids if candidates[key].config_delta.get('observation_id') == admitted['observation_id']]
    assert len(observed) == 1
    [cid] = observed
    assert cid in pending and adapter.observation_cap_s(candidates[cid]) == pytest.approx(600.0)
    [launch] = [value for value in adapter.archive.iter_records(LaunchDecision) if value.candidate_id == cid]
    assert type(launch) is LaunchDecision and list(to_jsonable(launch)) == FIELDS
    assert launch.system_reason == 'Reserved admitted advisory observation'
    before = _bytes(adapter.archive, 'launch_decisions.jsonl')
    reopened = _restart(adapter)
    again = []
    assert reopened.queue_evaluations(again) == ids
    assert again == pending
    assert _bytes(reopened.archive, 'launch_decisions.jsonl') == before

def test_new_constructor_refuses_control_flag_instead_of_recording_a_new_control_policy():
    with pytest.raises(TypeError):
        LaunchDecision(**to_jsonable(_current()), is_control=True)
