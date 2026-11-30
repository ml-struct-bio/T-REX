"""Unsupported planner paths refuse before side effects; recorded authority and history remain."""
from __future__ import annotations

from trex.tests.fixtures.campaign_control import bridge
from trex.schemas import LaunchDecision
import hashlib
import sys
from dataclasses import replace
from types import SimpleNamespace
import pytest
from trex import campaign_contract, live_tick, selector
from trex.archive import Archive
from trex.execution import allocation_accounting, campaign_runtime
from trex.execution.control_actions import apply_actions
from trex.identity import RecordRef
from trex.schemas import CandidateDecision, LaunchDecision, SupervisorOutput, TargetConstraint, to_jsonable
from trex.tests.fixtures.campaign_control import action, built, campaign

def _unexpected(*args, **kwargs):
    pytest.fail('Retired planning reached archive, clustering, or provider work')

def _tick(archive, target, **kwargs):
    return live_tick.run_live_tick(archive, target, tick_id='entry-proof', tick_id_int=1, elapsed_wall_h=0.0, remaining_wall_h=1.0, **kwargs)

def _forbid_tick_work(monkeypatch):
    for name in ('load_tick_archive_snapshot', 'cluster_evidence_results', 'call_planner', 'call_supervisor'):
        monkeypatch.setattr(live_tick, name, _unexpected)

@pytest.mark.parametrize('argv', [[], ['--archive-root', 'absent-archive', '--target-constraint', 'absent-target.json', '--once']])
def test_standalone_planning_refuses_before_loading_inputs_or_opening_archive(monkeypatch, capsys, argv):
    monkeypatch.setattr(sys, 'argv', ['trex.live_tick', *argv])
    monkeypatch.setattr(live_tick, 'Archive', _unexpected)
    monkeypatch.setattr(live_tick, 'run_live_tick', _unexpected)
    with pytest.raises(SystemExit) as raised:
        live_tick.main()
    assert raised.value.code == 4
    diagnostic = capsys.readouterr().err
    assert 'Standalone live-tick planning is not supported' in diagnostic
    assert 'trex design <campaign.yaml>' in diagnostic

def test_standalone_help_explains_current_entry_without_work(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['trex.live_tick', '--help'])
    monkeypatch.setattr(live_tick, 'Archive', _unexpected)
    monkeypatch.setattr(live_tick, 'run_live_tick', _unexpected)
    with pytest.raises(SystemExit) as raised:
        live_tick.main()
    assert raised.value.code == 0
    help_text = capsys.readouterr().out
    assert 'planning is not supported' in help_text
    assert 'prepared T-REX controller campaign' in help_text

@pytest.mark.parametrize('profile,bound', [(True, False)])
@pytest.mark.parametrize('control_review', [False, True])
def test_unbound_writing_tick_refuses_before_archive_and_provider_work(monkeypatch, profile, bound, control_review):
    # profile=True: the campaign profile.
    _forbid_tick_work(monkeypatch)
    archive = SimpleNamespace(bind_target=_unexpected, iter_records=_unexpected, _sequence_tranche_controller=object() if bound else None)
    with pytest.raises(ValueError, match='prepared T-REX controller'):
        _tick(archive, TargetConstraint('entry-target', 'protein'), control_review_only=control_review)

class _ReachedSnapshot(Exception):
    pass

def _reach_snapshot(*args, **kwargs):
    raise _ReachedSnapshot

@pytest.mark.parametrize('control_review', [False, True])
def test_current_bound_planning_keeps_its_existing_tick_path(campaign, monkeypatch, control_review):
    (adapter, _) = campaign
    _forbid_tick_work(monkeypatch)
    monkeypatch.setattr(live_tick, 'load_tick_archive_snapshot', _reach_snapshot)
    with pytest.raises(_ReachedSnapshot):
        _tick(adapter.archive, adapter.target, control_review_only=control_review)

def _hashes(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in root.rglob('*') if path.is_file()}

def test_paused_authority_refuses_before_a_new_planning_cycle(campaign, monkeypatch):
    (adapter, _) = campaign
    receipt = {'job_id': '501', 'start': 1000.0, 'end': None, 'allocated_gpu_count': 4, 'state': 'RUNNING'}
    allocation_accounting.begin(adapter, max_wall_h=12.0, worker_gpu_count=4, allocated_gpu_count=4, deadline=44200.0, now=1000.0, reader=lambda job_id: receipt, job_id='501')
    _forbid_tick_work(monkeypatch)
    monkeypatch.setattr(live_tick, 'load_tick_archive_snapshot', _reach_snapshot)
    with pytest.raises(_ReachedSnapshot):
        _tick(adapter.archive, adapter.target)
    allocation_accounting.pause(adapter, reason='entry-fixture', now=1100.0)
    before = _hashes(adapter.archive.root)
    monkeypatch.setattr(adapter.archive, 'bind_target', _unexpected)
    with pytest.raises(ValueError, match='paused'):
        _tick(adapter.archive, adapter.target)
    assert _hashes(adapter.archive.root) == before

def test_current_selector_passes_authority_inputs_to_the_canonical_owner(monkeypatch):
    (evidence, candidates, supervisor) = (object(), [object()], object())
    result = ([object()], {'sentinel': object()})
    calls = []

    def canonical(*args, **kwargs):
        calls.append((args, kwargs))
        return result
    monkeypatch.setattr(campaign_contract, 'select_launches', canonical)
    assert selector.select_launches(evidence, candidates, supervisor, cfg=selector.SelectorConfig(available_slots=2), tick_id='current-proof', fallback_reason='bounded-provider-failure') is result
    assert calls == [((evidence, candidates, supervisor), {'slots': 2, 'tick_id': 'current-proof', 'fallback_reason': 'bounded-provider-failure'})]

def _proposal(evidence, candidate):
    decision = CandidateDecision(candidate_id=candidate.candidate_id, mode='explore', evidence_refs=['evidence'], global_rank=1, reasoning_trace='Measure the bound parent alternative.')
    return SupervisorOutput(valid=True, abstain=False,  fail_reason=None, mode_mixture={}, candidate_decisions=[decision], rationale='Bounded test', raw_text='{}', usage={'resolved_model_status': 'verified'}, actions=[action(evidence, candidate)])

def test_current_selector_keeps_continue_authority_and_mode_only_launch(campaign):
    (_, evidence) = campaign
    (_, candidate) = built(evidence)
    out = _proposal(evidence, candidate)
    expected = campaign_contract.select_launches(evidence, [candidate], out, slots=1, tick_id='current-proof', fallback_reason=None)
    actual = selector.select_launches(evidence, [candidate], out, cfg=selector.SelectorConfig(available_slots=1), tick_id='current-proof')
    assert actual == expected
    [selected] = actual[0]
    assert selected.candidate_id == candidate.candidate_id
    assert selected.mode == 'explore'
    assert selector.select_launches(evidence, [candidate], replace(out, actions=[]), cfg=selector.SelectorConfig(available_slots=1))[0] == []

@pytest.mark.parametrize('planned', [{'planned_completed_children': 0, 'planned_run_su_count': 0, 'planned_state_label': 'low_evidence'}, {'planned_completed_children': 17, 'planned_run_su_count': 3, 'planned_state_label': 'stalled'}, {'planned_completed_children': None, 'planned_run_su_count': None, 'planned_state_label': None}])
def test_old_planned_metadata_is_read_without_rewriting_raw_rows(tmp_path, planned):
    archive = Archive(tmp_path / 'historical')
    metadata = {**planned, 'mode': 'explore', 'source': 'historical-selector', 'snapshot_id': 'old-reference'}
    launch = LaunchDecision(launch_id='old-launch', tick_id='old-tick', candidate_id='old-candidate', status='selected', mode=None, system_reason='Original reason')
    archive.append(launch)
    before = _hashes(archive.root)
    [restored] = Archive(archive.root).iter_records(LaunchDecision)
    assert to_jsonable(restored) == to_jsonable(launch)
    assert not hasattr(restored, 'resource_class_concrete')
    assert restored.mode is launch.mode and restored.system_reason == launch.system_reason
    with pytest.raises(TypeError, match='resource_class_concrete'):
        LaunchDecision(**{**to_jsonable(launch), 'resource_class_concrete': metadata})
    assert _hashes(archive.root) == before

def test_same_tick_refresh_keeps_the_exact_approved_evidence_reference(campaign):
    (adapter, initial) = campaign
    selected_evidence = replace(initial, completed_children=3, run_su_count=1, state_label='stalled', recorded_gpu_h_total=1.25, task_context={})
    selected_evidence = replace(selected_evidence, task_context=campaign_runtime.project(adapter, selected_evidence, slots=1))
    (_, candidate) = built(selected_evidence)
    out = _proposal(selected_evidence, candidate)
    ([selected], _) = selector.select_launches(selected_evidence, [candidate], out, cfg=selector.SelectorConfig(available_slots=1), tick_id='snapshot-proof')
    apply_actions(adapter, selected_evidence.task_context, out.actions, [candidate], decision_id='snapshot-proof', selected_launches=[selected], candidate_decisions=out.candidate_decisions)
    approval = adapter.ledger.read()['batches'][candidate.candidate_id]['approval_action']
    exact_id = approval['snapshot_id']
    exact_ref = RecordRef(**approval['reason_refs'][0])
    path = adapter.archive.root / 'evidence_snapshots' / f'{exact_id}.json'
    original = path.read_bytes()
    later = replace(selected_evidence, completed_children=9, run_su_count=4, state_label='productive', recorded_gpu_h_total=2.5, task_context={})
    refreshed = campaign_runtime.project(adapter, later, slots=1)
    assert refreshed['snapshot_id'] != exact_id
    assert refreshed['summary_ref']['local_id'] == exact_ref.local_id
    snapshot = campaign_runtime.load_snapshot(adapter, exact_id)
    row = snapshot.resolve(exact_ref)
    assert (row['completed_children'], row['run_su_count'], row['state_label'], row['recorded_gpu_h_total']) == (3, 1, 'stalled', 1.25)
    with pytest.raises(ValueError, match='revision mismatch'):
        snapshot.resolve(RecordRef(**refreshed['summary_ref']))
    assert path.read_bytes() == original
    assert adapter.ledger.read()['batches'][candidate.candidate_id]['approval_action'] == approval

