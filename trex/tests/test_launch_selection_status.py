"""Current selected/rejected intent remains separate from actual worker starts."""
from dataclasses import fields, replace
from trex.schemas import LaunchDecision
import json
from types import SimpleNamespace
import pytest
from trex.archive import Archive
from trex.controller import _TrancheLoop, _latest_launch_decision, _recover_undispatched_launch_ids
from trex.live_tick import _execution_realization_summary
from trex.schemas import ActionCandidate, DispatchRecord, LaunchDecision, SupervisorDecision, launch_status_is_selected, to_jsonable
from trex.tick.archive_snapshot import load_tick_archive_snapshot

@pytest.mark.parametrize('status,selected', [('selected', True), ('launched', False), ('rejected', False), ('started', False), ('dispatch_failed', False), ('parse_failed', False), ('', False), (None, False), (True, False)])
def test_selection_intent_is_distinct_from_actual_dispatch_state(status, selected):
    assert launch_status_is_selected(status) is selected

from trex.tests.fixtures.launch_selection_status import _mixed_archive  # noqa: F401


def test_mixed_archive_keeps_raw_values_hash_inputs_and_existing_fields(tmp_path):
    (archive, rows) = _mixed_archive(tmp_path)
    path = archive.root / 'launch_decisions.jsonl'
    before = path.read_bytes()
    reloaded = list(archive.iter_records(LaunchDecision))
    assert [row.status for row in reloaded] == ['selected', 'selected', 'rejected']
    assert [to_jsonable(row) for row in reloaded] == [json.loads(line) for line in before.splitlines()]
    assert path.read_bytes() == before
    assert [field.name for field in fields(LaunchDecision)] == ['launch_id', 'tick_id', 'candidate_id', 'status', 'mode', 'system_reason']

def test_current_queue_recovery_snapshot_and_daemon_preserve_exact_launches(tmp_path):
    (archive, rows) = _mixed_archive(tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.glob('*.jsonl')}
    loop = SimpleNamespace(archive=archive, pending=[], ready_pool=None)
    assert _TrancheLoop._queue_launches(loop, 'selection-round') == ['current', 'second']
    assert loop.pending == ['current', 'second']
    _TrancheLoop._queue_launches(loop, 'selection-round')
    assert loop.pending == ['current', 'second']
    assert _recover_undispatched_launch_ids(archive) == ['current', 'second']
    assert _latest_launch_decision(archive, 'current').launch_id == 'L-current'
    assert _latest_launch_decision(archive, 'second').launch_id == 'L-second'
    assert _latest_launch_decision(archive, 'denied') is None
    snapshot = load_tick_archive_snapshot(archive, 'target')
    assert [r.candidate_id for r in snapshot.launched_decisions] == ['current', 'second']
    assert {p.name: p.read_bytes() for p in tmp_path.glob('*.jsonl')} == before

@pytest.mark.parametrize('status', ['selected'])
def test_worker_start_remains_separate_and_excludes_another_launch_on_restart(tmp_path, status):
    archive = Archive(tmp_path)
    candidate = ActionCandidate('C1', [], None, 'rfd4_proteina', {})
    archive.append(candidate)
    launch = LaunchDecision('L1', 'selection-round', 'C1', status, 'explore', 'Intent')
    archive.append(launch)
    assert _recover_undispatched_launch_ids(archive) == ['C1']
    dispatch = DispatchRecord('D1', 'later-round', 'C1', 'started', launch_id='L1')
    archive.append(dispatch)
    assert _recover_undispatched_launch_ids(archive) == []
    assert list(archive.iter_records(LaunchDecision))[0].status == status
    assert list(archive.iter_records(DispatchRecord))[0].status == 'started'

def _history(status):
    actions = [ActionCandidate('C1', [], None, 'rfd4_proteina', {})]
    launches = [LaunchDecision('L1', 'selection-round', 'C1', status, 'explore', 'Intent')]
    dispatches = [DispatchRecord('D1', 'later-round', 'C1', 'started', launch_id='L1')]
    supervisors = [SupervisorDecision('selection-round', {'explore': 1.0}, [], [], False, 'Decision')]
    return (actions, launches, dispatches, supervisors)

def _projections(actions, launches, dispatches, supervisors):
    return (_execution_realization_summary(actions, launches, dispatches, [], recent_started_window_k=5)["mode_summary"], _execution_realization_summary(actions, launches, dispatches, supervisors))

def test_current_history_projections_use_only_observed_worker_starts():
    actions,launches,dispatches,supervisors=_history('selected')
    a=_projections(actions,launches,dispatches,supervisors)
    assert a[0]['started_by_family']=={'rfd4_proteina':1}
    assert a[1]['by_family']['rfd4_proteina']['selected_not_started']==0


@pytest.mark.parametrize('status', ['selected'])
@pytest.mark.parametrize('bad_id', [None, 'L-missing', 'L-foreign'])
def test_status_rename_never_restores_candidate_based_source_guessing(status, bad_id):
    (actions, launches, dispatches, supervisors) = _history(status)
    launches.append(LaunchDecision('L-foreign', 'other-round', 'C2', status, 'exploit', 'Other candidate'))
    dispatches = [replace(dispatches[0], launch_id=bad_id)]
    projected = _projections(actions, launches, dispatches, supervisors)
    assert projected[0]['started_by_mode']['unknown'] == 1
    assert projected[0]['started_by_family'] == {'rfd4_proteina': 1}
    assert projected[1]['by_family']['rfd4_proteina']['started'] == 1

def test_campaign_status_and_report_show_stored_spellings_without_rewriting(tmp_path):
    from trex.campaign.status import collect_campaign_status
    from trex.reporting.decisions import _dispatch_links
    (archive, rows) = _mixed_archive(tmp_path)
    dispatch = DispatchRecord('D1', 'later-round', 'current', 'started', launch_id='L-current')
    archive.append(dispatch)
    before = {p.name: p.read_bytes() for p in tmp_path.glob('*.jsonl')}
    status = collect_campaign_status(tmp_path)
    assert status.launch_counts == {'selected': 2, 'rejected': 1}
    assert status.dispatch_counts == {'started': 1}
    assert _dispatch_links([to_jsonable(dispatch)], [to_jsonable(row) for row in rows], 'current') == [to_jsonable(dispatch)]
    assert {p.name: p.read_bytes() for p in tmp_path.glob('*.jsonl')} == before
