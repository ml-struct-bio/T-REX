"""Exact approval-owned reasoning and independent launch display reasons.

CPU fixtures only: no provider, worker or scheduler call. Display readers must
preserve source rows and must never substitute a later review for missing proof.
"""

from trex.tests.fixtures.campaign_control import bridge
import copy
import json
from dataclasses import replace
import pytest
from trex import campaign_contract
from trex.analysis import decision_trace
from trex.archive import Archive
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import apply_actions
from trex.identity import digest
from trex.reporting.decisions import launch_reasons
from trex.reporting import view as report_view
from trex.schemas import CandidateDecision, LaunchDecision, SupervisorOutput, to_jsonable
from trex.tests.fixtures.campaign_control import action, built, campaign
from trex.tests.fixtures.live_campaign_view import archive, rows
TRACE = 'Supervisor trial reasoning <keep-original>; compare the next measured result.'
SYSTEM = 'Reserved mandatory evaluation; no scientific preference is asserted.'
SECOND_SYSTEM = 'Another independent system processing explanation.'
CID = 'reason-candidate'
WAVE = 'exact-approval-wave'

def _current(*, system_reason=None):
    return to_jsonable(LaunchDecision('reason-launch', 'selection-tick', CID, 'selected', 'explore', system_reason))

def _linked(raw=None, *, trace=TRACE):
    raw = copy.deepcopy(_current() if raw is None else raw)
    cid = raw['candidate_id']
    ledger = {'revision': 1, 'obligations': {}, 'batches': {cid: {'candidate_id': cid, 'approved_candidate': {'candidate_id': cid}, 'approved_launch': copy.deepcopy(raw), 'wave_request_id': WAVE, 'observation_ids': [], 'batch_sealed': False, 'charged_gpu_h': 0.0, 'dispatch_state': 'reserved', 'method_family': 'proteinmpnn_redesign'}}, 'scientific_decisions': {WAVE: {'approved_candidate_ids': [cid], 'launch_expectations': {cid: {'reasoning_trace': copy.deepcopy(trace), 'evidence_refs': []}}}}}
    return (raw, ledger)

def _read(raw, ledger):
    before = copy.deepcopy((raw, ledger))
    hashes = (digest(raw), digest(ledger))
    value = launch_reasons(raw, ledger)
    assert (raw, ledger) == before
    assert (digest(raw), digest(ledger)) == hashes
    assert set(value) == {'reasoning_trace', 'system_reason', 'reasoning_source_status'}
    return value

@pytest.mark.parametrize('trace', [TRACE, ''])
def test_exact_approval_preserves_current_reasoning_values(trace):
    (raw, ledger) = _linked(trace=trace)
    value = _read(raw, ledger)
    assert value == {'reasoning_trace': trace, 'system_reason': None, 'reasoning_source_status': 'matched_approval'}

@pytest.mark.parametrize('reason', [None, SYSTEM, ''])
def test_current_system_reason_never_becomes_supervisor_reasoning(reason):
    value = _read(_current(system_reason=reason), {})
    assert value == {'reasoning_trace': None, 'system_reason': reason, 'reasoning_source_status': 'unavailable'}





@pytest.mark.parametrize('missing', ['batch', 'wave', 'decision', 'expectation', 'trace', 'null_trace', 'invalid_trace'])
def test_missing_explicit_source_never_uses_latest_or_other_decision(missing):
    (raw, ledger) = _linked()
    batch = ledger['batches'][CID]
    decision = ledger['scientific_decisions'][WAVE]
    ledger['scientific_decisions']['later-wave'] = copy.deepcopy(decision)
    ledger['scientific_decisions']['later-wave']['launch_expectations'][CID]['reasoning_trace'] = 'WRONG LATEST REASON'
    if missing == 'batch':
        ledger['batches'].clear()
    elif missing == 'wave':
        batch.pop('wave_request_id')
    elif missing == 'decision':
        ledger['scientific_decisions'].pop(WAVE)
    elif missing == 'expectation':
        decision['launch_expectations'].pop(CID)
    elif missing == 'trace':
        decision['launch_expectations'][CID].pop('reasoning_trace')
    elif missing == 'null_trace':
        decision['launch_expectations'][CID]['reasoning_trace'] = None
    else:
        decision['launch_expectations'][CID]['reasoning_trace'] = 17
    value = _read(raw, ledger)
    assert value['reasoning_source_status'] == 'unavailable'
    assert value['reasoning_trace'] is None
    assert value['system_reason'] is None

@pytest.mark.parametrize('damage', ['batch_candidate', 'approved_candidate', 'approved_launch_id', 'approved_tick', 'approved_candidate_id', 'approved_mode', 'approved_reason', 'approved_status', 'approved_flag', 'approved_membership', 'duplicate_candidate', 'duplicate_launch_id'])
def test_conflicting_or_ambiguous_identity_withholds_supervisor_trace(damage):
    (raw, ledger) = _linked()
    batch = ledger['batches'][CID]
    approved = batch['approved_launch']
    if damage == 'batch_candidate':
        batch['candidate_id'] = 'other-candidate'
    elif damage == 'approved_candidate':
        batch['approved_candidate']['candidate_id'] = 'other-candidate'
    elif damage == 'approved_membership':
        ledger['scientific_decisions'][WAVE]['approved_candidate_ids'] = ['other-candidate']
    elif damage == 'duplicate_candidate':
        ledger['batches']['second-batch'] = copy.deepcopy(batch)
    elif damage == 'duplicate_launch_id':
        other = copy.deepcopy(batch)
        other['candidate_id'] = 'other-candidate'
        other['approved_candidate']['candidate_id'] = 'other-candidate'
        other['approved_launch']['candidate_id'] = 'other-candidate'
        ledger['batches']['other-candidate'] = other
    else:
        (key, value) = {'approved_launch_id': ('launch_id', 'different-launch'), 'approved_tick': ('tick_id', 'different-tick'), 'approved_candidate_id': ('candidate_id', 'different-candidate'), 'approved_mode': ('mode', 'exploit'), 'approved_reason': ('system_reason', 'Different full-row content'), 'approved_status': ('status', 'rejected'), 'approved_flag': ('fallback', True)}[damage]
        approved[key] = value
    value = _read(raw, ledger)
    assert value['reasoning_source_status'] == 'conflict'
    assert value['reasoning_trace'] is None

@pytest.mark.parametrize('field', ['launch_id', 'tick_id', 'candidate_id'])
def test_absent_query_identity_is_unavailable(field):
    (raw, ledger) = _linked()
    raw.pop(field)
    value = _read(raw, ledger)
    assert value['reasoning_source_status'] == 'unavailable'
    assert value['reasoning_trace'] is None

def test_trace_is_not_inferred_from_row_text_or_unrelated_expectation():
    raw = _current(system_reason=SYSTEM)
    raw['reasoning_trace'] = 'Unowned row prose must not become Supervisor reasoning'
    (_, ledger) = _linked(raw)
    batch = ledger['batches'][CID]
    batch.pop('wave_request_id')
    value = _read(raw, ledger)
    assert value['reasoning_trace'] is None
    assert value['system_reason'] == SYSTEM
    assert value['reasoning_source_status'] == 'unavailable'

@pytest.fixture
def approved(campaign):
    (adapter, evidence) = campaign
    (_, candidate) = built(evidence)
    lease_action = action(evidence, candidate)
    decision = CandidateDecision(candidate.candidate_id, 'explore', [], global_rank=1, reasoning_trace=TRACE)
    supervisor = SupervisorOutput(True, False,  None, {}, [decision], 'review', '{}', {'resolved_model_status': 'verified'}, actions=[lease_action])
    (launches, _) = campaign_contract.select_launches(evidence, [candidate], supervisor, slots=1, tick_id=evidence.tick_id, fallback_reason=None)
    (selected,) = launches
    assert selected.system_reason is None
    result = apply_actions(adapter, evidence.task_context, [lease_action], [candidate], decision_id=WAVE, selected_launches=launches, candidate_decisions=[decision])
    assert list(result) == [candidate.candidate_id]
    pending = []
    runtime.queue_approved_generation(adapter, pending)
    assert pending == [candidate.candidate_id]
    return (adapter, evidence, candidate, selected)

def test_real_approval_queue_and_restart_retain_exact_reason_owner(approved):
    (adapter, _, candidate, selected) = approved
    before_ledger = adapter.ledger.path.read_bytes()
    launch_path = adapter.archive.root / 'launch_decisions.jsonl'
    before_launches = launch_path.read_bytes()
    original = to_jsonable(selected)
    value = _read(original, adapter.ledger.read())
    assert value == {'reasoning_trace': TRACE, 'system_reason': None, 'reasoning_source_status': 'matched_approval'}
    assert 'why' not in original and 'reasoning_trace' not in original
    adapter.archive = Archive(adapter.archive.root)
    pending = []
    runtime.queue_approved_generation(adapter, pending)
    assert pending == [candidate.candidate_id]
    assert [to_jsonable(row) for row in adapter.archive.iter_records(LaunchDecision)] == [original]
    assert launch_path.read_bytes() == before_launches
    assert adapter.ledger.path.read_bytes() == before_ledger
    assert _read(original, adapter.ledger.read()) == value

def test_analysis_trace_uses_exact_approval_and_keeps_raw_files(approved):
    (adapter, evidence, candidate, selected) = approved
    adapter.archive.append(replace(evidence, tick_id=selected.tick_id))
    source = {path.name: path.read_bytes() for path in adapter.archive.root.iterdir() if path.is_file()}
    entries = decision_trace(adapter.archive.root, limit=1)
    row = next((row for item in entries for row in item['launches'] if row['candidate_id'] == candidate.candidate_id))
    assert row['reasoning_trace'] == TRACE
    assert row['system_reason'] is None
    assert row['reasoning_source_status'] == 'matched_approval'
    assert 'why' not in row
    assert {name: (adapter.archive.root / name).read_bytes() for name in source} == source

def test_report_html_labels_do_not_merge_authors_and_keep_source_bytes(archive):
    (raw, ledger) = _linked(_current(system_reason=SYSTEM))
    second_system = to_jsonable(LaunchDecision(launch_id='old-display', tick_id='early', candidate_id='old-candidate', status='selected', mode='rescue', system_reason=SECOND_SYSTEM))
    rows(archive, 'launch_decisions.jsonl', [raw, second_system])
    before = report_view.read_files(archive)
    result = report_view.build_view(archive, tick='early')
    result['launch_reason_details'] = [{'launch_id': raw['launch_id'], 'candidate_id': raw['candidate_id'], **_read(raw, ledger)}, {'launch_id': second_system['launch_id'], 'candidate_id': second_system['candidate_id'], **_read(second_system, {})}]
    page = report_view.render(result)
    for title in ('Supervisor reasoning', 'System processing reason', 'Reasoning link'):
        assert '<th>' + title + '</th>' in page
    assert '&lt;keep-original&gt;' in page and '<keep-original>' not in page
    assert SYSTEM in page and SECOND_SYSTEM in page
    assert report_view.read_files(archive) == before

@pytest.mark.parametrize('mode',[None,'explore'])
def test_current_archive_reason_read_preserves_original_bytes(tmp_path,mode):
    stored=LaunchDecision('stored-launch','stored-tick',CID,'selected',mode,SYSTEM)
    archive_store=Archive(tmp_path/'archive');archive_store.append(stored)
    path=archive_store.root/'launch_decisions.jsonl';before=path.read_bytes()
    [restored]=Archive(archive_store.root).iter_records(LaunchDecision)
    assert to_jsonable(restored)==json.loads(before)==to_jsonable(stored)
    value=_read(to_jsonable(restored),{})
    assert value['system_reason']==SYSTEM and value['reasoning_trace'] is None
    assert path.read_bytes()==before

def test_bound_report_uses_committed_approval_reason_without_rewriting_archive(approved):
    (adapter, evidence, candidate, selected) = approved
    adapter.archive.append(replace(evidence, tick_id=selected.tick_id))
    before = report_view.read_files(adapter.archive.root)
    report = report_view.build_view(adapter.archive.root, tick=selected.tick_id)
    detail = next((row for row in report['launch_reason_details'] if row['launch_id'] == selected.launch_id and row['candidate_id'] == candidate.candidate_id))
    assert {key: detail[key] for key in ('reasoning_trace', 'system_reason', 'reasoning_source_status')} == {'reasoning_trace': TRACE, 'system_reason': None, 'reasoning_source_status': 'matched_approval'}
    assert report_view.read_files(adapter.archive.root) == before

def test_default_report_includes_system_launch_without_llm_call_tick(archive):
    system = _current(system_reason=SYSTEM)
    system['tick_id'] = 'tranche_evaluation'
    second_system = to_jsonable(LaunchDecision(launch_id='old-display', tick_id='early', candidate_id='old-candidate', status='selected', mode='rescue', system_reason=SECOND_SYSTEM))
    rows(archive, 'launch_decisions.jsonl', [system, second_system])
    before = report_view.read_files(archive)
    report = report_view.build_view(archive)
    assert 'tranche_evaluation' not in report['available_call_ticks']
    details = {row['launch_id']: row for row in report['launch_reason_details']}
    assert details[system['launch_id']]['system_reason'] == SYSTEM
    assert details[second_system['launch_id']]['system_reason'] == SECOND_SYSTEM
    assert SYSTEM in report_view.render(report)
    selected = report_view.build_view(archive, tick='early')
    assert [row['launch_id'] for row in selected['launch_reason_details']] == ['old-display']
    assert report_view.read_files(archive) == before
