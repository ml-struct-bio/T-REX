"""Descriptive selection labels preserve historical bytes and exact evidence refs."""

from trex.tests.fixtures.campaign_control import bridge
from trex.schemas import LaunchDecision
from copy import deepcopy
from dataclasses import replace
import json
import time
import pytest
from trex import campaign_contract
from trex.archive import Archive
from trex.document_formats import document_schema
from trex.execution import campaign_runtime as runtime
from trex.identity import EvidenceSnapshot, RecordRef, digest
from trex.schemas import CandidateDecision, LaunchDecision, SupervisorOutput, to_jsonable
from trex.tests.fixtures.campaign_control import campaign, built, action

@pytest.mark.parametrize('old,current', [('trex.evidence-snapshot.v1', 'trex.evidence-snapshot'), ('trex.method-card-view.v1', 'trex.method-card-view')])
def test_retired_doc_kinds_are_not_converted_or_mutated(old, current):
    raw = {'schema': old, 'retained': {'value': 0.123456789}}
    before = deepcopy(raw)
    original_hash = digest(raw)
    assert document_schema(raw) == old and document_schema(raw) != current
    assert raw == before and digest(raw) == original_hash

def test_projection_has_named_kinds(campaign):
    (adapter, evidence) = campaign
    ctx = evidence.task_context
    payload = json.loads((adapter.archive.root / 'evidence_snapshots' / (ctx['snapshot_id'] + '.json')).read_text())
    assert payload['schema'] == 'trex.evidence-snapshot'
    rows = [entry['row'] for entry in payload['entries'] if entry['ref']['local_id'].startswith('method_cards:')]
    assert len(rows) == 1
    assert rows[0]['schema'] == 'trex.method-card-view'
    assert payload['snapshot_id'] == runtime.load_snapshot(adapter, ctx['snapshot_id']).snapshot_id

def test_supervisor_origin_is_clear_without_changing_selection(campaign):
    (_, evidence) = campaign
    (_, candidate) = built(evidence)
    decision = CandidateDecision(candidate_id=candidate.candidate_id, mode='explore', evidence_refs=['evidence'], global_rank=1, reasoning_trace='Measure retention of this alternative.')
    out = SupervisorOutput(valid=True, abstain=False,  fail_reason=None, mode_mixture={}, candidate_decisions=[decision], rationale='Measure uncertainty', raw_text='{}', usage={'resolved_model_status': 'verified'}, actions=[action(evidence, candidate)])
    (launches, debug) = campaign_contract.select_launches(evidence, [candidate], out, slots=1, tick_id='T-label', fallback_reason=None)
    assert len(launches) == 1
    selected = launches[0]
    assert selected.candidate_id == candidate.candidate_id
    assert selected.mode == 'explore'
    assert selected.status == 'selected'
    assert selected.system_reason is None
    assert debug['source'] == 'supervisor' and debug['policy'] == 'llm_adaptive'

def _stable_projection(campaign, monkeypatch):
    (adapter, evidence) = campaign
    fixed_time = time.time()
    monkeypatch.setattr(time, 'time', lambda : fixed_time)
    context = runtime.project(adapter, evidence, slots=2)
    path = adapter.archive.root / 'evidence_snapshots' / (context['snapshot_id'] + '.json')
    return (adapter, evidence, context, path)

def test_reprojection_rejects_changed_header_without_rewriting_existing_snapshot(campaign, monkeypatch):
    (adapter, evidence, context, path) = _stable_projection(campaign, monkeypatch)
    old = json.loads(path.read_text())
    old['schema'] = 'trex.evidence-snapshot.v1'
    path.write_text(json.dumps(old, indent=2) + '\n')
    raw = path.read_bytes()
    with pytest.raises(ValueError, match='Immutable snapshot changed'):
        runtime.project(adapter, evidence, slots=2)
    assert path.read_bytes() == raw
    assert runtime.load_snapshot(adapter, context['snapshot_id']).snapshot_id == context['snapshot_id']

@pytest.mark.parametrize('damage', ['unknown_kind', 'extra_content', 'changed_row'])
def test_changed_or_unregistered_saved_snapshot_is_still_rejected(campaign, monkeypatch, damage):
    (adapter, evidence, context, path) = _stable_projection(campaign, monkeypatch)
    data = json.loads(path.read_text())
    if damage == 'unknown_kind':
        data['schema'] = 'trex.unregistered-future-snapshot'
    elif damage == 'extra_content':
        data['unapproved_content'] = True
    else:
        data['entries'][0]['row']['unexpected_change'] = True
    path.write_text(json.dumps(data) + '\n')
    raw = path.read_bytes()
    with pytest.raises(ValueError, match='Immutable snapshot changed'):
        runtime.project(adapter, evidence, slots=2)
    assert path.read_bytes() == raw

@pytest.mark.parametrize('outer', ['trex.evidence-snapshot', 'trex.evidence-snapshot.v1'])
@pytest.mark.parametrize('inner', ['trex.method-card-view', 'trex.method-card-view.v1'])
def test_old_and_new_snapshot_rows_keep_their_own_reference_hashes(campaign, outer, inner):
    (adapter, _) = campaign
    row = {'schema': inner, 'cards': {'fixture': {'meaning': 'unchanged method data'}}}
    ref = RecordRef(adapter.origin, 'receipt', 'fixture-method-view', digest(row))
    snapshot = EvidenceSnapshot([(ref, row)])
    path = adapter.archive.root / 'evidence_snapshots' / (snapshot.snapshot_id + '.json')
    path.write_text(json.dumps({'schema': outer, 'snapshot_id': snapshot.snapshot_id, 'entries': [{'ref': ref.to_dict(), 'row': row}]}) + '\n')
    raw = path.read_bytes()
    restored = runtime.load_snapshot(adapter, snapshot.snapshot_id)
    assert restored.resolve(ref) == row and digest(restored.resolve(ref)) == ref.row_sha256
    assert path.read_bytes() == raw

@pytest.mark.parametrize('source', ['llm_adaptive', 'supervisor', 'custom_origin'])
def test_origin_remains_an_unrestricted_recorded_string(tmp_path, source):
    archive = Archive(tmp_path)
    row = LaunchDecision(launch_id='L1', tick_id='T1', candidate_id='C1', status='selected', mode=None, system_reason='Origin record')
    archive.append(row)
    path = tmp_path / 'launch_decisions.jsonl'
    raw = path.read_bytes()
    assert to_jsonable(list(archive.iter_records(LaunchDecision))[0]) == to_jsonable(row)
    assert path.read_bytes() == raw
