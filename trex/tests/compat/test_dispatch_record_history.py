"""DispatchRecords without retired copies; exact source attribution and replay.

Scenarios that differ only in the retired field are parametrized; the other tests are grouped
by field. CPU only.
"""
import inspect
import json
from dataclasses import fields
from types import SimpleNamespace

import pytest

from trex import controller, live_tick
from trex.analysis import _dispatch_trace_row, campaign_summary
from trex.archive import Archive
from trex.evidence.attribution import _infer_refilter_role_for_record
from trex.execution.worker_receipts import observe_worker, restore_dispatch_records
from trex.identity import digest
from trex.record_reconstruction import _reconstruct
from trex.schemas import ActionCandidate, DispatchRecord, ResultRecord, to_jsonable
from trex.success_criteria import is_strict_success
from trex.tests.fixtures.adaptive_timeout_and_backfill import _chain, _WorkerSlot
from trex.tests.fixtures.af2_refilter_strict_basis import _parse_audited
from trex.tests.fixtures.launch_exact_attribution import _case, BAD_LINKS
from trex.tests.fixtures.binder_aligned_report import report  # noqa: F401  synthetic audited AF2 report fixture

RETIRED_DISPATCH_FIELDS = ('supervisor_mode', 'operator_id', 'refilter_role', 'score_credit_basis')


def current_row():
    return to_jsonable(DispatchRecord('D1', 'T1', 'C1', 'started', method_family='rfd4_proteina', attempt=3, system_reason='worker started'))


# --- scenarios shared by every retired field -----------------------------------------------

@pytest.mark.parametrize('removed,rejected', [('supervisor_mode', 'explore'), ('operator_id', None),
                                              ('refilter_role', None), ('score_credit_basis', None)],
                         ids=['supervisor_mode', 'operator_id', 'refilter_role', 'score_credit_basis'])
def test_current_constructor_omits_retired_copy_alias_and_keyword(removed, rejected):
    row = DispatchRecord('D1', 'T1', 'C1', 'started')
    assert len(fields(DispatchRecord)) == 20
    assert removed not in to_jsonable(row) and (not hasattr(row, removed))
    assert removed not in inspect.signature(DispatchRecord).parameters
    with pytest.raises(TypeError):
        DispatchRecord('D2', 'T1', 'C1', 'started', **{removed: rejected})


@pytest.mark.parametrize('removed', ['supervisor_mode', 'operator_id', 'score_credit_basis'])
def test_current_trace_does_not_reintroduce_retired_copy(removed):
    projected = _dispatch_trace_row(current_row())
    assert removed not in projected
    assert projected['candidate_id'] == 'C1' and projected['status'] == 'started'
    assert projected['method_family'] == 'rfd4_proteina'


@pytest.mark.parametrize('chain_id', ['chain_operator', 'chain_role', 'chain_credit'],
                         ids=['operator_id', 'refilter_role', 'score_credit_basis'])
def test_actual_queue_start_writes_no_retired_copy_and_keeps_family_process_slot_and_candidate(tmp_path, chain_id):
    archive = Archive(tmp_path / 'archive')
    candidate = _chain(chain_id)
    archive.append(candidate)
    before = to_jsonable(candidate)
    pending = [candidate.candidate_id]
    output = archive.root / 'worker_outputs' / 'launch'
    output.mkdir(parents=True)
    slot = _WorkerSlot(slot_id=0, gpu_id='1')
    count = controller._dispatch_pending_to_free_slots([slot], pending, {candidate.candidate_id: candidate}, archive=archive, target=None, target_pdb=None, archive_root=archive.root, round_id=1, dispatch_fn=lambda *a, **kw: (SimpleNamespace(pid=424242), output, '', ''), dispatch_retries={})
    (record,) = list(archive.iter_records(DispatchRecord))
    raw = to_jsonable(record)
    assert count == 1 and (not pending) and (raw['status'] == 'started')
    assert not set(RETIRED_DISPATCH_FIELDS) & set(raw)
    assert raw['method_family'] == candidate.method_family
    assert raw['worker_slot'] == '0' and raw['gpu_id'] == '1'
    assert raw['worker_process']['pid'] == 424242
    assert to_jsonable(candidate) == before

# --- supervisor mode -----------------------------------------------------------

@pytest.mark.parametrize('kind', ['exact', 'same_selection_round', *BAD_LINKS])
def test_online_offline_mode_attribution_agrees_and_never_loses_started_results_or_cost(tmp_path, kind):
    (candidate, launches, dispatch, _) = _case(kind)
    archive = Archive(tmp_path / 'archive')
    archive.append(candidate)
    for launch in launches:
        archive.append(launch)
    raw = to_jsonable(dispatch)
    raw.pop('supervisor_mode', None)
    archive.append(_reconstruct(DispatchRecord, raw))
    result = {'result_id': 'R1', 'method_family': candidate.method_family, 'gpu_h': 0.25, 'exit_status': 'ok', 'parent_ids': [candidate.candidate_id]}
    (archive.root / 'result_records.jsonl').write_text(json.dumps(result) + '\n')
    before = (archive.root / 'dispatch_records.jsonl').read_bytes()
    summary = campaign_summary(archive.root)
    live = live_tick._execution_realization_summary([candidate], launches, list(archive.iter_records(DispatchRecord)), [], recent_started_window_k=4)["mode_summary"]
    expected = {k: v for (k, v) in live['started_by_mode'].items() if v}
    assert summary['started_by_mode'] == expected
    assert summary['dispatch_status'] == {'started': 1} and summary['records']['results'] == 1
    assert summary['started_by_family'] == {candidate.method_family: 1}
    assert json.loads((archive.root / 'result_records.jsonl').read_text())['gpu_h'] == 0.25
    assert (archive.root / 'dispatch_records.jsonl').read_bytes() == before

def test_live_and_analysis_use_one_exact_source_reader():
    from trex import dispatch_outcomes
    assert live_tick._unambiguous_launch_index is getattr(dispatch_outcomes, 'unambiguous_launch_index', None)
    assert live_tick._resolve_dispatch_launch is getattr(dispatch_outcomes, 'resolve_dispatch_launch', None)

@pytest.mark.parametrize('mode,expected', [(None, None), ('', None), (False, None), ([], None), ({}, None), ('required_assessment', 'required_assessment')])
def test_raw_selection_mode_is_unavailable_when_malformed_without_losing_identity(mode, expected):
    from trex.dispatch_outcomes import dispatch_mode, unambiguous_launch_index, resolve_dispatch_launch
    source = {'launch_id': 'L1', 'candidate_id': 'C1', 'status': 'selected', 'mode': mode}
    row = {'candidate_id': 'C1', 'launch_id': 'L1', 'status': 'started'}
    index = unambiguous_launch_index([source])
    assert resolve_dispatch_launch(row, index) is source
    assert dispatch_mode(row, index) == expected
    assert source['mode'] == mode and row['status'] == 'started'

@pytest.mark.parametrize('bad_id', [[], {}, True, None, ''])
def test_malformed_raw_source_link_stays_unknown_and_never_borrows_latest(bad_id):
    from trex.dispatch_outcomes import dispatch_mode, unambiguous_launch_index
    source = {'launch_id': 'L1', 'candidate_id': 'C1', 'status': 'selected', 'mode': 'explore'}
    row = {'candidate_id': 'C1', 'launch_id': bad_id, 'status': 'started'}
    assert dispatch_mode(row, unambiguous_launch_index([source])) is None
    assert row['launch_id'] == bad_id and row['status'] == 'started'

@pytest.mark.parametrize('family,role',[('rfd4_proteina',None),('structure_refilter','canonical_score_conversion'),('structure_refilter','parent_model_refold')])
def test_current_worker_receipt_restores_exact_dispatch_once(tmp_path,family,role):
    archive = Archive(tmp_path / 'archive')
    candidate = ActionCandidate('C1', [], None, family, {}, refilter_role=role)
    archive.append(candidate)
    output = archive.root / 'worker_outputs' / 'launch'
    output.mkdir(parents=True)
    from trex.schemas import WorkerProcessIdentity
    raw = to_jsonable(DispatchRecord('D1','T1','C1','started',launch_id='L-exact',
        method_family=family,attempt=3,system_reason='Exact current worker start',
        worker_process=WorkerProcessIdentity(pid=4321,start_ticks=987654,host='nodeA',slurm_job_id='100')))
    raw.update(worker_started_at=100.0, output_dir=str(output), worker_slot='0', gpu_id='1')
    slot = SimpleNamespace(proc=SimpleNamespace(), cand=candidate, out_dir=output, launched_at=100.0, tick_id='T1', slot_id=0, gpu_id='1', dispatch_record=_reconstruct(DispatchRecord, raw))
    observe_worker(slot, now=160.0, return_code=0)
    path = output / 'trex_worker_state.json'
    before = path.read_bytes()
    assert json.loads(before)['dispatch_record'] == raw
    restore_dispatch_records(archive)
    restore_dispatch_records(archive)
    (restored,) = list(archive.iter_records(DispatchRecord))
    assert to_jsonable(restored) == raw and path.read_bytes() == before

# --- refilter role -------------------------------------------------------------

@pytest.mark.parametrize('cid,role,credit', [('chain_score', 'canonical_score_conversion', 'official_score_conversion'), ('recheck', 'parent_model_refold', 'advisory_refold_only'), ('chain_legacy', None, 'official_score_conversion'), ('recheck_legacy', None, 'advisory_refold_only')])
def test_metadata_omits_only_dispatch_copy_without_mutating_candidate_or_credit(cid, role, credit, monkeypatch):
    candidate = ActionCandidate(cid, [], 'R-parent', 'structure_refilter', {}, refilter_role=role)
    before = to_jsonable(candidate)
    before_hash = digest(before)
    metadata = controller._dispatch_record_metadata(cand=candidate)
    assert set(metadata) == {'method_family'}
    assert metadata['method_family'] == 'structure_refilter'
    from trex import supervisor
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    supervisor._candidate_for_prompt(candidate)
    assert candidate.refilter_role == role and to_jsonable(candidate) == before and (digest(to_jsonable(candidate)) == before_hash)

@pytest.mark.parametrize('role', ['canonical_score_conversion', 'parent_model_refold'])
def test_result_role_remains_available_without_a_dispatch_copy_or_candidate(tmp_path, role):
    result = ResultRecord(result_id='R1', parent_ids=['C1'], target_id='T', method_family='structure_refilter',  metrics={},   gpu_h=0.25, exit_status='ok', artifacts={}, bins={'refilter_role': role})
    before = to_jsonable(result)
    assert _infer_refilter_role_for_record(result) == role
    archive = Archive(tmp_path / 'archive')
    archive.append(result)
    (restored,) = list(archive.iter_records(ResultRecord))
    assert restored.bins['refilter_role'] == role and restored.gpu_h == 0.25 and (to_jsonable(restored) == before)

# --- score credit --------------------------------------------------------------

@pytest.mark.parametrize('candidate', [None, ActionCandidate('C1', [], None, 'rfd4_proteina', {}), ActionCandidate('C2', [], 'R1', 'structure_refilter', {}, refilter_role='parent_model_refold')], ids=['unknown', 'generator', 'advisory'])
def test_new_metadata_keeps_method_without_any_credit_declaration(candidate):
    before = to_jsonable(candidate) if candidate is not None else None
    metadata = controller._dispatch_record_metadata(cand=candidate)
    assert metadata == {'method_family': candidate.method_family if candidate is not None else None}
    assert (to_jsonable(candidate) if candidate is not None else None) == before

def test_writer_only_helper_is_removed():
    assert not hasattr(controller, '_score_credit_basis_for_candidate')

@pytest.mark.parametrize('role,strict', [('canonical_score_conversion', True), ('parent_model_refold', False)])
def test_actual_parser_strict_and_advisory_measurements_need_no_dispatch_label(tmp_path, report, structural_campaign_profile, role, strict):
    # The campaign parser branch: the same audited AF2 report under the two refilter roles.
    result = _parse_audited(tmp_path, report, role)
    assert is_strict_success(result.metrics) is strict
    assert result.bins['refilter_role'] == role
    assert result.bins['af2_strict_basis'] == ('canonical' if strict else 'advisory_refold')
    assert ('pLDDT' in result.metrics) is strict
    if not strict:
        assert result.metrics['refold_pLDDT'] == pytest.approx(95.0)  # audited float32 pLDDT array
