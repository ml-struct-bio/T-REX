"""Current publication record contracts, real archive reopening and strict shape checks."""
from trex.tests.fixtures.archive_views import append_all, active_hypotheses
from copy import deepcopy
from dataclasses import fields, is_dataclass, replace
import json
import pytest
from trex import schemas
from trex.archive import Archive, RECORD_FILES
from trex.archive_schema import archive_layout
from trex.identity import RecordRef, archive_uuid, digest
from trex.record_reconstruction import _reconstruct
from trex.schemas import ActionCandidate, AliasedHypothesisCard, CandidateDecision, DispatchRecord, EvidenceSummary, HypothesisCard, LaunchDecision, LLMCallRecord,  ResultRecord, RouteValueSummary, SupervisorDecision, TargetConstraint, WorkerProcessIdentity, to_jsonable
TARGET = 'target_A'
ARCHIVE_ID = '00000000-0000-4000-8000-000000000001'
TICK = 'tick_000007'


def _evidence():
    return EvidenceSummary(tick_id=TICK, target_id=TARGET, target_class='protein', elapsed_wall_h=1.25, remaining_wall_h=10.75, completed_children=1, pending_children=0, recorded_gpu_h_total=0.75, recent_allocated_worker_gpu_h=0.75, strict_count=1,  run_su_count=1, run_su_count_delta=1, su_per_gpu_h_recent=1 / 0.75, duplicate_fraction=0.0, top_bin_share=1.0, axis_stats={}, joint_patterns=[], near_miss_count=0,      state_label='productive', design_examples=[])

def _rows():
    hypothesis = HypothesisCard('H1', 7, 'Compare a lower-noise redesign with its parent.', ['R0'], proposals=[{'method_family': 'proteinmpnn', 'config_delta': {'temperature': 0.1}}])
    alias = AliasedHypothesisCard('HA', 7, 'Preserve the exact referenced strategy.', ['R0'], reference_origin={'archive_id': ARCHIVE_ID, 'source_ref': {'archive_id': ARCHIVE_ID, 'kind': 'result', 'local_id': 'R0', 'row_sha256': '0' * 64}})
    ref = RecordRef(ARCHIVE_ID, 'hypothesis', 'H1', digest(to_jsonable(hypothesis)))
    candidate = ActionCandidate('C1', [ref], 'R0', 'proteinmpnn', {'temperature': 0.1})
    review = CandidateDecision('C1', 'rescue', ['R0'], 1, 'The parent is available; compare a lower-noise redesign.')
    supervisor = SupervisorDecision(TICK, {'exploit': 0.0, 'rescue': 1.0, 'explore': 0.0}, [review], [], False, 'Prioritize the parent comparison.', )
    launch = LaunchDecision('L1', TICK, 'C1', 'selected', 'rescue', None)
    dispatch = DispatchRecord('D1', TICK, 'C1', 'started', launch_id='L1', worker_slot='worker_1', gpu_id='1', output_dir='outputs/C1', parent_result_id='R0', parent_pdb_path='outputs/R0/complex.pdb', method_family='proteinmpnn', worker_started_at=10.5, worker_process={'pid': 4321, 'host': 'fixture-node'}, system_reason='worker started')
    result = ResultRecord('R1', ['C1', 'R0'], TARGET, 'proteinmpnn',  {'pLDDT': 92.0, 'iPAE': 0.2, 'binder_scRMSD': 1.1},   0.5, 'ok', tick_id=TICK)
    call = LLMCallRecord(call_id='call1', tick_id=TICK, role='supervisor', model='fixture', model_digest=None, prompt_hash='1' * 64, latency_s=0.25, tokens_in=10, tokens_out=5, parse_status='ok',  abstain=False, fallback_triggered=False)
    return {'hypothesis': hypothesis, 'alias': alias, 'candidate': candidate, 'review': review, 'supervisor': supervisor, 'launch': launch, 'dispatch': dispatch, 'result': result, 'evidence': _evidence(), 'call': call}

@pytest.mark.parametrize('name', ['hypothesis', 'alias', 'candidate', 'review', 'supervisor', 'launch', 'dispatch', 'result', 'evidence', 'call'])
def test_canonical_roundtrip_keeps_facts_and_nested_record_types(name):
    row = _rows()[name]
    raw = to_jsonable(row)
    rebuilt = _reconstruct(type(row), deepcopy(raw))
    assert type(rebuilt) is type(row)
    assert to_jsonable(rebuilt) == raw
    assert digest(to_jsonable(rebuilt)) == digest(raw)
    if name == 'supervisor':
        assert type(rebuilt.candidate_decisions[0]) is CandidateDecision
        assert isinstance(rebuilt.candidate_decisions[0].reasoning_trace, str)
    if name == 'candidate':
        assert type(rebuilt.hypothesis_refs[0]) is RecordRef

def test_actual_archive_graph_reopens_with_exact_superseded_source_ids_hashes_and_cost(tmp_path):
    from trex.candidate_hypotheses import hypothesis_ref, resolve_hypothesis_ref
    campaign = tmp_path / 'campaign'
    campaign.mkdir()
    target = TargetConstraint(TARGET, 'protein', hotspots=['A12'], chain_ids=['A'])
    (campaign / 'target_constraint.json').write_text(json.dumps(to_jsonable(target)))
    archive = Archive(campaign / 'archive')
    origin = archive_uuid(archive.root, create=True)
    rows = _rows()
    parent = ResultRecord('R0', [], TARGET, 'rfd4_proteina',  {},   0.25, 'ok', tick_id='tick_000006')
    ref = hypothesis_ref(rows['hypothesis'], archive_id=origin)
    candidate = replace(rows['candidate'], hypothesis_refs=[ref])
    append_all(archive, [target, parent, rows['hypothesis'], rows['alias'], candidate, rows['supervisor'], rows['launch'], rows['dispatch'], rows['result'], rows['evidence'], rows['call']])
    revised = replace(rows['hypothesis'], description='A later interpretation of the same logical hypothesis.')
    archive.append(revised)
    original_bytes = {path.name: path.read_bytes() for path in archive.root.glob('*.jsonl')}
    reopened = Archive(archive.root)
    (current_candidate,) = list(reopened.iter_records(ActionCandidate))
    assert current_candidate.hypothesis_refs == [ref]
    exact = resolve_hypothesis_ref(reopened, current_candidate.hypothesis_refs[0])
    assert to_jsonable(exact) == to_jsonable(rows['hypothesis'])
    assert digest(to_jsonable(exact)) == ref.row_sha256
    current_cards = active_hypotheses(reopened, target_id=TARGET, limit=None)
    assert current_cards[0].description == revised.description
    assert {card.hypothesis_id for card in current_cards} == {'H1', 'HA'}
    source_cards = list(reopened.iter_records(HypothesisCard))
    assert len(source_cards) == 3 and type(source_cards[1]) is AliasedHypothesisCard
    (decision,) = list(reopened.iter_records(SupervisorDecision))
    (launch,) = list(reopened.iter_records(LaunchDecision))
    (dispatch,) = list(reopened.iter_records(DispatchRecord))
    results = list(reopened.iter_records(ResultRecord))
    assert decision.candidate_decisions[0].candidate_id == candidate.candidate_id
    assert launch.candidate_id == candidate.candidate_id
    assert dispatch.launch_id == launch.launch_id and dispatch.candidate_id == candidate.candidate_id
    assert results[-1].parent_ids == [candidate.candidate_id, candidate.parent_result_id]
    assert sum((result.gpu_h for result in results)) == 0.75
    assert dispatch.worker_process == {'pid': 4321, 'host': 'fixture-node'}
    assert list(reopened.iter_records(LLMCallRecord))[0].call_id == 'call1'
    assert to_jsonable(list(reopened.iter_records(EvidenceSummary))[0]) == to_jsonable(rows['evidence'])
    assert reopened.read_skip_counts() == {}
    assert {path.name: path.read_bytes() for path in archive.root.glob('*.jsonl')} == original_bytes

@pytest.mark.parametrize('name', ['hypothesis', 'alias', 'candidate', 'review', 'supervisor', 'launch', 'dispatch', 'result', 'evidence', 'call'])
def test_unknown_fields_never_disappear_during_reconstruction(name):
    row = _rows()[name]
    raw = to_jsonable(row)
    raw['unrecognized_record_field'] = 'must not be discarded'
    with pytest.raises((TypeError, ValueError)):
        _reconstruct(type(row), raw)

@pytest.mark.parametrize('name,key,value', [('hypothesis', 'claim', 'retired prose'), ('hypothesis', 'rationale', 'retired rationale'), ('hypothesis', 'target_id', TARGET), ('hypothesis', 'ttl_ticks', 10), ('hypothesis', 'mode_affinity', {'explore': 1.0}), ('hypothesis', 'primary_comparison_ref', None), ('candidate', 'hypothesis_ids', ['H1']), ('candidate', 'operator_id', 'retired_operator'), ('candidate', 'feasibility', None), ('candidate', 'baseline_result_id', None), ('candidate', 'expected_signal', 'retired copy'), ('review', 'expected_signal', 'retired copy'), ('review', 'stop_or_downgrade_if', 'retired condition'), ('review', 'why', 'retired reason'), ('launch', 'why', 'retired generic reason'), ('launch', 'resource_class_concrete', {'mode': 'rescue'}), ('launch', 'fallback', False), ('launch', 'is_control', False), ('dispatch', 'why', 'retired reason'), ('dispatch', 'worker_pid', 4321), ('dispatch', 'score_credit_basis', 'retired label'), ('dispatch', 'supervisor_mode', 'rescue'), ('dispatch', 'refilter_role', 'canonical_score_conversion'), ('evidence', 'schema_version', 'retired version'), ('evidence', 'complexa_refinement_cost', {}), ('evidence', 'objective_standing', {}), ('call', 'schema_version', 'retired version'), ('result', 'backend_family', 'retired family copy')])
def test_historical_record_fields_are_rejected_instead_of_selected_or_upgraded(name, key, value):
    row = _rows()[name]
    raw = to_jsonable(row)
    raw[key] = value
    with pytest.raises((TypeError, ValueError)):
        _reconstruct(type(row), raw)

def test_nested_supervisor_review_rejects_retired_expected_signal_without_silent_loss():
    raw = to_jsonable(_rows()['supervisor'])
    raw['candidate_decisions'][0]['expected_signal'] = 'old separate expectation'
    with pytest.raises((TypeError, ValueError)):
        _reconstruct(SupervisorDecision, raw)

@pytest.mark.parametrize('identity', [None, {}, {'pid': 4321}, {'pid': 4321, 'start_ticks': None, 'host': None, 'slurm_job_id': 'job1'}])
def test_current_partial_and_null_worker_facts_retain_exact_nested_values(identity):
    raw = to_jsonable(replace(_rows()['dispatch'], worker_process=identity))
    restored = _reconstruct(DispatchRecord, deepcopy(raw))
    assert to_jsonable(restored)['worker_process'] == identity
    assert not hasattr(restored, '_recorded_field_names')

@pytest.mark.parametrize('diagnostic', [None, {}, {'measured_gpu_h': 0.5}])
def test_explicit_current_diagnostic_null_empty_and_known_values_are_distinct(diagnostic):
    raw = to_jsonable(_evidence())
    raw['execution_realization'] = {'by_family': {'proteinmpnn': {'runtime_diagnostics': diagnostic}}}
    restored = _reconstruct(EvidenceSummary, deepcopy(raw))
    assert to_jsonable(restored)['execution_realization']['by_family']['proteinmpnn']['runtime_diagnostics'] == diagnostic
    assert 'runtime_diagnostics' not in to_jsonable(_evidence())['execution_realization'].get('by_family', {}).get('proteinmpnn', {})

def test_public_schema_has_no_historical_record_classes_or_old_projection_apis():
    obsolete_classes = [name for (name, value) in vars(schemas).items() if isinstance(value, type) and is_dataclass(value) and ('Legacy' in name or name.startswith(('Part1', 'Part2', 'Part3', 'Part4')))]
    assert obsolete_classes == []
    for name in ('action_candidate_record_type', 'candidate_decision_record_type', 'evidence_summary_record_type', 'llm_call_record_type', 'launch_decision_record_type', 'dispatch_record_type', 'hypothesis_has_lifecycle', 'is_current_hypothesis', 'hypothesis_question', 'hypothesis_rationale', 'hypothesis_expected_information'):
        assert not hasattr(schemas, name), name
    assert not hasattr(_rows()['candidate'], 'hypothesis_ids')
    assert schemas.HYPOTHESIS_RECORD_TYPES == (HypothesisCard, AliasedHypothesisCard)
    assert schemas.hypothesis_description(_rows()['hypothesis']) == _rows()['hypothesis'].description
    assert schemas.launch_status_is_selected('selected')
    assert not schemas.launch_status_is_selected('launched')
    names = {item.name for item in fields(RouteValueSummary)}
    assert {'record_recent_new_su', 'record_recent_route_gpu_h', 'record_recent_new_su_per_route_gpu_h', 'new_su_per_route_gpu_h'} <= names
    assert not names & {'new_su_recent', 'recent_route_gpu_h', 'recent_new_su_per_route_gpu_h'}

def test_layout_describes_only_current_fields_nested_records_and_exact_joins():
    layout = archive_layout()
    by_file = {stream['file_name']: stream for stream in layout['streams']}
    for (record_type, file_name) in RECORD_FILES.items():
        assert [field['name'] for field in by_file[file_name]['fields']] == [item.name for item in fields(record_type)]
    assert by_file['supervisor_decisions.jsonl']['nested_records']['candidate_decisions']['fields']
    assert by_file['dispatch_records.jsonl']['nested_records']['worker_process']['fields']
    assert by_file['hypothesis_cards.jsonl']['alias_fields']

    def keys(value):
        if isinstance(value, dict):
            for (key, child) in value.items():
                yield key
                yield from keys(child)
        elif isinstance(value, list):
            for child in value:
                yield from keys(child)
    assert not any((key.startswith(('legacy', 'part1', 'part2', 'part3', 'part4')) or key in {'format_discriminator', 'schema_version'} for key in keys(layout)))
    assert not any((link['source_field'] == 'baseline_result_id' for link in layout['relationships']))
    assert 'baseline_result_id' not in by_file['action_candidates.jsonl']['join_keys']

@pytest.mark.parametrize('name,retired_field', [('hypothesis', 'claim'), ('candidate', 'expected_signal'), ('review', 'expected_signal'), ('launch', 'why'), ('dispatch', 'worker_pid'), ('evidence', 'objective_standing'), ('call', 'schema_version'), ('result', 'backend_family')])
def test_archive_refuses_a_complete_incompatible_row_with_file_and_line_context(tmp_path, name, retired_field):
    import re
    archive = Archive(tmp_path / 'archive', target_id=TARGET)
    row = _rows()[name]
    if name == 'review':
        row = _rows()['supervisor']
    archive.append(row)
    path = archive.root / RECORD_FILES[type(row)]
    raw = to_jsonable(row)
    if name == 'review':
        raw['candidate_decisions'][0][retired_field] = 'unsupported separate expectation'
    else:
        raw[retired_field] = 'unsupported recorded field'
    with path.open('a') as handle:
        handle.write(json.dumps(raw) + '\n')
    original = path.read_bytes()
    reopened = Archive(archive.root, target_id=TARGET)
    with pytest.raises(ValueError) as error:
        list(reopened.iter_records(type(row)))
    message = str(error.value)
    assert path.name in message
    assert re.search('(:2\\b|line\\s+2\\b)', message), message
    assert path.read_bytes() == original

def test_archive_still_reads_a_current_row_before_an_interrupted_json_tail(tmp_path):
    archive = Archive(tmp_path / 'archive')
    row = _rows()['result']
    archive.append(row)
    path = archive.root / RECORD_FILES[type(row)]
    with path.open('ab') as handle:
        handle.write(b'{"interrupted":')
    raw = path.read_bytes()
    reopened = Archive(archive.root)
    assert [to_jsonable(record) for record in reopened.iter_records(type(row))] == [to_jsonable(row)]
    assert reopened.read_skip_counts() == {'result_records.jsonl:json_decode': 1}
    assert path.read_bytes() == raw


@pytest.mark.parametrize("removed", ["global_new_strict", "state_classifier_profile", "dispatch_realization", "examples", "exemplars", "strategy_feedback", "method_health", "metric_availability", "strict_per_su_total", "strict_duplicate_collapse_signal", "state_label_profile", "task_portfolio"])
def test_evidence_has_single_su_and_diversity_owners(removed, tmp_path):
    evidence = replace(_evidence(), run_su_count=4, run_su_count_delta=1,
        strict_count=12, structural_diversity_profile="tm_score_0_6",
         recorded_gpu_h_total=5.,
        allocated_worker_gpu_h_total=8., charged_gpu_h_total=10.)
    raw = to_jsonable(evidence)
    assert removed not in raw and not hasattr(evidence, removed)
    assert raw["run_su_count"] == 4 and raw["run_su_count_delta"] == 1
    assert raw["strict_count"] == 12
    assert raw["structural_diversity_profile"] == "tm_score_0_6"
    assert [raw[k] for k in ("recorded_gpu_h_total", "allocated_worker_gpu_h_total",
                             "charged_gpu_h_total")] == [5., 8., 10.]
    archive = Archive(tmp_path / "single-evidence-owner")
    archive.append(evidence)
    original = (archive.root / "evidence_summaries.jsonl").read_bytes()
    restored, = Archive(archive.root).iter_records(EvidenceSummary)
    assert to_jsonable(restored) == raw
    assert (archive.root / "evidence_summaries.jsonl").read_bytes() == original
    invalid = {**raw, removed: 4 if removed == "global_new_strict" else "tm_score_0_6"}
    with pytest.raises((TypeError, ValueError)):
        _reconstruct(EvidenceSummary, invalid)
