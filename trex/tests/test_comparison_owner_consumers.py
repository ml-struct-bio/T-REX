"""Scoped comparison projections preserve consumer behavior and execution identity.

CPU synthetic records exercise actual prompt, feedback, lifecycle and dependency
boundaries. No predictor, provider, worker or GPU execution is invoked.
"""
from copy import deepcopy
from dataclasses import replace
import json
import pytest
from trex import decision_dependencies as dep, supervisor
from trex.analysis import validate_archive
from trex.archive import Archive
from trex.candidate_comparisons import result_ref
from trex.candidate_hypotheses import hypothesis_ref
from trex.diagnosis_outcome import compute_diagnosis_outcomes
from trex.identity import RecordRef, archive_uuid, digest
from trex.output_compaction import adapt_supervisor
from trex.schemas import ActionCandidate, ResultRecord, to_jsonable
from trex.tests.fixtures.output_compaction import compact_output
ORIGIN = '11111111-1111-4111-8111-111111111111'
FOREIGN = '22222222-2222-4222-8222-222222222222'

def ref(local_id='comparison-B', *, origin=ORIGIN):
    return RecordRef(origin, 'result', local_id, 'a' * 64)

def candidate(*, origin=ORIGIN, contract=None, parent='input-A'):
    return ActionCandidate('c1', [], parent, 'proteinmpnn_redesign', {'num_sequences': 2}, intent_contract={'primary_comparison_ref': ref(origin=origin).to_dict()} if contract is None else contract)

@pytest.mark.parametrize('scope,comparison_origin,expected', [(ORIGIN, ORIGIN, 'comparison-B'), (None, ORIGIN, None), (ORIGIN, FOREIGN, None), (FOREIGN, FOREIGN, 'comparison-B')])
def test_prompt_and_restored_display_use_only_explicit_archive_scope(monkeypatch, scope, comparison_origin, expected):
    # The current (only) candidate renderer: an empty EvidenceSummary with the same scope.
    from trex.tests.fixtures.planner_parsing import _empty_evidence
    action = candidate(origin=comparison_origin)
    before = to_jsonable(action)
    evidence = replace(_empty_evidence(), task_context={'archive_id': scope})
    prompt = supervisor._candidate_for_prompt(action, evidence=evidence)
    raw = compact_output(action.candidate_id)
    original = deepcopy(raw)
    (adapted, receipt) = adapt_supervisor(raw, {action.candidate_id: action}, archive_id=scope)
    assert adapted == raw
    assert receipt['derived_fields'] == []
    assert 'what' not in adapted['candidate_decisions'][0]
    assert prompt['baseline_result_id'] == expected
    assert prompt['parent_result_id'] == 'input-A'
    assert prompt['config_delta'] == action.config_delta
    assert receipt['raw_parsed_sha256'] == digest(raw)
    assert raw == original and to_jsonable(action) == before
    assert 'baseline_result_id' not in before



def record(rid, parents=(), **metrics):
    from trex.output_parsers.native_metrics import native_diagnostics
    metrics = dict(metrics)
    if 'ipTM' in metrics:
        metrics.update(native_diagnostics('complexa_beam', {'ipTM': metrics.pop('ipTM')}))
    return ResultRecord(rid, list(parents), 't', 'complexa_beam',  metrics,   0.1, 'ok', {})

@pytest.mark.parametrize('scope,origin,expected', [(ORIGIN, ORIGIN, True), (None, ORIGIN, False), (ORIGIN, FOREIGN, False)])
def test_diagnosis_uses_typed_comparator_without_turning_it_into_execution_parent(scope, origin, expected):
    baseline = record('comparison-B', pLDDT=92.0, iPAE=0.2, binder_scRMSD=1.2, ipTM=0.65)
    child = record('child', ['c1'], pLDDT=93.0, iPAE=0.18, binder_scRMSD=1.1, ipTM=0.85)
    action = candidate(origin=origin, parent=None)
    before = to_jsonable(action)
    actual = compute_diagnosis_outcomes([baseline, child], spawning_actions={'child': action}, archive_id=scope)
    if expected:
        assert actual['ipTM']['attempts'] == actual['ipTM']['improved'] == actual['ipTM']['unique_su'] == 1
    else:
        assert actual == {}
    assert to_jsonable(action) == before and action.parent_result_id is None

def dependency_case(action):
    row = {'ref': ref().to_dict(), 'metrics': {'pLDDT': 91.0}, 'bins': {'evaluation_status': 'complete'}}
    context = {'archive_id': ORIGIN, 'snapshot_id': digest('snapshot'), 'input_rows': [row]}
    obj = {'candidate_decisions': [{'candidate_id': action.candidate_id}], 'actions': [{'action': 'continue', 'subject_ref': {'kind': 'candidate', 'local_id': action.candidate_id}}]}
    return dep.assess(obj, role='supervisor', context=context, payload=json.dumps({'task_context': {'input_rows': []}}), candidates=[action])

def test_new_system_comparison_metadata_does_not_add_proposal_evidence_gate():
    system = candidate(parent='generator-P')
    actual = dependency_case(system)
    assert all((item['eligible'] and (not item['required']) for item in actual['proposals']))
    assert system.intent_contract['primary_comparison_ref'] == ref().to_dict()

@pytest.mark.parametrize('marker', ['snapshot_id', 'execution_parent_ref'])
def test_new_planning_marker_preserves_existing_comparison_evidence_requirement(marker):
    contract = {'primary_comparison_ref': ref().to_dict(), 'description': 'Stored source remains authoritative', marker: 'snapshot' if marker == 'snapshot_id' else ref('input-A').to_dict()}
    result = dependency_case(candidate(contract=contract))
    assert all((not item['eligible'] for item in result['proposals']))
    assert all(({ref_['ref']['local_id'] for ref_ in item['required']} == {'comparison-B'} for item in result['proposals']))



@pytest.mark.parametrize('foreign', [False, True])
def test_validator_checks_local_baseline_ids_only_in_registered_archive_scope(tmp_path, foreign):
    root = tmp_path / 'archive'
    archive = Archive(root)
    origin = archive_uuid(root, create=True)
    comparison = ref('unrecorded-B', origin=FOREIGN if foreign else origin)
    action = candidate(contract={'primary_comparison_ref': comparison.to_dict()}, parent=None)
    archive.append(action)
    before = (root / 'action_candidates.jsonl').read_bytes()
    report = validate_archive(root)
    matches = [warning for warning in report['warnings'] if 'baseline_result_id' in warning and 'unrecorded-B' in warning]
    assert bool(matches) is (not foreign)
    assert report['typed_record_counts']['action_candidates.jsonl'] == 1
    assert (root / 'action_candidates.jsonl').read_bytes() == before

def test_validator_does_not_register_origin_to_guess_new_comparator_scope(tmp_path):
    root = tmp_path / 'archive'
    archive = Archive(root)
    archive.append(candidate(parent=None))
    assert not (root / 'archive_identity.json').exists()
    report = validate_archive(root)
    assert not (root / 'archive_identity.json').exists()
    assert not any(('baseline_result_id' in warning and 'comparison-B' in warning for warning in report['warnings']))
