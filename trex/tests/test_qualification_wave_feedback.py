"""Wave feedback gate: guarded failures cannot become successes."""
from dataclasses import replace
import pytest

from scripts.qualify_multimethod_loop import verify_wave_feedback
from trex.schemas import ResultRecord


def batch(count=0, **changes):
    return {'tranche_evaluation_complete': True, 'valid_canonical_evaluation_complete': count,
        'incomplete': 0, 'batch_sealed': True, 'dispatch_state': 'closed',
        'eligible_final_rows': count, 'pool_evaluation_complete': False,
        'launch_evaluation_obligation': {'required_canonical_evaluations': count,
            'admitted_canonical_evaluations': count, 'outstanding_canonical_L': 0,
            'shared_outstanding_canonical_L': 0, 'terminal_incomplete_canonical_L': 0,
            'unresolved_reference_count': 0}, **changes}


def excluded(**changes):
    row = ResultRecord('copy1', ['excluded'], 'target', 'complexa_best_of_n',
         {},   .01, 'ok',
        bins={'binder_is_target_copy': '1', 'artifact_status': 'skipped_binder_is_target_copy'})
    return replace(row, **changes)


def test_measured_wave_preserves_explicit_exclusion_without_success_credit():
    result = verify_wave_feedback({'measured': batch(4), 'excluded': batch()}, [excluded()])
    assert result['canonical_count'] == 4
    assert result['batches']['excluded'] == {
        'status': 'excluded_by_existing_target_copy_guard', 'canonical_count': 0,
        'excluded_result_ids': ['copy1']}
    assert result['batches']['measured']['status'] == 'measured_canonical_feedback'


def test_all_measured_batches_keep_admitted_tranche_contract_and_unselected_tail():
    result = verify_wave_feedback({'a': batch(4), 'b': batch(8)}, [])
    assert result['canonical_count'] == 12  # no need to force unselected tails


def test_all_guarded_exclusions_still_cannot_qualify_a_wave():
    with pytest.raises(ValueError, match='wave has no complete measured'):
        verify_wave_feedback({'excluded': batch()}, [excluded()])
    with pytest.raises(ValueError, match='wave has no complete measured'):
        verify_wave_feedback({}, [])


@pytest.mark.parametrize('rows', [[], [excluded(bins={})],
    [excluded(exit_status='timeout')], [excluded(exit_status='nonzero_exit')],
    [excluded(bins={'binder_is_target_copy': '1', 'artifact_status': 'missing_structure_artifact'})],
    [excluded(bins={'binder_is_target_copy': '0', 'artifact_status': 'skipped_binder_is_target_copy'})],
    [excluded(parent_ids=['another_launch'])], [excluded(), excluded()]])
def test_unknown_failed_foreign_or_duplicate_records_do_not_qualify_exclusion(rows):
    with pytest.raises(ValueError, match='no measured feedback or verified exclusion'):
        verify_wave_feedback({'measured': batch(4), 'excluded': batch()}, rows)


@pytest.mark.parametrize('changes', [
    {'batch_sealed': False}, {'dispatch_state': 'running'}, {'eligible_final_rows': 1},
    {'launch_evaluation_obligation': {}},
    {'launch_evaluation_obligation': {'required_canonical_evaluations': 1, 'admitted_canonical_evaluations': 0}},
    {'launch_evaluation_obligation': {'required_canonical_evaluations': 0, 'admitted_canonical_evaluations': 1}}])
def test_existing_eligible_or_unsealed_or_unknown_obligation_is_not_an_exclusion(changes):
    with pytest.raises(ValueError, match='no measured feedback or verified exclusion'):
        verify_wave_feedback({'measured': batch(4), 'excluded': batch(**changes)}, [excluded()])


@pytest.mark.parametrize('field', ['outstanding_canonical_L', 'shared_outstanding_canonical_L',
    'terminal_incomplete_canonical_L', 'unresolved_reference_count'])
@pytest.mark.parametrize('subject', ['measured', 'excluded'])
def test_unresolved_or_incomplete_work_blocks_even_with_other_measured_evidence(field, subject):
    batches = {'measured': batch(4), 'excluded': batch()}
    batches[subject]['launch_evaluation_obligation'][field] = 1
    with pytest.raises(ValueError, match='incomplete canonical obligations'):
        verify_wave_feedback(batches, [excluded()])


@pytest.mark.parametrize('changes', [{'tranche_evaluation_complete': False}, {'incomplete': 1}])
def test_failed_measurement_cannot_be_hidden_by_a_successful_sibling(changes):
    with pytest.raises(ValueError, match='incomplete canonical obligations'):
        verify_wave_feedback({'good': batch(4), 'bad': batch(2, **changes)}, [])
