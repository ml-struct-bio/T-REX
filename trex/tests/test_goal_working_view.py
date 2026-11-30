from copy import deepcopy
from trex.goal_working_view import select
from trex.context_profiles import GOAL_CONTEXT

from trex.tests.fixtures.goal_working_view import row, body  # noqa: F401


def test_goal_details_preserve_counterexample_protected_and_route_coverage():
    rows = [row(i) for i in range(8)] + [row(8, family='new_generator')]
    rows[3]['display_reason'] = 'active_question_dependency'
    value = body(rows)
    before = deepcopy(value)
    receipt = select(value)
    assert receipt['detailed'] == 4
    assert [r['ref']['local_id'] for r in value['task_context']['input_rows'] if not r.get('stub')] == ['0', '3', '7', '8']
    assert value['evidence'] == before['evidence']
    assert [r['ref'] for r in value['task_context']['input_rows']] == [r['ref'] for r in rows]
    from trex.decision_dependencies import _visible_rows
    assert list(_visible_rows(value)) == list(_visible_rows(before))
    assert 'history-4' in repr(value)

def test_middle_strict_unknown_clusters_and_status_distinctions():
    rows = [row(i) for i in range(6)]
    rows[2] = row(2, 'strict', foldseek_su='middle_success')
    rows.extend([row(7, 'strict'), row(8, 'strict'), row(9, 'pending'), row(10, 'failed')])
    value = body(rows)
    select(value)
    ids = {r['ref']['local_id'] for r in value['task_context']['input_rows']}
    assert {'2', '7', '8', '9', '10'} <= ids
    assert value['evidence'] == {'all_history_SU': 3, 'recent_SU': 0, 'pending': 8}

def test_no_index_or_other_profile_never_hides_rows():
    for profile in ('legacy', 'shared_evidence'):
        value = body([row(i) for i in range(8)])
        value['task_context']['context_efficiency_profile'] = profile
        before = deepcopy(value)
        assert select(value) is None and value == before
    value = body([row(i) for i in range(8)])
    del value['task_context']['input_row_index']
    before = deepcopy(value)
    assert select(value) is None and value == before

def test_current_candidate_baseline_kept_before_model_choice():
    rows = [row(i) for i in range(8)]
    value = body(rows)
    value['candidates'] = [{'intent_contract': {'comparison_refs': [rows[3]['ref']]}}]
    select(value)
    assert value['task_context']['input_rows'][3] == rows[3]
    assert not value['task_context']['input_rows'][3].get('stub')

def test_shared_scope_and_explicit_null_remain_distinct():
    from trex.decision_dependencies import _visible_rows
    value = body([row(i) for i in range(8)])
    value['task_context']['input_row_coverage']['common_bins'] = {'canonical_evaluation_class': 'canonical', 'observation_profile': 'canonical_af2_binder_aligned'}
    value['task_context']['input_rows'][3]['bins']['observation_profile'] = None
    before = deepcopy(value)
    select(value)
    assert list(_visible_rows(value)) == list(_visible_rows(before))

def test_prepacked_axis_reference_is_not_interpreted_as_measurements():
    value = body([row(i) for i in range(8)])
    value['task_context']['input_rows'][3]['structural_progress']['axes'] = 'input:evidence.axis_stats'
    original = deepcopy(value['task_context']['input_rows'][3])
    select(value)
    assert value['task_context']['input_rows'][3] == original
