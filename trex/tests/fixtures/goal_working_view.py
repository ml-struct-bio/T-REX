"""Fixtures and helpers that ``test_goal_working_view.py`` shares with other test modules."""

from trex.context_profiles import GOAL_CONTEXT


def row(i, state='valid_nonstrict', family='mpnn', **bins):
    return {'ref': {'archive_id': '00000000-0000-0000-0000-000000000001', 'kind': 'result', 'local_id': str(i), 'row_sha256': str(i).zfill(64)}, 'family': family, 'bins': {'evaluation_status': state, **bins}, 'metrics': {'pLDDT': 90, 'iPAE': 0.24 + i / 100, 'binder_scRMSD': 1}, 'structural_progress': {'status': state, 'axes': {k: {'gap_to_boundary': i / 100} for k in ('pLDDT', 'iPAE', 'binder_scRMSD')}}, 'execution_history': {'contrary': f'history-{i}'}, 'display_reason': 'priority_newest'}


def body(rows):
    return {'evidence': {'all_history_SU': 3, 'recent_SU': 0, 'pending': 8}, 'task_context': {'context_efficiency_profile': GOAL_CONTEXT, 'input_rows': rows, 'input_row_coverage': {'total': len(rows)}, 'input_row_index': {'rows': [], 'not_listed': 0}}}
