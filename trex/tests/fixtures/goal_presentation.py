"""Fixtures and helpers that ``test_goal_presentation.py`` shares with other test modules."""

from copy import deepcopy
from trex.context_profiles import GOAL_CONTEXT


def sample():
    routes = [{'family': 'mpnn', 'scope': 'exact_route', 'config_delta': {'seed': i}, 'new_su': 2 if i == 1 else 0, 'strict_count': i, 'completed_evidence_status': state, 'route_gpu_h': i * 0.1234567890123, 'pending_score_conversion_count': 8 if state == 'pending' else 0, **{f'future_field_{j}': None for j in range(15)}} for (i, state) in enumerate(['complete', 'complete', 'pending', 'failed'])]
    routes[0]['typed'] = False
    routes[1]['typed'] = 0
    routes[2]['typed'] = None
    stats = {'owned_su': None, 'strict_rows': 0, 'canonical_L_rows': 0, 'missing_cost_rows': 1, 'native_gpu_h': 0.23456789123, 'observation_statuses': {'pending': 8}, 'recorded_total_gpu_h': None, **{f'future_stat_{i}': False for i in range(10)}}
    lineages = {f'root{i}': {'detail_ref': {'archive_id': '12345678-1234-1234-1234-123456789abc', 'kind': 'receipt', 'local_id': f'return{i}', 'row_sha256': str(i) * 64}, 'root_ref': {'local_id': f'root{i}'}, 'total': deepcopy(stats), 'recent': deepcopy(stats), 'recent_batch_ids': ['latest'], 'cohorts_without_ordering_time': 0} for i in range(4)}
    lineages['root1']['total']['owned_su'] = 3
    return {'task_context': {'context_efficiency_profile': GOAL_CONTEXT, 'lineage_return_summaries': {'items': lineages, 'meaning': 'all/recent coverage'}}, 'evidence': {'route_values': {'items': routes, 'shown': 4, 'total': 10}}}
