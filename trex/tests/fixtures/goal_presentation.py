"""Fixtures and helpers that ``test_goal_presentation.py`` shares with other test modules."""

from trex.context_profiles import GOAL_CONTEXT


def sample():
    routes = [{'family': 'mpnn', 'scope': 'exact_route', 'config_delta': {'seed': i}, 'new_su': 2 if i == 1 else 0, 'strict_count': i, 'completed_evidence_status': state, 'route_gpu_h': i * 0.1234567890123, 'pending_score_conversion_count': 8 if state == 'pending' else 0, **{f'future_field_{j}': None for j in range(15)}} for (i, state) in enumerate(['complete', 'complete', 'pending', 'failed'])]
    routes[0]['typed'] = False
    routes[1]['typed'] = 0
    routes[2]['typed'] = None
    return {'task_context': {'context_efficiency_profile': GOAL_CONTEXT}, 'evidence': {'route_values': {'items': routes, 'shown': 4, 'total': 10}}}
