"""Fixtures and helpers that ``test_output_compaction.py`` shares with other test modules."""

from types import SimpleNamespace


def candidate():
    return SimpleNamespace(candidate_id='c1', method_family='fixture_method', config_delta={'seed': 7}, parent_result_id='parent', baseline_result_id='comparison')


def compact_output(cid='c1'):
    return {'abstain': False,
        'mode_mixture': {'exploit': 0.0, 'rescue': 0.0, 'explore': 1.0},
        'candidate_decisions': [{'candidate_id': cid, 'mode': 'explore',
            'global_rank': 1, 'evidence_refs': ['evidence'],
            'reasoning_trace': 'Pending observations. Evidence remains incomplete. Compare outcomes when observations settle.'}],
        'actions': [], 'rationale': ''}
