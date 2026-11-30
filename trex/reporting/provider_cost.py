"""Read-only monetary accounting from captured bytes, never a new cost estimate."""
import json

from ..execution.provider_budget import ProviderBudget


def provider_cost(raw):
    if raw is None:
        return {'status': 'unavailable', 'reason': 'Provider budget ledger was not recorded.'}
    try:
        state = json.loads(raw)
        limits, attempts = state['limits'], state['attempts']
        if (state.get('schema') != 'trex.provider-budget.v1'
                or not isinstance(limits, dict) or not isinstance(attempts, dict)
                or type(limits.get('max_attempts')) is not int or limits['max_attempts'] <= 0
                or ('max_cost_usd' in limits and not ProviderBudget._valid_cost(limits['max_cost_usd'], positive=True))
                or any(not isinstance(a, dict) or a.get('status') not in
                       {'reserved', 'complete', 'incomplete'} for a in attempts.values())):
            raise ValueError('Invalid recorded provider budget')
        # Reuse the controller's pure calculation, not cost_state(), which locks.
        cost = ProviderBudget._cost_state(state)
    except (ValueError, TypeError, KeyError):
        return {'status': 'unavailable', 'reason': 'Provider budget ledger has an unsupported or malformed structure.'}
    return {'status': 'recorded', **cost, 'attempt_count': len(attempts),
            'max_attempts': limits['max_attempts'],
            'attempt_limit_reached': len(attempts) >= limits['max_attempts'],
            'monetary_cap_enabled': cost['max_cost_usd'] is not None,
            'accounting_scope': 'Reported API-equivalent costs at capture time, not an invoice. '
                'Unresolved attempts are not zero-cost; remaining allowance is not a guarantee of total future cost. '
                'An absent monetary cap or zero recorded provider cost does not imply free local GPU inference.'}
