"""Role cycle budget probe: real control orchestration, mock provider and elapsed time only."""
import json
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from trex.tests.fixtures.campaign_control import campaign, bridge
from trex.tests.fixtures.output_contract_v2 import response


def test_rewrite_keeps_original_role_deadline(campaign, monkeypatch):
    from trex import live_tick, supervisor
    from trex.llm import lookup_dialogue as dialogue
    from trex.schemas import LLMCallRecord

    adapter, _ = campaign
    elapsed = [0.0]
    timeouts = []
    provider_calls = []
    client = MagicMock()
    # Exercise the modern dialogue allowance used by the T-REX controller.
    monkeypatch.setattr(dialogue, '_recovering', lambda: True)
    monkeypatch.setattr(dialogue, 'time', SimpleNamespace(
        monotonic=lambda: elapsed[0], time=time.time))

    def create_client(*args, **kwargs):
        timeouts.append(kwargs['timeout'])
        return client

    def provider(messages, **kwargs):
        provider_calls.append(messages)
        elapsed[0] += timeouts[-1] - 1.0
        # Two refused lookups consume the existing bounded dialogue, then
        # its final answer has a repairable missing abstain field.
        if len(provider_calls) < dialogue.DIALOGUE_CALLS:
            return response({'needs_context_refs': [], 'rationale': 'Look up evidence'})
        body = {'abstain': True, 'confidence': .4,
                'rationale': 'Wait for the requested measurement.',
                'candidate_decisions': [], 'actions': []}
        if len(provider_calls) == dialogue.DIALOGUE_CALLS:
            body.pop('abstain')
        return response(body)

    client.chat.side_effect = provider
    monkeypatch.setattr(supervisor, 'create_client', create_client)
    result = live_tick.run_live_tick(adapter.archive, adapter.target,
        tick_id='review-role-time-budget', tick_id_int=2,
        elapsed_wall_h=.01, remaining_wall_h=1,
        available_slots_override=0, control_review_only=True)
    calls = list(adapter.archive.iter_records(LLMCallRecord))
    print(json.dumps({'provider_timeouts': timeouts,
        'role_dialogue_budgets': [c.provider_usage.get('dialogue_budget') for c in calls],
        'role_reinvocations': [c.provider_usage.get('rejection_reinvocation') for c in calls],
        'simulated_elapsed_s': elapsed[0], 'valid': result['valid']}, sort_keys=True))
    assert len(calls) == 2 and len(timeouts) == dialogue.DIALOGUE_CALLS + 1
    first_allowance = calls[0].provider_usage['dialogue_budget']['dialogue_s']
    consumed = sum(t - 1 for t in timeouts[:dialogue.DIALOGUE_CALLS])
    remaining = max(0, first_allowance - consumed)
    assert timeouts[-1] <= remaining, (
        f'Rewrite reset the role clock: allowed {timeouts[-1]}s, '
        f'only {remaining}s remained from the original {first_allowance}s dialogue')
