"""Spend admission and real CLI boundary; no provider calls or GPU claims."""
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pytest

from trex.execution.provider_budget import ProviderBudget, reinvocation_allowed
from trex.tests.fixtures.claude_cli_client import client, metadata, envelope, completed
from trex.llm.claude_cli_client import ClaudeCLIError


def budget_at(root, cap=300):
    b = ProviderBudget(root)
    limits = dict(max_attempts=8, max_output_tokens_per_call=32768, max_prompt_bytes=1000000)
    if cap is not None:
        limits['max_cost_usd'] = cap
    b.initialize(limits)
    return b


def reserve(b):
    return b.reserve(prompt='measured facts', max_output_tokens=100)


@pytest.mark.parametrize('value', [0, -1, True, '300', float('nan'), float('inf')])
def test_invalid_cap(tmp_path, value):
    with pytest.raises(ValueError, match='finite and positive'):
        budget_at(tmp_path, value)


def test_failed_cost_counts_exact_limit_and_resume(tmp_path):
    b = budget_at(tmp_path)
    token = reserve(b)
    assert b.allowance(token) == 300
    b.finish(token, usage={'cost_usd': 100}, failure='malformed response')
    b = budget_at(tmp_path)
    token = reserve(b)
    assert b.allowance(token) == 200
    b.finish(token, usage={'cost_usd': 200})
    b.finish(token, usage={'cost_usd': 200})  # idempotent
    assert b.cost_state()['reported_cost_usd'] == 300
    assert b.exhausted() and not reinvocation_allowed(tmp_path)
    with pytest.raises(ValueError, match='monetary'):
        reserve(b)
    with pytest.raises(ValueError, match='resume'):
        budget_at(tmp_path, 301)
    with pytest.raises(ValueError, match='receipt changed'):
        b.finish(token, usage={'cost_usd': 0})


@pytest.mark.parametrize('usage', [None, {}, {'cost_usd': None}, {'cost_usd': -1},
                                  {'cost_usd': True}])
def test_unknown_cost_is_not_free_on_resume(tmp_path, usage):
    b = budget_at(tmp_path)
    token = reserve(b)
    b.finish(token, usage=usage, failure='timeout')
    assert budget_at(tmp_path).exhausted()
    assert b.cost_state()['unresolved_attempts'] == [token]


def test_non_json_cost_rejected_without_freeing_reservation(tmp_path):
    b = budget_at(tmp_path)
    token = reserve(b)
    with pytest.raises(ValueError):
        b.finish(token, usage={'cost_usd': float('nan')})
    assert budget_at(tmp_path).exhausted()


def test_crash_or_concurrent_call_cannot_double_spend_remaining(tmp_path):
    b = budget_at(tmp_path)
    def attempt(_):
        try:
            return reserve(ProviderBudget(tmp_path))
        except ValueError:
            return None
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(attempt, range(4)))
    assert len([x for x in results if x]) == 1
    assert budget_at(tmp_path).exhausted()  # reserved survives controller restart


def test_overshoot_retained_without_falsifying_spend(tmp_path):
    b = budget_at(tmp_path, 1)
    b.finish(reserve(b), usage={'cost_usd': 1.38})
    assert b.cost_state()['reported_cost_usd'] == 1.38
    assert b.cost_state()['remaining_cost_usd'] == 0
    assert b.exhausted()


def test_legacy_without_cost_limit_keeps_behavior(tmp_path):
    b = budget_at(tmp_path, None)
    first = reserve(b)
    second = reserve(b)
    assert b.allowance(first) is None
    b.finish(first, usage=None, failure='legacy timeout')
    assert not b.exhausted()
    assert second != first


def test_uncapped_cli_retry_keeps_unknown_cost_and_known_usage(tmp_path, client, monkeypatch):
    b = budget_at(tmp_path, None)
    monkeypatch.setenv('TREX_PROVIDER_BUDGET_ROOT', str(tmp_path))
    monkeypatch.setattr('trex.llm.claude_cli_client.time.sleep', lambda _: None)
    client.max_retries = 1
    argv_seen = []
    def run(argv, *args):
        argv_seen.append(argv)
        if len(argv_seen) == 1:
            raise subprocess.TimeoutExpired('claude', 1)
        return completed(envelope(total_cost_usd=750))
    monkeypatch.setattr(client, '_run', run)
    response = client.chat([{'role': 'user', 'content': 'facts'}])
    assert len(argv_seen) == 2
    assert all('--max-budget-usd' not in argv for argv in argv_seen)
    assert response.usage['attempt_count'] == 2
    state = b.cost_state()
    assert state['max_cost_usd'] is None and state['reported_cost_usd'] == 750
    assert len(state['unresolved_attempts']) == 1 and not b.exhausted()
    # Attempts are keyed by uuid4 and stored with sorted keys; select by status, not position.
    attempts = list(json.loads(b.path.read_text())['attempts'].values())
    failed = [a for a in attempts if a['status'] == 'incomplete']
    succeeded = [a for a in attempts if a['status'] == 'complete']
    assert len(failed) == 1 and len(succeeded) == 1
    assert failed[0]['usage'] is None
    assert succeeded[0]['usage']['input_tokens'] is not None
    assert succeeded[0]['usage']['output_tokens'] is not None
    assert succeeded[0]['usage']['cache_read_input_tokens'] > 0
    assert succeeded[0]['usage']['cache_creation_input_tokens'] > 0


def test_cli_uses_remaining_cap_and_retains_smaller_probe_cap(tmp_path, client, monkeypatch):
    b = budget_at(tmp_path, 3)
    monkeypatch.setenv('TREX_PROVIDER_BUDGET_ROOT', str(tmp_path))
    original = client._argv
    monkeypatch.setattr(client, '_argv', lambda p: original(p) + ['--max-budget-usd', '2'])
    argv_seen = []
    def run(argv, *args):
        argv_seen.append(argv)
        return completed(envelope(total_cost_usd=2))
    monkeypatch.setattr(client, '_run', run)
    first = client.chat([{'role': 'user', 'content': 'facts'}])
    second = client.chat([{'role': 'user', 'content': 'facts'}])
    assert [a[a.index('--max-budget-usd')+1] for a in argv_seen] == ['2.0', '1.0']
    assert second.usage['execution']['resolved_argv'][-1] == '1.0'
    assert b.cost_state()['reported_cost_usd'] == 4  # CLI overshoot is recorded
    with pytest.raises(ClaudeCLIError, match='monetary'):
        client.chat([{'role': 'user', 'content': 'facts'}])
    assert len(argv_seen) == 2


@pytest.mark.parametrize('malformed', [False, True])
def test_error_cost_is_preserved(tmp_path, client, monkeypatch, malformed):
    b = budget_at(tmp_path, 1)
    monkeypatch.setenv('TREX_PROVIDER_BUDGET_ROOT', str(tmp_path))
    data = envelope(total_cost_usd=.25, is_error=True, result='provider error')
    if malformed:
        data['usage'] = 42
    monkeypatch.setattr(client, '_run', lambda *a: completed(data, code=1))
    with pytest.raises(ClaudeCLIError):
        client.chat([{'role': 'user', 'content': 'facts'}])
    assert b.cost_state()['reported_cost_usd'] == .25
    assert not b.exhausted()


def test_timeout_prevents_unpriced_retry(tmp_path, client, monkeypatch):
    b = budget_at(tmp_path)
    monkeypatch.setenv('TREX_PROVIDER_BUDGET_ROOT', str(tmp_path))
    monkeypatch.setattr('trex.llm.claude_cli_client.time.sleep', lambda _: None)
    client.max_retries = 1
    calls = []
    def run(*args):
        calls.append(1)
        raise subprocess.TimeoutExpired('claude', 1)
    monkeypatch.setattr(client, '_run', run)
    with pytest.raises(ClaudeCLIError):
        client.chat([{'role': 'user', 'content': 'facts'}])
    assert len(calls) == 1 and b.exhausted()


@pytest.mark.parametrize('cap', [150, 300])
def test_one_yaml_cost_edit_reaches_llm_config(tmp_path, cap):
    import yaml
    from trex.tests.fixtures.campaign_definition_resolution import changed
    from trex import campaign_entry as ce
    definition = changed(tmp_path)
    raw = yaml.safe_load(definition.yaml_path.read_text())
    raw['llm']['max_cost_usd'] = cap
    definition.yaml_path.write_text(yaml.safe_dump(raw))
    assert ce.load_definition(definition.yaml_path).campaign.llm.max_cost_usd == cap
