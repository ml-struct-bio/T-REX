import copy
import json

import pytest

from trex.execution.provider_budget import ProviderBudget
from trex.reporting.provider_cost import provider_cost
from trex.tests.fixtures.live_campaign_view import archive  # noqa: F401


def state(attempts=None, cap=500):
    return {'schema': 'trex.provider-budget.v1',
            'limits': {'max_attempts': 10, **({'max_cost_usd': cap} if cap is not None else {})},
            'attempts': attempts or {}}


def test_cost_uses_same_accounting_without_locks_or_mutation(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Report must not lock, reserve, or finish a provider call')
    for method in ('cost_state', 'reserve', 'finish', 'initialize'):
        monkeypatch.setattr(ProviderBudget, method, forbidden)
    value = state({'a': {'status': 'complete', 'usage': {'cost_usd': 2.5}},
                   'b': {'status': 'incomplete', 'usage': {'cost_usd': 0.7}},
                   'c': {'status': 'reserved', 'usage': None}})
    before = copy.deepcopy(value)
    projected = provider_cost(json.dumps(value))
    expected = ProviderBudget._cost_state(value)
    assert all(projected[k] == v for k, v in expected.items())
    assert projected['reported_cost_usd'] == 3.2
    assert projected['remaining_cost_usd'] == 496.8
    assert projected['unresolved_attempts'] == ['c']
    assert projected['admission_blocked'] and value == before


@pytest.mark.parametrize('cost', [None, True, -1, float('nan'), float('inf'), '1.0'])
def test_unusable_cost_is_unresolved_not_free(cost):
    value = state({'a': {'status': 'complete', 'usage': {'cost_usd': cost}}})
    result = provider_cost(json.dumps(value))
    assert result['status'] == 'recorded'
    assert result['unresolved_attempts'] == ['a'] and result['admission_blocked']


def test_no_monetary_cap_does_not_imply_zero_gpu_cost():
    value = provider_cost(json.dumps(state(cap=None)))
    assert not value['monetary_cap_enabled'] and value['remaining_cost_usd'] is None
    assert 'local GPU' in value['accounting_scope']


@pytest.mark.parametrize('raw', [None, '{}', 'null', '[]', '{bad', '{"limits": null}'])
def test_missing_malformed_ledger_stays_unavailable(raw):
    assert provider_cost(raw)['status'] == 'unavailable'


def test_cap_and_attempt_limit_are_separate():
    value = state({'a': {'status': 'complete', 'usage': {'cost_usd': 600}}})
    result = provider_cost(json.dumps(value))
    assert result['admission_blocked'] and not result['attempt_limit_reached']
    assert result['remaining_cost_usd'] == 0


def test_report_captures_budget_hash_and_keeps_archive_unchanged(archive, tmp_path):
    from trex.reporting.view import write_view, read_files
    payload = state({'pending': {'status': 'reserved', 'usage': None}})
    (archive / 'provider_budget.json').write_text(json.dumps(payload))
    before = read_files(archive)
    result = write_view(archive, tmp_path / 'cost-report')
    assert read_files(archive) == before
    assert not (archive / 'provider_budget.lock').exists()
    assert 'provider_budget.json' in result['source_sha256']
    assert result['provider_cost']['unresolved_attempts'] == ['pending']
    page = (tmp_path / 'cost-report' / 'index.html').read_text()
    assert 'Recorded provider cost and allowance' in page
    assert 'unresolved_attempts' in page and '500' in page
