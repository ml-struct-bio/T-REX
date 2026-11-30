"""Damaged optional health evidence remains visible without hiding the archive."""
import json

import pytest

from trex.archive import Archive
from trex.llm import auth_health
from trex.reporting import view
from trex.tests.fixtures.live_campaign_view import archive  # noqa: F401
from trex.tests.fixtures.llm_auth_reliability import record


@pytest.mark.parametrize('name', ['llm_auth_stop_bad.json', 'llm_context_stop_bad.json',
                                  'context_integrity_stop.json'])
def test_bad_optional_stop_keeps_report_and_error(archive, tmp_path, name):
    damaged = archive / name
    damaged.write_bytes(b'{"half":')
    result = view.write_view(archive, tmp_path / 'report')
    assert damaged.read_bytes() == b'{"half":'
    assert result['data_completeness'] == 'partial'
    assert any(name in error for error in result['parse_errors'])
    assert any(e['file'] == name and e.get('parse_error') for e in result['operational_health']['events'])
    assert 'PARTIAL ARCHIVE' in (tmp_path / 'report/index.html').read_text()


def test_critical_ledger_json_still_rejects_bad_capture(archive):
    (archive / 'sequence_tranches.json').write_bytes(b'{"half":')
    with pytest.raises(ValueError, match='No stable readable capture'):
        view.capture(archive)


def test_auth_guard_publishes_stop_through_atomic_writer(tmp_path, monkeypatch):
    calls = []
    from trex.identity import atomic_json
    def witnessed(path, value):
        calls.append(path)
        atomic_json(path, value)
    monkeypatch.setattr(auth_health, 'atomic_json', witnessed, raising=False)
    archive = Archive(tmp_path)
    guard = auth_health.AuthenticationHealthGuard(archive, 'claude-cli/claude-opus-5', threshold=1)
    archive.append(record(1))
    with pytest.raises(auth_health.AuthenticationHealthStop):
        guard.check(archive)
    assert len(calls) == 1
    assert json.loads(calls[0].read_text())['kind'] == 'persistent_llm_authentication_failure'
