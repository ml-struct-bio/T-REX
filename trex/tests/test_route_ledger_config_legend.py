"""An omitted override is not 'no setting'.

A route can have no reward override in config_delta while the native Hydra config carries
i_pae=-1.0, so a model that reads the column as the full config can claim the route has no
interface reward. The route ledger column is the explicit validated config_delta, and
execution configuration history is likewise only the explicit overrides (+ the profile
default). Both final packed structural requests must say so.
"""
import pytest

from trex.tests.fixtures.decision_context_self_describing_view import _final_requests


@pytest.fixture
def modern(monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_packed_request_says_config_is_explicit_and_omitted_keys_run_defaults(modern, monkeypatch, role):
    requests, _ = _final_requests(monkeypatch)
    text = requests[role]["system"] + requests[role]["payload"]
    assert "full validated config" not in text
    assert "config = explicit validated parameters, none dropped; omitted ones run native defaults" in text
    assert "effective_config = explicit overrides (+ profile default), omitted keys run native defaults" in text
    assert len(text.encode()) <= 270000


def test_ledger_legend_names_the_unique_sequence_scope():
    from trex.evidence.route_ledger import LEDGER_MEANING
    assert "unique_sequences = per-launch unique valid finals, summed" in LEDGER_MEANING
