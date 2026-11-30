"""Fixtures and helpers that ``test_decision_rule_profiles_shared_rules.py`` shares with other test modules."""

import pytest
from trex import decision_rule_profiles
from trex.tests.fixtures.campaign_control import action


@pytest.fixture
def structural_rules(monkeypatch):
    monkeypatch.setattr(decision_rule_profiles, 'a5x_decision_rules', lambda : True)


def _extend(evidence, candidate, expiry, rid, gpu_h=0.05):
    proposal = action(evidence, candidate, verb='extend', kind='batch', budget=gpu_h)
    proposal['request_id'] = rid
    proposal['resource_increment']['lease_expires_at'] = expiry
    return proposal
