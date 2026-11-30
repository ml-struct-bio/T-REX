"""Fixtures and helpers that ``test_su_primary_goal.py`` shares with other test modules."""

import hashlib
import json
import pytest
from trex.campaign_objective import PROFILE
from trex.tests.fixtures.trimer_target_context import trimer_context


@pytest.fixture
def goal(tmp_path, monkeypatch):
    data = trimer_context()
    data['objectives']['allocation'] = {'profile': PROFILE}
    path = tmp_path / 'goal.json'
    path.write_text(json.dumps(data))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.setenv('TREX_TARGET_CONTEXT', str(path))
    monkeypatch.setenv('TREX_TARGET_CONTEXT_SHA256', sha)
    monkeypatch.setenv('TREX_TARGET_CONTEXT_TARGET_ID', 'TRIMER_SITE_LOWER')
    return path, sha
