"""Fixtures and helpers that ``test_configured_tranche_size.py`` shares with other test modules."""

import pytest
from trex.tests.fixtures.campaign_control import campaign


@pytest.fixture
def eight_campaign(request,monkeypatch):
    from trex.execution.tranche_controller import TrancheController
    original=TrancheController.__init__
    def init(self,*a,config,**kw):
        return original(self,*a,config={**config,'evaluation_tranche_size':8},**kw)
    monkeypatch.setattr(TrancheController,'__init__',init)
    return request.getfixturevalue('campaign')
