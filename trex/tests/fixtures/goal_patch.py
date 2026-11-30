"""Patch the configured campaign goal where its readers import it.

``configured`` lives in ``trex.campaign.goals`` and is re-exported by ``trex.campaign_objective``;
observation protocols read the former, prompt code the latter.
"""
from __future__ import annotations


def patch_configured(monkeypatch, value):
    from trex import campaign_objective
    from trex.campaign import goals
    monkeypatch.setattr(campaign_objective, "configured", value)
    monkeypatch.setattr(goals, "configured", value)
