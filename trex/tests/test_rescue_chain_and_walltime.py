"""Tests for downstream redesign evaluation and remaining-time feasibility."""
from __future__ import annotations
from dataclasses import replace
from trex.capability_registry import default_registry
from trex.schemas import EvidenceSummary, HypothesisCard,  RouteValueSummary

from trex.tests.fixtures.rescue_chain_and_walltime import _evidence  # noqa: F401


