"""Fixtures and helpers that ``test_method_lookup_view.py`` shares with other test modules."""

from trex.identity import digest


def card(family="fixture"):
    row = {"method_family": family, "role": "generator", "mechanism": "Generate a fixture.",
           "outputs": "Final designs.", "interpretation_limit": "Fixture-specific output caveat."}
    return {**row, "card_sha256": digest(row)}
