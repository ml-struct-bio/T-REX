"""Fixtures and helpers that ``test_goal_description_delivery.py`` shares with other test modules."""

import json


def _static_sent(audit):
    # Decode only the block actually sent to the mock, never original archive
    # values substituted for missing transmitted information.
    marker = "\n\nSTATIC CONTEXT ("
    if marker not in audit["system"]:
        return {}
    encoded = audit["system"].rsplit(marker, 1)[1].split("\n", 1)[1]
    value, end = json.JSONDecoder().raw_decode(encoded)
    assert not encoded[end:].strip()
    return value
