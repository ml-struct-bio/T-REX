"""Fixtures and helpers that ``test_observation_hypothesis_refs.py`` shares with other test modules."""

from trex.observations import dispatch
from trex.schemas import HypothesisCard
from trex.tests.fixtures.observations_request_lifecycle import admit, item, ref_of, reproject


def _card(hid, description='Test independent structural support'):
    return HypothesisCard(hid, 1, description, [])


def _queued(adapter, oid, state=None):
    return next((c for c in dispatch.candidates(state or adapter.ledger.read()) if c.config_delta['observation_id'] == oid))


def _admit(adapter, evidence, hid, request_id='q1'):
    response = admit(adapter, evidence, [item(ref_of(evidence), hypothesis_id=hid)], request_id, 'd:' + request_id)
    return response['observation_requests'][0]['observation_id']
