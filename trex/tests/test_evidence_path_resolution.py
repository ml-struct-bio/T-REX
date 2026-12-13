"""Regressions for parameter semantics and exact evidence-path resolution."""
import json
from trex.evidence_refs import normalize_input_references


def test_existing_evidence_relative_path_is_not_an_ambiguous_suffix():
    ref = 'family_route_accounting.work_records.current_observed_at'
    block = {'family_route_accounting': {'work_records': {'current_observed_at': 100.}}}
    payload = {'evidence': block, 'selector_context': block}
    (fixed, repairs, invalid) = normalize_input_references({'evidence_refs': [ref]}, json.dumps(payload), {'evidence', 'selector_context'})
    assert not invalid
    assert fixed['evidence_refs'] == ['evidence.' + ref]
    assert repairs == [{'from': ref, 'to': 'evidence.' + ref}]
