"""Contracts for iterative scientific reasoning without changing dispatch policy."""
from __future__ import annotations
import json
from trex.evidence_refs import normalize_input_references
from trex.planner import build_evidence_for_prompt, planner_system_prompt
from trex.supervisor import supervisor_system_prompt

def test_candidate_named_array_reference_is_recovered_only_when_input_backed() -> None:
    payload = {'candidates': [{'candidate_id': 'cand_abc', 'matched_exact_route_value': {'value_rate_for_ranking': 1.25}}]}
    ref = 'candidates.cand_abc.matched_exact_route_value.value_rate_for_ranking'
    (fixed, repairs, invalid) = normalize_input_references({'candidate_id': 'cand_abc', 'evidence_refs': [ref]}, json.dumps(payload), {'candidates'})
    canonical = 'candidates[0].matched_exact_route_value.value_rate_for_ranking'
    assert fixed['evidence_refs'] == [canonical]
    assert repairs == [{'from': ref, 'to': canonical}]
    assert invalid == []
    (_, repairs, invalid) = normalize_input_references({'candidate_id': 'cand_abc', 'evidence_refs': [ref + '.missing']}, json.dumps(payload), {'candidates'})
    assert repairs == []
    assert invalid == [ref + '.missing']
    ambiguous_payload = {'candidates': payload['candidates'] * 2}
    (_, repairs, invalid) = normalize_input_references({'candidate_id': 'cand_abc', 'evidence_refs': [ref]}, json.dumps(ambiguous_payload), {'candidates'})
    assert repairs == []
    assert invalid == [ref]

