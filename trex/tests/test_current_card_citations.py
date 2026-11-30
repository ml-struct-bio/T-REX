"""The Supervisor may cite the exact refs of this tick's cards it was shown."""
import json

from trex.campaign_profiles import STRUCTURAL_GOAL_PROFILE
from trex.evidence_refs import normalize_input_references
from trex.execution.control_actions import _is_current_card_ref
from trex.identity import RecordRef, digest

ORIGIN = "00000000-0000-0000-0000-000000000001"
CARD = {"hypothesis_id": "hyp_0013_00", "comparison_refs": [], "description": "exposed side chain"}
REF = RecordRef(ORIGIN, "hypothesis", "hyp_0013_00", digest(CARD)).to_dict()


def prompt():
    payload = {"task_context": {"profile": STRUCTURAL_GOAL_PROFILE, "detail_refs": []},
               "hypotheses": [{"hypothesis_id": "hyp_0013_00", "ref": REF}],
               "candidates": [{"candidate_id": "c1", "hypothesis_refs": [REF]}]}
    return json.dumps(payload)


def test_shown_current_card_ref_is_a_valid_candidate_citation():
    allowed = {RecordRef(**REF).key}
    fixed, _, invalid = normalize_input_references({"evidence_refs": [REF]}, prompt(), allowed)
    assert not invalid and fixed["evidence_refs"] == [RecordRef(**REF).key]


def test_current_card_ref_with_another_row_hash_stays_invalid():
    wrong = {**REF, "row_sha256": "0" * 64}
    allowed = {RecordRef(**REF).key}
    _, _, invalid = normalize_input_references({"evidence_refs": [wrong]}, prompt(), allowed)
    assert invalid


def test_action_reason_ref_matches_only_the_exact_current_card():
    assert _is_current_card_ref(REF, [CARD], ORIGIN)
    assert not _is_current_card_ref({**REF, "row_sha256": "0" * 64}, [CARD], ORIGIN)
    assert not _is_current_card_ref(REF, [], ORIGIN)
    assert not _is_current_card_ref({**REF, "archive_id": "00000000-0000-0000-0000-000000000002"},
                                    [CARD], ORIGIN)
