"""Optional current qualification batches are not malformed candidate records."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from trex import assessment_memory
from trex.candidate_hypotheses import candidate_hypothesis_ids, candidate_hypothesis_refs, hypothesis_ref
from trex.execution import campaign_runtime
from trex.identity import RecordRef
from trex.schemas import ActionCandidate, HypothesisCard, to_jsonable

ORIGIN = "00000000-0000-4000-8000-000000000001"


def _question():
    return HypothesisCard("H-current", 1, "Compare useful strict yield at measured GPU cost.", [])


@pytest.mark.parametrize("payload", [{}, {"hypothesis_ids": ["H-current"]},
    {"hypothesis_refs": [], "hypothesis_ids": []}, {"hypothesis_refs": None},
    {"hypothesis_refs": False}, {"hypothesis_refs": ["H-current"]}])
def test_present_malformed_source_record_is_rejected(payload):
    with pytest.raises((TypeError, ValueError)):
        candidate_hypothesis_ids(payload, archive_id=ORIGIN)


def test_absence_is_optional_only_at_source_join_not_candidate_validation():
    assert candidate_hypothesis_ids(None, archive_id=ORIGIN) == []
    with pytest.raises(TypeError):
        candidate_hypothesis_refs(None)
    with pytest.raises(TypeError):
        candidate_hypothesis_ids(False, archive_id=ORIGIN)


def test_valid_current_candidate_uses_exact_archive_scoped_references():
    question = _question()
    ref = hypothesis_ref(question, archive_id=ORIGIN)
    foreign = RecordRef("00000000-0000-4000-8000-000000000002",
                        "hypothesis", "H-foreign", "1" * 64)
    candidate = ActionCandidate("C-current", [ref, ref, foreign], None,
                                "complexa_beam", {"beam_width": 4})
    original = to_jsonable(candidate)
    assert candidate_hypothesis_ids(candidate, archive_id=ORIGIN) == ["H-current"]
    assert candidate_hypothesis_ids(original, archive_id=ORIGIN) == ["H-current"]
    assert candidate_hypothesis_refs(candidate) == [ref, ref, foreign]
    assert to_jsonable(candidate) == original


@pytest.mark.parametrize("candidate_fields", [{}, {"approved_candidate": None}])
def test_source_free_current_batch_has_no_invented_question_evidence_or_receipts(candidate_fields):
    question = _question()
    state = {"archive_id": ORIGIN, "batches": {
        "qualification": {"candidate_id": "qualification", "dispatch_state": "closed",
            "gpu_h": 0.75, "final_rows": [], **candidate_fields}},
        "obligations": {}, "advisory_observations": {}}
    original = deepcopy(state)
    empty = {**state, "batches": {}}
    signature = assessment_memory.evidence_signature(question, state)
    assert signature == assessment_memory.evidence_signature(question, empty)
    assert assessment_memory.project_views([question], state)[question.hypothesis_id] == {
        "assessment_evidence_signature": signature}
    adapter = SimpleNamespace(origin=ORIGIN)
    assert campaign_runtime.question_receipts(adapter, question, state=state) == []
    assert state == original


def test_current_bound_batch_changes_evidence_only_for_its_exact_source_archive():
    question = _question()
    ref = hypothesis_ref(question, archive_id=ORIGIN)
    candidate = ActionCandidate("C-current", [ref], None, "complexa_beam", {})
    empty = {"archive_id": ORIGIN, "batches": {}, "obligations": {}}
    state = {**empty, "batches": {"B1": {"approved_candidate": to_jsonable(candidate),
        "dispatch_state": "closed", "batch_sealed": True, "observation_ids": [],
        "final_rows": [{"source_ref": {"kind": "result", "local_id": "R1"}}]}}}
    signature = assessment_memory.evidence_signature(question, state)
    assert signature != assessment_memory.evidence_signature(question, empty)
    foreign_state = {**state, "archive_id": "00000000-0000-4000-8000-000000000002"}
    assert assessment_memory.evidence_signature(question, foreign_state) == assessment_memory.evidence_signature(
        question, {**foreign_state, "batches": {}})
    assert assessment_memory.project_views([question], state)[question.hypothesis_id] == {
        "assessment_evidence_signature": signature}
