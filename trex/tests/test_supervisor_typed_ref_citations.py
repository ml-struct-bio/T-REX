"""A Supervisor citation of a supplied typed ref does not fail the schema.

The Supervisor may cite serialized typed refs that the Planner put on the card it judges
or that are listed in the same prompt's ``task_context.detail_refs``; neither is reported
as ``unknown_evidence_refs``, which would discard the whole response.

* ``supervisor._allowed_evidence_refs`` accepts refs from ``task_context["detail_refs"]``,
  as ``planner._allowed_evidence_refs`` does, because the shared campaign prompt tells both
  roles that an exact typed ref from ``detail_refs`` is a valid citation.
* ``evidence_ref_allowed`` accepts a serialized typed citation whose canonical
  ``RecordRef.key`` spelling is an allowed ref, and only then.
"""
from __future__ import annotations

import json
from dataclasses import replace

from trex.evidence_refs import canonical_typed_ref_key, evidence_ref_allowed
from trex.identity import RecordRef, digest
from trex.candidate_hypotheses import hypothesis_ref
from trex.planner import _allowed_evidence_refs as planner_allowed_refs
from trex.supervisor import _allowed_evidence_refs as supervisor_allowed_refs
from trex.tests.fixtures.campaign_evidence import case_stalled
from trex.tests.fixtures.supervisor_duplicate_priority import _dec, _hyp_and_cand

# The archive UUID, the two row IDs and the digests are synthetic fixtures.
ARCHIVE = "5f0c7a21-9d3e-4b6a-8c41-2e7d9b0a6f13"
CITED_BY_CARD = "c1a2b3c4d5e6f708"        # the Planner put this one on the candidate
ONLY_IN_DETAIL_REFS = "5d4c3b2a1f0e9d8c"  # supplied in the prompt's detail_refs only
NEVER_SUPPLIED = "ffffffffffffffff"


def _ref(local_id: str) -> dict:
    return {"archive_id": ARCHIVE, "kind": "result", "local_id": local_id,
            "row_sha256": digest({"row": local_id})}


def _key(local_id: str, archive: str = ARCHIVE, kind: str = "result") -> str:
    """The exact string the model writes, as the campaign prompt specifies it."""
    return json.dumps([archive, kind, local_id], separators=(",", ":"))


def _campaign_evidence():
    """Stalled-campaign evidence carrying two typed detail_refs, one of them on the card."""
    hypothesis, candidate0 = _hyp_and_cand("candidate_7c3e9a1b5d2f4e6a8b0c1d2e")
    hypothesis = replace(hypothesis, evidence_refs=[_key(CITED_BY_CARD), "task_context.input_rows"])
    candidate = replace(candidate0, hypothesis_refs=[hypothesis_ref(hypothesis, archive_id=ARCHIVE)])
    _, base = case_stalled()
    evidence = replace(base, task_context={
        "archive_id": ARCHIVE, "snapshot_id": digest("snapshot"),
        "detail_refs": [_ref(CITED_BY_CARD), _ref(ONLY_IN_DETAIL_REFS)]})
    return evidence, hypothesis, candidate


# --------------------------------------------------------------------------- detail_refs citations

def test_supervisor_allows_every_typed_detail_ref_the_planner_allows():
    evidence, hypothesis, candidate = _campaign_evidence()
    supervisor_refs = supervisor_allowed_refs(evidence, [hypothesis], [candidate])
    planner_refs = planner_allowed_refs(evidence, [{"hypothesis_id": hypothesis.hypothesis_id,
                                                    "evidence_refs": list(hypothesis.evidence_refs)}])
    for local_id in (CITED_BY_CARD, ONLY_IN_DETAIL_REFS):
        assert _key(local_id) in supervisor_refs, local_id
        assert _key(local_id) in planner_refs, local_id
        assert evidence_ref_allowed(_key(local_id), supervisor_refs), local_id
    # The Planner's typed-ref set is exactly the supplied detail_refs; the Supervisor's is
    # that set plus whatever the cards cite, so it can never be the smaller of the two.
    typed = {r for r in planner_refs if r.startswith("[")}
    assert typed <= {r for r in supervisor_refs if r.startswith("[")}
    assert "task_context" in supervisor_refs


def test_the_live_citation_list_now_validates():
    """A recorded four-ref citation list, rebuilt from the call record, validates."""
    evidence, hypothesis, candidate = _campaign_evidence()
    allowed = supervisor_allowed_refs(evidence, [hypothesis], [candidate])
    cited = [_key(CITED_BY_CARD), _key(ONLY_IN_DETAIL_REFS),
             "task_context.input_rows", "evidence.axis_stats"]
    assert [ref for ref in cited if not evidence_ref_allowed(ref, allowed)] == []
    from trex.supervisor import _validate_schema
    obj = {"abstain": False, "confidence": 0.69, "rationale": "fixture",
           "mode_mixture": {"exploit": 0.6, "rescue": 0.0, "explore": 0.4},
           "actions": [],
           "candidate_decisions": [{**_dec(candidate.candidate_id, "exploit", 1),
                                    "evidence_refs": cited}]}
    ok, why = _validate_schema(obj, known_candidate_ids={candidate.candidate_id},
                               allowed_evidence_refs=allowed)
    assert ok, why


def test_a_typed_ref_that_was_never_supplied_is_still_rejected():
    """The allowlist adds exactly the supplied rows; it does not become permissive."""
    evidence, hypothesis, candidate = _campaign_evidence()
    allowed = supervisor_allowed_refs(evidence, [hypothesis], [candidate])
    for bad in (_key(NEVER_SUPPLIED),                                   # unsupplied row
                _key(CITED_BY_CARD, archive="00000000-0000-4000-8000-000000000000"),  # foreign archive
                _key(CITED_BY_CARD, kind="candidate")):                 # wrong record kind
        assert not evidence_ref_allowed(bad, allowed), bad
    from trex.supervisor import _validate_schema
    obj = {"abstain": False, "confidence": 0.5, "rationale": "fixture",
           "mode_mixture": {"exploit": 1.0, "rescue": 0.0, "explore": 0.0},
           "actions": [],
           "candidate_decisions": [{**_dec(candidate.candidate_id, "exploit", 1),
                                    "evidence_refs": [_key(NEVER_SUPPLIED)]}]}
    ok, why = _validate_schema(obj, known_candidate_ids={candidate.candidate_id},
                               allowed_evidence_refs=allowed)
    assert not ok and "unknown_evidence_refs" in why


def test_a_legacy_campaign_without_campaign_context_is_unchanged():
    hypothesis, candidate = _hyp_and_cand("cand_legacy")
    _, evidence = case_stalled()
    assert not evidence.task_context
    allowed = supervisor_allowed_refs(evidence, [hypothesis], [candidate])
    assert not any(ref.startswith("[") for ref in allowed)
    assert not evidence_ref_allowed(_key(CITED_BY_CARD), allowed)


# --------------------------------------------------------------------------- typed-ref spelling

def test_a_differently_spelled_typed_ref_matches_the_canonical_allowed_key():
    """RecordRef.key is compact; a model may spell the same array with spaces."""
    allowed = {RecordRef(**_ref(CITED_BY_CARD)).key}
    spaced = json.dumps([ARCHIVE, "result", CITED_BY_CARD])  # json default: ", " separators
    assert spaced != RecordRef(**_ref(CITED_BY_CARD)).key
    assert evidence_ref_allowed(spaced, allowed)
    assert evidence_ref_allowed("  " + spaced + "  ", allowed)


def test_a_decoded_ref_that_is_not_allowed_is_still_unknown():
    allowed = {RecordRef(**_ref(CITED_BY_CARD)).key}
    assert not evidence_ref_allowed(json.dumps([ARCHIVE, "result", NEVER_SUPPLIED]), allowed)
    assert not evidence_ref_allowed(json.dumps([ARCHIVE, "launch", CITED_BY_CARD]), allowed)


def test_a_familiar_component_cannot_launder_a_typed_ref():
    """Matching the decoded parts individually would accept a foreign-archive citation."""
    allowed = {CITED_BY_CARD, ARCHIVE, "result", "evidence.axis_stats"}
    assert not evidence_ref_allowed(_key(CITED_BY_CARD), allowed)
    assert not evidence_ref_allowed(json.dumps([ARCHIVE, "result", CITED_BY_CARD]), allowed)
    # The bare local ID keeps its established meaning when it is itself an allowed ref.
    assert evidence_ref_allowed(CITED_BY_CARD, allowed)


def test_undecodable_citations_are_silent_non_matches_not_exceptions():
    allowed = {RecordRef(**_ref(CITED_BY_CARD)).key}
    for bad in ("[", "[not json", "[]", "[1,2,3]", '["a","b"]', '["a","b","c","d"]',
                '{"archive_id": "x"}', '["' + ARCHIVE + '","result",""]',
                '["' + ARCHIVE + '","result",null]', "[" * 200):
        assert evidence_ref_allowed(bad, allowed) is False, bad
    assert canonical_typed_ref_key("[" * 200) is None
    assert canonical_typed_ref_key(None) is None
    assert canonical_typed_ref_key("evidence.axis_stats") is None
    assert canonical_typed_ref_key([ARCHIVE, "result", CITED_BY_CARD]) == _key(CITED_BY_CARD)
