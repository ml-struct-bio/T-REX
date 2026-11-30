"""Known-origin assessment joins preserve raw facts and legacy interpretations.

Ledger rows are constructed fixtures; the real signature, view and projection run.
The focused qualification also exercises existing runtime/Planner integration.
"""
from copy import deepcopy
from dataclasses import replace

import pytest

from trex import assessment_memory as memory
from trex.candidate_hypotheses import hypothesis_ref
from trex.identity import RecordRef, digest
from trex.schemas import ActionCandidate, HypothesisCard, to_jsonable


LOCAL = "11111111-1111-4111-8111-111111111111"
FOREIGN = "22222222-2222-4222-8222-222222222222"


def _setup(source="none"):
    h = HypothesisCard("Q1", 1, "Assess evidence for this question.", [])
    local = hypothesis_ref(h, archive_id=LOCAL)
    refs = {
        "local": [local],
        "foreign": [hypothesis_ref(h, archive_id=FOREIGN)],
        "mixed": [hypothesis_ref(h, archive_id=FOREIGN), local],
        "older": [hypothesis_ref(replace(h, description="Earlier question text."), archive_id=LOCAL)],
        "other": [replace(local, local_id="Q2")],
        "none": [],
    }
    raw = to_jsonable(ActionCandidate("batch", refs[source], None, "complexa_beam", {}))
    state = {"archive_id": LOCAL, "batches": {"batch": {
        "approved_candidate": raw, "dispatch_state": "closed", "batch_sealed": True,
        "observation_ids": ["L"], "final_rows": [], "invalid_finals": {}}},
        "obligations": {"L": {"status": "complete",
            "receipt_ref": RecordRef(LOCAL, "receipt", "L", digest("L")).to_dict()}},
        "advisory_observations": {}}
    return h, state


def _empty(state):
    return {**state, "batches": {}, "advisory_observations": {}}


def _request(h, origin=LOCAL):
    return {"hypothesis_id": h.hypothesis_id,
            "hypothesis_ref": hypothesis_ref(h, archive_id=origin).to_dict()}


def _advisory(state, requests):
    state["advisory_observations"] = {"shared": {
        "observation_id": "shared", "requests": requests, "status": "complete",
        "receipt": {"result_ref": RecordRef(LOCAL, "result", "pose", digest("pose")).to_dict()}}}


def _assert_linkage(h, state, linked):
    before, row_hash = deepcopy(state), digest(state)
    signature = memory.evidence_signature(h, state)
    assert (signature != memory.evidence_signature(h, _empty(state))) is linked
    assert memory.project_views([h], state) == {h.hypothesis_id: memory.view(h, state)}
    assert memory.project_views([h], deepcopy(state)) == {h.hypothesis_id: memory.view(h, state)}
    assert state == before and digest(state) == row_hash


@pytest.mark.parametrize("source,linked", [
    ("local", True), ("foreign", False), ("mixed", True), ("older", True),
    ("other", False), ("none", False),
])
def test_batch_assessment_links_only_matching_known_origin(source, linked):
    h, state = _setup(source)
    _assert_linkage(h, state, linked)


@pytest.mark.parametrize("origin_form", ["missing", "none"])
@pytest.mark.parametrize("source", ["batch", "advisory", "malformed-advisory"])
def test_unspecified_origin_still_requires_complete_typed_source_refs(origin_form, source):
    h, state = _setup("foreign" if source == "batch" else "none")
    if source != "batch":
        request = _request(h, FOREIGN)
        if source == "malformed-advisory":
            request["hypothesis_ref"] = None
        _advisory(state, [request])
    if origin_form == "missing":
        del state["archive_id"]
    else:
        state["archive_id"] = None
    _assert_linkage(h, state, source != "malformed-advisory")


@pytest.mark.parametrize("case,linked", [
    ("local", True), ("foreign", False), ("older", True), ("id-mismatch", False),
    ("wrong-kind", False), ("null", False), ("missing-field", False),
    ("bad-uuid", False), ("bad-hash", False), ("non-object", False),
    ("missing-ref", False), ("no-hint", False),
])
def test_advisory_ref_agrees_with_known_archive_kind_and_question_hint(case, linked):
    h, state = _setup()
    request = _request(h, FOREIGN if case == "foreign" else LOCAL)
    if case == "older":
        request = _request(replace(h, description="Earlier question text."))
        assert request["hypothesis_ref"]["row_sha256"] != _request(h)["hypothesis_ref"]["row_sha256"]
    elif case == "id-mismatch":
        request["hypothesis_ref"]["local_id"] = "Q2"
    elif case == "wrong-kind":
        request["hypothesis_ref"]["kind"] = "result"
    elif case == "null":
        request["hypothesis_ref"] = None
    elif case == "missing-field":
        del request["hypothesis_ref"]["row_sha256"]
    elif case == "bad-uuid":
        request["hypothesis_ref"]["archive_id"] = "unknown"
    elif case == "bad-hash":
        request["hypothesis_ref"]["row_sha256"] = "unknown"
    elif case == "non-object":
        request["hypothesis_ref"] = "opaque"
    elif case == "missing-ref":
        del request["hypothesis_ref"]
    elif case == "no-hint":
        del request["hypothesis_id"]
    _advisory(state, [request])
    _assert_linkage(h, state, linked)


@pytest.mark.parametrize("include_local_q1", [False, True])
def test_shared_observation_keeps_each_valid_local_request(include_local_q1):
    h, state = _setup()
    second = replace(h, hypothesis_id="Q2")
    requests = [_request(h, FOREIGN), _request(second)]
    if include_local_q1:
        requests.append(_request(h))
    _advisory(state, requests)
    before = deepcopy(state)
    _assert_linkage(h, state, include_local_q1)
    _assert_linkage(second, state, True)
    assert memory.project_views([h, second], state) == {
        q.hypothesis_id: memory.view(q, state) for q in (h, second)}
    assert state == before


@pytest.mark.parametrize("source", ["batch", "advisory"])
def test_foreign_only_progress_does_not_request_review_but_local_progress_does(source):
    h, state = _setup("foreign" if source == "batch" else "none")
    if source == "advisory":
        _advisory(state, [_request(h, FOREIGN)])
        state["advisory_observations"]["shared"]["status"] = "pending"
    else:
        state["obligations"]["L"]["status"] = "pending"
    history = [{"assessment": "mixed", "evidence_refs": [],
        "scope_ref": hypothesis_ref(h, archive_id=LOCAL).to_dict(),
        "evidence_signature": memory.evidence_signature(h, _empty(state))}]
    assert memory.view(h, state, history=history)["scientific_assessment"]["latest"]["review_status"] == "current"
    changed = deepcopy(state)
    if source == "advisory":
        changed["advisory_observations"]["shared"]["status"] = "complete"
    else:
        changed["obligations"]["L"]["status"] = "complete"
    expected = memory.view(h, state, history=history)
    assert memory.view(h, changed, history=history) == expected
    assert memory.project_views([h], changed, histories={h.hypothesis_id: history}) == {h.hypothesis_id: expected}
    if source == "advisory":
        changed["advisory_observations"]["shared"]["requests"] = [_request(h)]
    else:
        changed["batches"]["batch"]["approved_candidate"]["hypothesis_refs"] = [_request(h)["hypothesis_ref"]]
    assert memory.view(h, changed, history=history)["scientific_assessment"]["latest"]["review_status"] == "needs_review"


@pytest.mark.parametrize("source", ["local", "advisory"])
def test_known_local_scope_does_not_rehash_valid_existing_evidence(source):
    h, state = _setup("none" if source == "advisory" else source)
    if source == "advisory":
        _advisory(state, [_request(h)])
    unscoped = deepcopy(state)
    del unscoped["archive_id"]
    assert memory.evidence_signature(h, state) == memory.evidence_signature(h, unscoped)
    assert memory.project_views([h], state) == memory.project_views([h], unscoped)


def test_projection_preserves_known_origin_without_caching_or_storing_it(monkeypatch):
    h, state = _setup("local")
    seen = []
    real_view = memory.view
    def tracked(question, scoped, **kwargs):
        seen.append(scoped.get("archive_id"))
        assert scoped.get("archive_id") == state.get("archive_id")
        return real_view(question, scoped, **kwargs)
    monkeypatch.setattr(memory, "view", tracked)
    before = deepcopy(to_jsonable(h))
    assert memory.project_views(iter([h]), state)[h.hypothesis_id] == real_view(h, state)
    state["archive_id"] = None
    assert memory.project_views([h], state)[h.hypothesis_id] == real_view(h, state)
    assert seen == [LOCAL, None]
    assert to_jsonable(h) == before
