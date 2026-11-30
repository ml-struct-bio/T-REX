"""Candidate packing preserves the existing role without interpreting it again.

Real Supervisor rows exercise effective-role rendering and campaign metadata.
Raw dictionary cases protect missing/null/falsy presentation semantics of recorded rows.
No predictor, provider, archive write or alternate role classifier is used.
"""
from copy import deepcopy

import pytest

from trex import refilter_roles, supervisor
from trex.identity import digest
from trex.llm.context_packing import _candidates, _core_candidates
from trex.schemas import ActionCandidate, to_jsonable


CANONICAL = "canonical_score_conversion"
ADVISORY = "parent_model_refold"
MISSING = object()
PATHS = {
    "compact": (_candidates,),
    "core": (_core_candidates,),
    "compact-to-core": (_candidates, _core_candidates),
}
RENDERED_CASES = [
    pytest.param("ordinary-af2", None, "structure_refilter", ADVISORY, id="ordinary-null"),
    pytest.param("chain_inferred-af2", None, "structure_refilter", CANONICAL, id="chain-null"),
    pytest.param("chain_explicit-advisory", ADVISORY, "structure_refilter", ADVISORY,
                 id="explicit-advisory-overrides-prefix"),
    pytest.param("ordinary-explicit-canonical", CANONICAL, "structure_refilter", CANONICAL,
                 id="explicit-canonical"),
    pytest.param("non-af2", None, "complexa_best_of_n", None, id="non-af2-null"),
]


def pack_row(row, path):
    before = deepcopy(row)
    payload = {"candidates": [row]}
    for step in PATHS[path]:
        step(payload)
    assert row == before, "Packing must not rewrite its supplied full/source row"
    return payload["candidates"][0]


@pytest.mark.parametrize("profile", ["target_frame_campaign"], ids=["modern"])
@pytest.mark.parametrize("candidate_id, raw_role, family, effective_role", RENDERED_CASES)
def test_rendered_role_survives_every_candidate_reduction(
        monkeypatch, profile, candidate_id, raw_role, family, effective_role):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", profile)
    candidate = ActionCandidate(candidate_id, [], "R21", family,
                                {"num_recycles": 6}, refilter_role=raw_role)
    before = deepcopy(to_jsonable(candidate))
    before_hash = digest(before)
    row = supervisor._candidate_for_prompt(candidate)
    assert "refilter_role" in row and row["refilter_role"] == effective_role
    if profile != "legacy":
        assert "score_credit_basis" not in row
    for path in PATHS:
        packed = pack_row(row, path)
        assert "refilter_role" in packed, path
        assert packed["refilter_role"] == effective_role, path
        for field in ("candidate_id", "method_family", "config_delta", "parent_result_id", "hypothesis_refs"):
            assert packed[field] == row[field], (path, field)
        if profile != "legacy":
            assert "score_credit_basis" not in packed
    assert to_jsonable(candidate) == before
    assert digest(to_jsonable(candidate)) == before_hash


@pytest.mark.parametrize("recorded", [MISSING, None, "", False, "recorded-unknown-role"],
                         ids=["absent", "null", "empty", "false", "unknown"])
def test_raw_role_presence_and_value_are_not_reinterpreted(monkeypatch, recorded):
    # Raw recorded/presentation dictionaries must be transported faithfully;
    # these falsy/unknown values are not claims about validated current actions.
    def forbidden(*args, **kwargs):
        raise AssertionError("The packer must not infer a role from IDs or parameters")
    monkeypatch.setattr(refilter_roles, "infer_refilter_role", forbidden)
    row = {"candidate_id": "chain_raw-history", "method_family": "structure_refilter",
           "config_delta": {"num_recycles": 6}, "parent_result_id": "R21",
           "hypothesis_refs": [], "intent_contract": {}}
    if recorded is not MISSING:
        row["refilter_role"] = recorded
    for path in PATHS:
        packed = pack_row(row, path)
        if recorded is MISSING:
            assert "refilter_role" not in packed, path
        else:
            assert "refilter_role" in packed, path
            assert type(packed["refilter_role"]) is type(recorded), path
            assert packed["refilter_role"] == recorded, path


@pytest.mark.parametrize("marker,path", [
    ("compact", "compact"), ("core", "core"), ("compact", "compact-to-core"),
], ids=["already-compact", "already-core", "old-compact-to-core"])
def test_already_packed_history_without_role_does_not_acquire_one(monkeypatch, marker, path):
    def forbidden(*args, **kwargs):
        raise AssertionError("Missing historical role must not be reconstructed")
    monkeypatch.setattr(refilter_roles, "infer_refilter_role", forbidden)
    row = {"candidate_id": "chain_old-packed", "method_family": "structure_refilter",
           "config_delta": {}, "parent_result_id": "R21", marker: True}
    packed = pack_row(row, path)
    assert "refilter_role" not in packed
    assert packed["candidate_id"] == row["candidate_id"]


@pytest.mark.parametrize("step", [_candidates, _core_candidates], ids=["compact", "core"])
def test_repeated_same_step_keeps_present_roles_and_does_not_rewrite_rows(step):
    rows = [{"candidate_id": "role-" + role, "method_family": "structure_refilter",
             "config_delta": {}, "parent_result_id": "R21", "intent_contract": {},
             "refilter_role": role} for role in (CANONICAL, ADVISORY)]
    originals = deepcopy(rows)
    payload = {"candidates": rows}
    step(payload)
    assert [row.get("refilter_role") for row in payload["candidates"]] == [CANONICAL, ADVISORY]
    first = deepcopy(payload)
    assert step(payload) is None
    assert payload == first
    assert rows == originals
