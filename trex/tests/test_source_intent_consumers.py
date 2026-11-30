"""Exact source semantics reach dependency checks and committed feedback.

Synthetic CPU records exercise existing boundaries; no provider, predictor or
worker is invoked. Source data and stored runtime bindings remain unchanged.
"""
from copy import deepcopy
from dataclasses import replace
import json

import pytest

from trex import decision_dependencies as dep
from trex.candidate_hypotheses import hypothesis_ref, hypothesis_revision_index
from trex.decision_memory import episodes
from trex.identity import RecordRef, digest
from trex.schemas import ActionCandidate, HypothesisCard, to_jsonable
from trex.tests.fixtures.decision_memory import fixture as episode_fixture

ORIGIN = "11111111-1111-4111-8111-111111111111"


def setup_case():
    rows = []
    for index, name in enumerate(("baseline", "secondary", "observe", "other-baseline", "other-observe")):
        raw = {"metrics": {"pLDDT": 80. + index}, "bins": {"evaluation_status": "complete"}}
        ref = RecordRef(ORIGIN, "result", name, digest(raw))
        rows.append({"ref": ref.to_dict(), **raw})
    refs = [row["ref"] for row in rows]
    first = HypothesisCard("H7", 1, "Original H7 question", ["evidence"],
        intent="mechanism_test", comparison_refs=[{"ref": refs[0], "primary": True}, {"ref": refs[1]}],
        requested_observations=[{"request_id": "original-observation", "kind": "af2_refold",
                                 "protocol_id": "fixture-protocol", "input_ref": refs[2]}])
    second = HypothesisCard("H8", 2, "Another independent source question", ["evidence"],
        intent="evidence_acquisition", comparison_refs=[{"ref": refs[3]}],
        requested_observations=[{"request_id": "other-observation", "kind": "af2_refold",
                                 "protocol_id": "fixture-protocol", "input_ref": refs[4]}])
    context = {"archive_id": ORIGIN, "snapshot_id": digest("source-snapshot"), "input_rows": rows}
    context["context_sha256"] = digest(context)
    candidate = ActionCandidate("candidate", [hypothesis_ref(first, archive_id=ORIGIN)],
        "secondary", "proteinmpnn_redesign", {}, intent_contract={
            "snapshot_id": context["snapshot_id"], "execution_parent_ref": refs[1],
            "primary_comparison_ref": refs[0], "frozen_parent": None, "frozen_metric_reference": None})
    obj = {"candidate_decisions": [{"candidate_id": candidate.candidate_id, "global_rank": 1}],
           "actions": [{"action": "continue", "subject_ref": {"kind": "candidate", "local_id": candidate.candidate_id}}]}
    return context, candidate, first, second, obj


def assess(context, candidate, obj, sources, rows):
    return dep.assess(obj, role="supervisor", context=context,
        payload=json.dumps({"task_context": {"input_rows": rows}}),
        candidates=[candidate], source_hypotheses=sources)


def episode(candidate, sources, extra_entries=()):
    state, summary, entries = episode_fixture()
    state["batches"]["b"]["approved_candidate"] = to_jsonable(candidate)
    entries.extend((RecordRef(**row["ref"]), {k: v for k, v in row.items() if k != "ref"})
                   for row in setup_case()[0]["input_rows"])
    entries.extend(extra_entries)
    before = deepcopy(state)
    result = episodes(ORIGIN, state, summary, entries, target_profile={}, evaluator={},
                      source_hypotheses=sources)
    assert state == before
    return result


def test_sanitized_wrapped_and_plural_dependencies_do_not_need_narrative_marker():
    context, candidate, first, second, _ = setup_case()
    wrapped = {"comparison_refs": first.comparison_refs, "requested_observations": first.requested_observations}
    bare = {"comparison_refs": [context["input_rows"][3]["ref"]]}
    refs = dep._refs([wrapped, bare, wrapped])
    assert {r["local_id"] for r in refs} == {"baseline", "secondary", "observe", "other-baseline"}
    assert len(refs) == 4


def test_actual_assessment_enrichment_retains_exact_old_question_comparisons_and_observation_input():
    context, candidate, first, second, obj = setup_case()
    latest = replace(first, description="Later contradictory question", comparison_refs=second.comparison_refs,
                     requested_observations=second.requested_observations)
    sources = hypothesis_revision_index([first, latest])
    before = to_jsonable(candidate)
    result = assess(context, candidate, obj, sources, [])
    assert len(result["proposals"]) == 2
    assert all(not row["eligible"] for row in result["proposals"])
    assert all({item["ref"]["local_id"] for item in row["required"]}
               == {"baseline", "secondary", "observe"} for row in result["proposals"])
    body = {"task_context": {"input_rows": []}}
    enriched = dep.enrich(body, context, result, max_refs=16)
    assert enriched is not None
    after = dep.assess(obj, role="supervisor", context=context, payload=json.dumps(enriched),
                       candidates=[candidate], source_hypotheses=sources)
    assert all(row["eligible"] for row in after["proposals"])
    assert to_jsonable(candidate) == before


@pytest.mark.parametrize("damage", ["missing", "latest-only", "foreign", "no-origin"])
def test_missing_exact_source_is_locally_deferred_without_fake_row_lookup(damage):
    context, candidate, first, second, obj = setup_case()
    sources = hypothesis_revision_index([first])
    if damage == "missing":
        sources = {}
    elif damage == "latest-only":
        sources = hypothesis_revision_index([replace(first, description="Latest is not original")])
    elif damage == "foreign":
        candidate = replace(candidate, hypothesis_refs=[replace(candidate.hypothesis_refs[0],
            archive_id="22222222-2222-4222-8222-222222222222")])
    else:
        context.pop("archive_id")
        context["context_sha256"] = digest({k: v for k, v in context.items() if k != "context_sha256"})
    result = assess(context, candidate, obj, sources, context["input_rows"])
    assert all(not row["eligible"] and row["source_unavailable"] for row in result["proposals"])
    assert all(row["missing"] == [] for row in result["proposals"])
    assert dep.enrich({"task_context": {}}, context, result, max_refs=16) is None
    deferred = dep.defer(obj, result)
    assert deferred["candidate_decisions"] == [] and deferred["actions"] == []
    assert obj["candidate_decisions"] and obj["actions"]


def test_every_source_comparison_and_request_participates_without_multiplying_execution():
    context, candidate, first, second, obj = setup_case()
    candidate = replace(candidate, hypothesis_refs=[*candidate.hypothesis_refs, hypothesis_ref(second, archive_id=ORIGIN)])
    sources = hypothesis_revision_index([first, second])
    result = assess(context, candidate, obj, sources, context["input_rows"][:3])
    assert len(result["proposals"]) == 2  # One choice plus its continue; not one execution per source.
    assert all({item["ref"]["local_id"] for item in row["missing"]}
               == {"other-baseline", "other-observe"} for row in result["proposals"])
    assert all(row["eligible"] for row in assess(context, candidate, obj, sources, context["input_rows"])["proposals"])
    capsules, details = episode(candidate, sources)
    questions = details[0][1]["questions"]
    assert [q["description"] for q in questions] == [first.description, second.description]
    assert list(details[0][1]["batches"]) == ["b"]
    assert {ref["local_id"] for ref in details[0][1]["dependencies"]} == {"baseline", "secondary", "other-baseline"}


def test_episode_missing_source_stays_unresolved_and_retains_known_frozen_bindings():
    context, candidate, first, second, _ = setup_case()
    capsules, details = episode(candidate, {})
    assert capsules[0]["status"] == "unresolved"
    assert details[0][1]["questions"][0]["source_intent_status"] == "unavailable"
    assert "description" not in details[0][1]["questions"][0]
    assert {ref["local_id"] for ref in details[0][1]["dependencies"]} == {"baseline", "secondary"}


@pytest.mark.parametrize("kind", ["missing-candidate", "empty-candidate", "null-contract", "zero-contract"])
def test_old_missing_or_null_episode_contract_is_unknown_without_new_source_obligation(kind):
    state, summary, entries = episode_fixture()
    if kind == "missing-candidate":
        state["batches"]["b"].pop("approved_candidate")
    elif kind == "empty-candidate":
        state["batches"]["b"]["approved_candidate"] = {}
    else:
        state["batches"]["b"]["approved_candidate"] = {"intent_contract": None if kind == "null-contract" else 0}
    before = deepcopy(state)
    capsules, details = episodes(ORIGIN, state, summary, entries, target_profile={}, evaluator={})
    assert details[0][1]["questions"][0]["intent"] is None
    assert details[0][1]["dependencies"] == []
    assert capsules[0]["status"] == "admitted_measurements_complete"
    assert state == before


@pytest.mark.parametrize("projected", [False, True])
def test_episode_fallback_accepts_only_exact_raw_snapshot_source_rows(projected):
    context, candidate, first, second, _ = setup_case()
    raw = to_jsonable(first)
    ref = hypothesis_ref(first, archive_id=ORIGIN)
    if projected:
        raw.pop("tick_created")
    capsules, details = episode(candidate, None, [(ref, raw)])
    question = details[0][1]["questions"][0]
    if projected:
        assert question["source_intent_status"] == "unavailable"
        assert capsules[0]["status"] == "unresolved"
    else:
        assert question["description"] == first.description
