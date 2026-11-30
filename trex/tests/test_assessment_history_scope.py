"""Assessment history retains exact question ownership and valid prior revisions.

Real replay/view/proposal/runtime paths run on CPU; predictor/LLM work is mocked.
Adversarial saved scopes are constructed fixtures, not observed live corruption.
"""
from dataclasses import replace

import pytest

from trex import assessment_memory as memory
from trex.candidate_hypotheses import hypothesis_ref
from trex.execution import campaign_runtime as runtime
from trex.schemas import to_jsonable
from trex.tests.fixtures.campaign_control import campaign  # noqa: F401
from trex.tests.fixtures.tranche_controller import bridge  # noqa: F401
from trex.tests.fixtures.stateless_assessment_memory import question, update, call

FOREIGN = "22222222-2222-4222-8222-222222222222"


def _context(campaign, monkeypatch, case, *, older=False):
    adapter, evidence = campaign
    monkeypatch.setenv("TREX_ASSESSMENT_PROFILE", memory.PROFILE)
    h = question()
    source = replace(h, description="Earlier scientific question wording.") if older else h
    scope = hypothesis_ref(source, archive_id=FOREIGN if case == "foreign" else adapter.origin).to_dict()
    if case == "wrong-kind":
        scope["kind"] = "result"
    elif case == "wrong-id":
        scope["local_id"] = "another-question"
    recorded_call, recorded_row = _stored(source, case, cid="stored-call", origin=adapter.origin)
    adapter.archive.append(h)
    adapter.archive.append(recorded_call)
    frozen_h, frozen_call = to_jsonable(h), to_jsonable(recorded_call)
    context = runtime.project(adapter, evidence)
    q = next(q for q in context["active_question_memory"] if q["hypothesis_id"] == h.hypothesis_id)
    assert to_jsonable(h) == frozen_h and to_jsonable(recorded_call) == frozen_call
    return q


@pytest.mark.parametrize("case,linked", [
    ("local", True), ("foreign", False), ("wrong-kind", False), ("wrong-id", False)])
def test_runtime_assessment_history_respects_full_known_question_identity(campaign, monkeypatch, case, linked):
    q = _context(campaign, monkeypatch, case)
    if linked:
        assert q["scientific_assessment"]["history_count"] == 1
    else:
        assert "scientific_assessment" not in q


def test_same_archive_earlier_assessment_revision_stays_visible_as_needing_review(campaign, monkeypatch):
    q = _context(campaign, monkeypatch, "local", older=True)
    assert q["scientific_assessment"]["history_count"] == 1
    assert q["scientific_assessment"]["latest"]["review_status"] == "needs_review"

from copy import deepcopy

from trex import live_tick, planner
from trex.archive import Archive
from trex.identity import digest
from trex.schemas import LLMCallRecord, PlannerOutput
from trex.tick.proposal import ProposalPhaseDependencies, ProposalPhaseRequest, run_proposal_phase

LOCAL = "11111111-1111-4111-8111-111111111111"
CASES = [
    ("local", True), ("foreign", False), ("wrong-kind", False), ("wrong-id", False),
    ("missing-hash", False), ("non-object", False), ("hash-only", False),
    ("none", False), ("absent", False), ("partial-typed", False),
]


def _scope(h, origin, case):
    ref = hypothesis_ref(h, archive_id=FOREIGN if case == "foreign" else origin).to_dict()
    if case == "wrong-kind":
        ref["kind"] = "result"
    elif case == "wrong-id":
        ref["local_id"] = "another-question"
    elif case == "missing-hash":
        del ref["row_sha256"]
    elif case == "non-object":
        return "opaque"
    elif case == "hash-only":
        return {"row_sha256": ref["row_sha256"]}
    elif case == "none":
        return None
    elif case == "partial-typed":
        return {"kind": "hypothesis", "row_sha256": ref["row_sha256"]}
    return ref


def _stored(h, case, *, cid="stored", origin=LOCAL, previous=None, calls=()):
    # Deliberately corrupt only a saved scope, then retain valid author/update
    # authentication so the identity boundary, not a bad checksum, is exercised.
    _, rows = memory.commit_updates([update(h, previous, archive_id=origin)], [h], calls=calls, author_call_id=cid, created_at=1.)
    assert len(rows) == 1
    row = deepcopy(rows[0])
    if case == "absent":
        row.pop("scope_ref")
    else:
        row["scope_ref"] = _scope(h, origin, case)
    body = {k: v for k, v in row.items() if k not in {"assessment_id", "author_call_id", "created_at"}}
    row["assessment_id"] = digest({"author_call_id": cid, "update": body})
    return call(cid, [row]), row


@pytest.mark.parametrize("case,linked", CASES)
def test_replay_and_direct_view_share_known_scope_without_mutating_saved_rows(case, linked):
    h = question()
    recorded, row = _stored(h, case)
    before = to_jsonable(recorded)
    unscoped = memory.history_index([h], [recorded])[h.hypothesis_id]
    # This separately supplied view also has a known origin.
    direct = memory.view(h, {"archive_id": LOCAL}, history=unscoped)
    assert ("scientific_assessment" in direct) is linked
    scoped = memory.history_index([h], [recorded], archive_id=LOCAL)[h.hypothesis_id]
    assert scoped == ([row] if linked else [])
    projected = memory.project_views([h], {"archive_id": LOCAL},
        histories={h.hypothesis_id: unscoped})[h.hypothesis_id]
    assert projected == direct
    assert to_jsonable(recorded) == before


@pytest.mark.parametrize("case", ["foreign"])
@pytest.mark.parametrize("explicit_none", [False, True])
def test_unspecified_scope_preserves_complete_typed_foreign_history(case, explicit_none):
    h = question()
    recorded, row = _stored(h, case)
    kwargs = {"archive_id": None} if explicit_none else {}
    history = memory.history_index([h], [recorded], **kwargs)[h.hypothesis_id]
    assert history == [row]
    assert memory.view(h, {}, history=history)["scientific_assessment"]["history_count"] == 1


@pytest.mark.parametrize("case", ["foreign", "wrong-kind", "wrong-id", "missing-hash", "non-object", "partial-typed"])
def test_known_scope_rejects_invalid_new_interpretation_individually(case):
    h = question()
    incoming = update(h, scope_ref=_scope(h, LOCAL, case))
    before = deepcopy(incoming)
    rejected = []
    assert memory.commit_updates([incoming], [h], author_call_id="new", created_at=2.,
        archive_id=LOCAL, rejections=rejected) == ([], [])
    assert rejected == [{"question_id": h.hypothesis_id, "reason": "archive_question_scope_changed"}]
    assert incoming == before


@pytest.mark.parametrize("case", ["local"])
def test_valid_local_commits_keep_idempotence(case):
    h = question()
    incoming = update(h, scope_ref=_scope(h, LOCAL, case))
    _, rows = memory.commit_updates([incoming], [h], author_call_id="new", created_at=2., archive_id=LOCAL)
    assert len(rows) == 1 and rows[0]["scope_ref"] == incoming["scope_ref"]
    saved = call("new", rows)
    assert memory.commit_updates([incoming], [h], calls=[saved], author_call_id="new",
        created_at=999., archive_id=LOCAL) == ([], [])
    assert memory.history_index([h], [saved], archive_id=LOCAL)[h.hypothesis_id] == rows


def test_valid_archive_still_rejects_a_fresh_commit_for_a_different_revision():
    h = question()
    incoming = update(h, scope_ref=hypothesis_ref(
        replace(h, description="Earlier description."), archive_id=LOCAL).to_dict())
    rejected = []
    assert memory.commit_updates([incoming], [h], author_call_id="new", created_at=2.,
        archive_id=LOCAL, rejections=rejected) == ([], [])
    assert rejected == [{"question_id": h.hypothesis_id, "reason": "archive_question_revision_changed"}]


def test_excluded_foreign_predecessor_is_not_silently_rewired():
    h = question()
    foreign, old = _stored(h, "foreign")
    local, later = _stored(h, "local", cid="later", previous=old["assessment_id"], calls=[foreign])
    assert memory.history_index([h], [foreign, local], archive_id=LOCAL)[h.hypothesis_id] == []
    # Without an archive scope, the existing predecessor chain is kept.
    assert memory.history_index([h], [foreign, local])[h.hypothesis_id] == [old, later]


def _proposal(adapter, evidence, updates, proposed):
    output = PlannerOutput(True, False,  None, [proposed], "Fixture proposal.", "{}",
        {"resolved_model_status": "verified"}, updates)
    request = ProposalPhaseRequest(archive=adapter.archive, evidence=evidence, active_hypotheses=[],
        warmstart_missing_families=frozenset(), warmstart_seen=True, unavailable_families=frozenset(),
        planner_config=planner.PlannerCallConfig(), tick_id="history-scope-commit", tick_number=2,
        reuse_prior_plan=False, bootstrap_seed_action_families=[])
    dependencies = ProposalPhaseDependencies(call_planner=lambda *a, **k: output,
        build_llm_call_record=live_tick._llm_call_record, build_prompt_audit_snapshot=lambda *a, **k: {})
    return run_proposal_phase(request, dependencies)


def test_actual_proposal_commit_and_resume_ignore_a_foreign_history_predecessor(campaign, monkeypatch):
    adapter, evidence = campaign
    monkeypatch.setenv("TREX_ASSESSMENT_PROFILE", memory.PROFILE)
    h, proposed = question(), question("next-strategy")
    saved, _ = _stored(h, "foreign", origin=adapter.origin)
    adapter.archive.append(h)
    adapter.archive.append(saved)
    before_h, before_call = to_jsonable(h), to_jsonable(saved)
    evidence = replace(evidence, task_context=runtime.project(adapter, evidence))
    incoming = update(h, scope_ref=hypothesis_ref(h, archive_id=adapter.origin).to_dict())
    phase = _proposal(adapter, evidence, [incoming], proposed)
    committed = next(row for row in phase.records_to_append if isinstance(row, LLMCallRecord))
    rows = committed.provider_usage[memory.COMMITTED_UPDATES]
    assert len(rows) == 1 and rows[0]["supersedes_assessment_id"] is None
    assert phase.hypotheses == (proposed,)
    for row in phase.records_to_append:
        adapter.archive.append(row)
    adapter.archive = Archive(adapter.archive.root)
    projected = runtime.project(adapter, evidence)
    q = next(q for q in projected["active_question_memory"] if q["hypothesis_id"] == h.hypothesis_id)
    assert q["scientific_assessment"]["history_count"] == 1
    assert q["scientific_assessment"]["latest"]["author_call_id"] == committed.call_id
    assert to_jsonable(h) == before_h and to_jsonable(saved) == before_call


def test_invalid_advisory_commit_does_not_discard_planner_action_cards(campaign, monkeypatch):
    adapter, evidence = campaign
    monkeypatch.setenv("TREX_ASSESSMENT_PROFILE", memory.PROFILE)
    h, proposed = question(), question("next-strategy")
    adapter.archive.append(h)
    evidence = replace(evidence, task_context=runtime.project(adapter, evidence))
    incoming = update(h, scope_ref=hypothesis_ref(h, archive_id=FOREIGN).to_dict())
    phase = _proposal(adapter, evidence, [incoming], proposed)
    committed = next(row for row in phase.records_to_append if isinstance(row, LLMCallRecord))
    assert phase.hypotheses == (proposed,)
    assert not committed.provider_usage.get(memory.COMMITTED_UPDATES)
    assert committed.provider_usage["assessment_commit_rejections"] == [
        {"question_id": h.hypothesis_id, "reason": "archive_question_scope_changed"}]
