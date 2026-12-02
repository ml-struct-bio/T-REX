"""Accepted interpretations belong to their call, not immutable question revisions."""
from copy import deepcopy
from dataclasses import replace
from trex import assessment_memory as memory, live_tick, planner
from trex.archive import Archive
from trex.decision_context import prompt_view, question_stub
from trex.execution import campaign_runtime as runtime
from trex.identity import digest, RecordRef
from trex.schemas import HypothesisCard, LLMCallRecord, PlannerOutput, to_jsonable
from trex.tests.fixtures.tranche_controller import bridge  # pytest fixture dependency of campaign
from trex.tests.fixtures.campaign_control import campaign
from trex.tick.proposal import ProposalPhaseDependencies, ProposalPhaseRequest, run_proposal_phase

from trex.tests.fixtures.stateless_assessment_memory import question, update, call  # noqa: F401


def test_stateless_commits_restart_predecessors_idempotence_and_immutable_scope():
    h = question()
    before = to_jsonable(h)
    first = update(h, reference_origin={'bindings': {'R1': {'local_id': 'cited'}}})
    revised, rows = memory.commit_updates([first], [h], author_call_id='call-1', created_at=10.0)
    assert revised == []
    assert len(rows) == 1
    c1 = call('call-1', rows)
    histories = memory.history_index([h], [c1])
    assert histories[h.hypothesis_id] == rows
    assert to_jsonable(h) == before and (not hasattr(h, 'assessment_history'))
    assert rows[0]['reference_origin'] == first['reference_origin']
    assert memory.commit_updates([first], [h], calls=[c1], author_call_id='call-1', created_at=999.0) == ([], [])
    rejected = []
    assert memory.commit_updates([update(h)], [h], calls=[c1], author_call_id='stale', created_at=11.0, rejections=rejected) == ([], [])
    assert rejected == [{'question_id': h.hypothesis_id, 'reason': 'archive_predecessor_changed'}]
    second = update(h, rows[0]['assessment_id'], assessment='unresolved')
    _, rows2 = memory.commit_updates([second], [h], calls=[c1], author_call_id='call-2', created_at=12.0)
    history = memory.history_index([h], [c1, call('call-2', rows2)])[h.hypothesis_id]
    assert len(history) == 2 and history[-1]['supersedes_assessment_id'] == history[0]['assessment_id']
    view = memory.view(h, {}, history=history)['scientific_assessment']
    assert view['history_count'] == 2 and view['latest']['assessment'] == 'unresolved'
    rejected = []
    assert memory.commit_updates([first], [replace(h, description='A different question')], author_call_id='changed', created_at=13.0, rejections=rejected) == ([], [])
    assert rejected[0]['reason'] == 'archive_question_revision_changed'
    changed_scope = replace(h, description='Revised interpretation of the same observations.')
    assert memory.view(changed_scope, {}, history=history)['scientific_assessment']['latest']['review_status'] == 'needs_review'
    assert to_jsonable(h) == before

def test_only_exact_committed_call_rows_replay_and_projection_is_not_a_mutable_cache():
    h = question()
    _, rows = memory.commit_updates([update(h)], [h], author_call_id='call', created_at=1.0)
    valid = call('call', rows)
    assert memory.history_index([h], [replace(valid, call_id='foreign')])[h.hypothesis_id] == []
    corrupt = deepcopy(rows)
    corrupt[0]['assessment'] = 'supported'
    assert memory.history_index([h], [call('call', corrupt)])[h.hypothesis_id] == []
    assert memory.history_index([h], [replace(valid, parse_status='schema_fail')])[h.hypothesis_id] == []
    history = memory.history_index([h], [valid])
    views = memory.project_views([h], {}, histories=history)
    views[h.hypothesis_id]['scientific_assessment']['latest']['reason'] = 'changed in a caller copy'
    assert memory.history_index([h], [valid])[h.hypothesis_id][0]['reason'] == rows[0]['reason']

def test_proposal_phase_commits_once_to_call_and_restart_recovers_interpretation(campaign, monkeypatch):
    monkeypatch.setenv('TREX_ASSESSMENT_PROFILE', memory.PROFILE)
    (adapter, evidence) = campaign
    h = question()
    adapter.archive.append(h)
    evidence = replace(evidence, task_context=runtime.project(adapter, evidence))
    accepted = update(h, archive_id=adapter.origin)
    out = PlannerOutput(True, True,  None, [], 'No new execution proposed.', '{}', {'resolved_model_status': 'verified'}, [accepted])
    request = ProposalPhaseRequest(archive=adapter.archive, evidence=evidence, active_hypotheses=[h], warmstart_missing_families=frozenset(), warmstart_seen=True, unavailable_families=frozenset(), planner_config=planner.PlannerCallConfig(), tick_id='tick-2', tick_number=2, reuse_prior_plan=False, bootstrap_seed_action_families=[])
    dependencies = ProposalPhaseDependencies(call_planner=lambda *a, **k: out, build_llm_call_record=live_tick._llm_call_record, build_prompt_audit_snapshot=lambda *a, **k: {})
    phase = run_proposal_phase(request, dependencies)
    assert not any((isinstance(row, HypothesisCard) for row in phase.records_to_append))
    committed_call = next((row for row in phase.records_to_append if isinstance(row, LLMCallRecord)))
    committed = committed_call.provider_usage[memory.COMMITTED_UPDATES]
    assert committed[0]['author_call_id'] == committed_call.call_id
    for row in phase.records_to_append:
        adapter.archive.append(row)
    adapter.archive = Archive(adapter.archive.root)
    context = runtime.project(adapter, evidence)
    restored = next((q for q in context['active_question_memory'] if q['hypothesis_id'] == h.hypothesis_id))
    assert restored['scientific_assessment']['history_count'] == 1
    assert restored['scientific_assessment']['latest']['assessment'] == 'mixed'
    assert not {'recorded_lifecycle_status', 'recorded_question_status'} & restored.keys()
    assert restored['observation_request_status'] == 'unobserved'
    assert phase.hypotheses == ()
    assert len(list(adapter.archive.iter_records(HypothesisCard))) == 1

def test_recent_stateless_presentation_is_bounded_while_older_records_remain_lookupable(campaign):
    (adapter, evidence) = campaign
    for i in range(12):
        adapter.archive.append(question(f'question-{i}'))
    context = runtime.project(adapter, evidence)
    assert len(context['active_question_memory']) == 12
    shown = prompt_view(context)
    assert len(shown['active_question_memory']) <= 8
    assert all((q['retention_reason'] == 'recent_question' for q in shown['active_question_memory']))
    oldest = context['active_question_memory'][0]
    assert oldest['retention_reason'] == 'archived_question'
    resolved = runtime.resolve_context_refs(adapter, context, [oldest['detail_ref']])
    assert resolved[0]['row']['hypothesis_id'] == 'question-0'
    assert 'status' not in resolved[0]['row']

def test_observation_progress_is_derived_without_scientific_support_or_card_mutation(monkeypatch):
    h = replace(question(), requested_observations=[{'request_id': 'measure'}])
    original = to_jsonable(h)
    receipts = [{'request_id': 'measure', 'status': 'complete', 'receipt_refs': [{'verified': True}]}]
    monkeypatch.setattr(runtime, 'question_receipts', lambda *_, **kwargs: receipts)
    derived = runtime.derived_request_completion(None, h)
    assert derived == {'observation_request_status': 'observed', 'request_receipts': receipts}
    assert to_jsonable(h) == original
    stub = question_stub({'hypothesis_id': h.hypothesis_id, **derived})
    # The LLM view adds list counts and keeps short lists (decision_context.receipts_view).
    assert stub['observation_request_status'] == 'observed'
    assert stub['request_receipts'] == [{**receipts[0], 'completed_receipt_count': 1}]
    assert not {'status', 'support_points', 'contradiction_points'} & stub.keys()




def test_assessment_rejects_untyped_or_foreign_scope_without_mutating_question():
    h = question()
    before = to_jsonable(h)
    for scope in (None, {}, {"row_sha256": digest(before)},
                  RecordRef("00000000-0000-0000-0000-000000000002", "hypothesis", h.hypothesis_id, digest(before)).to_dict()):
        rejections = []
        assert memory.commit_updates([update(h, scope_ref=scope)], [h],
            author_call_id="bad", created_at=1.0,
            archive_id="00000000-0000-0000-0000-000000000001", rejections=rejections) == ([], [])
        assert rejections == [{"question_id": h.hypothesis_id, "reason": "archive_question_scope_changed"}]
    assert to_jsonable(h) == before
