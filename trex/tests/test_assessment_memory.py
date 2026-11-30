"""Scientific interpretations stay revisable, scoped, advisory and call-local."""
import copy
import json
from dataclasses import replace
from unittest.mock import MagicMock
import pytest
from trex import assessment_memory as memory, campaign_contract, planner
from trex.context_profiles import SHARED_EVIDENCE, REFERENCE_ALIASES
from trex.execution import campaign_runtime as runtime
from trex.identity import digest, RecordRef
from trex.schemas import HypothesisCard, LLMCallRecord, to_jsonable
from trex.tests.fixtures.tranche_controller import bridge  # pytest fixture dependency of campaign
from trex.tests.fixtures.campaign_control import campaign, card, built
from trex.tests.fixtures.output_contract_v2 import response, profile

from trex.tests.fixtures.assessment_memory import (  # noqa: F401
    setup_question,
    update_for,
    invoke,
    save_assessments,
)


def test_real_planner_multitick_revision_contrary_refs_and_restart(campaign, monkeypatch):
    from trex.archive import Archive
    adapter, evidence, original = setup_question(campaign, monkeypatch)
    original_row = to_jsonable(original)
    history = []
    for i, state in enumerate(('unresolved', 'supported', 'contradicted', 'mixed', 'unresolved')):
        update = update_for(evidence, original, state)
        update['evidence_refs'] *= 3
        if i == 2:
            update['contrary_evidence_refs'] = [update['evidence_refs'][0]]
        out, _ = invoke(evidence, [update], monkeypatch)
        assert not out.usage.get('assessment_rejections') and len(out.assessment_updates) == 1
        accepted = out.assessment_updates[0]
        assert len(accepted['evidence_refs']) == 1
        rows = save_assessments(adapter, out.assessment_updates, f'call-{i}', i)
        assert len(rows) == 1 and to_jsonable(original) == original_row
        next_history = memory.history_index([original], adapter.archive.iter_records(LLMCallRecord), archive_id=adapter.origin)[original.hypothesis_id]
        assert next_history[:-1] == history
        history = next_history
        assert memory.commit_updates(out.assessment_updates, [original], calls=adapter.archive.iter_records(LLMCallRecord),
            archive_id=adapter.origin, author_call_id=f'call-{i}', created_at=999) == ([], [])
        context = runtime.project(adapter, evidence, slots=2)
        evidence = profile(replace(evidence, task_context=context))
        current = context['active_question_memory'][0]['scientific_assessment']
        assert current['latest']['assessment'] == state and current['history_count'] == i + 1
        if i >= 2:
            assert current['prior_contrary_refs'] == accepted['evidence_refs']
    reopened = Archive(adapter.archive.root)
    assert len(list(reopened.iter_records(HypothesisCard))) == 1
    assert memory.history_index([original], reopened.iter_records(LLMCallRecord), archive_id=adapter.origin)[original.hypothesis_id] == history
    assert history[-1]['supersedes_assessment_id'] == history[-2]['assessment_id']

@pytest.mark.parametrize('malformed', [37, {'input_ref': 'not-an-alias'}, [7], [{'question_id': []}], [{'question_id': 'absent', 'assessment': 'supported'}]])
@pytest.mark.parametrize('aliases', [False, True])
def test_bad_optional_updates_never_discard_valid_actions(campaign, monkeypatch, malformed, aliases):
    (adapter, evidence, hypothesis) = setup_question(campaign, monkeypatch)
    if aliases:
        ctx = {**evidence.task_context, 'reference_profile': REFERENCE_ALIASES}
        ctx['context_sha256'] = digest({k: v for (k, v) in ctx.items() if k != 'context_sha256'})
        evidence = replace(evidence, task_context=ctx)
    (out, _) = invoke(evidence, malformed, monkeypatch, aliases=aliases)
    assert out.assessment_updates == []
    assert out.usage.get('assessment_rejections') or out.usage.get('reference_restoration', {}).get('rejections')

def test_stale_missing_unshown_references_and_model_provenance_are_local(campaign, monkeypatch):
    (_, evidence, hypothesis) = setup_question(campaign, monkeypatch)
    cases = [update_for(evidence, hypothesis, supersedes_assessment_id='invented'), update_for(evidence, hypothesis, evidence_refs=12), update_for(evidence, hypothesis, evidence_refs=[{**evidence.task_context['input_rows'][0]['ref'], 'row_sha256': 'f' * 64}]), update_for(evidence, hypothesis, reference_origin={'invented': True}), update_for(evidence, hypothesis, evidence_refs=[{'archive_id': 1, 'kind': 'result', 'local_id': 'x', 'row_sha256': 'a' * 64}]), update_for(evidence, hypothesis, assessment_id='model-owned-not-allowed')]
    for bad in cases:
        (out, _) = invoke(evidence, [bad, update_for(evidence, hypothesis)], monkeypatch)
        assert len(out.assessment_updates) == 1 and len(out.usage['assessment_rejections']) == 1

def test_linked_observation_changes_request_review_not_scientific_refutation(campaign, monkeypatch):
    adapter, evidence, hypothesis = setup_question(campaign, monkeypatch)
    ref = RecordRef(adapter.origin, 'hypothesis', hypothesis.hypothesis_id, digest(to_jsonable(hypothesis))).to_dict()
    state = {'archive_id': adapter.origin, 'batches': {'b': {'approved_candidate': {'hypothesis_refs': [ref]},
        'dispatch_state': 'started', 'observation_ids': ['o']}}, 'obligations': {'o': {'status': 'pending'}}, 'revision': 1}
    sig = memory.evidence_signature(hypothesis, state)
    row = {'question_id': hypothesis.hypothesis_id, 'assessment': 'supported', 'reason': 'limited support',
        'evidence_refs': [], 'evidence_signature': sig, 'scope_ref': ref}
    _, history = memory.commit_updates([row], [hypothesis], archive_id=adapter.origin, author_call_id='c', created_at=1)
    state['revision'] = 99
    assert memory.view(hypothesis, state, history=history)['scientific_assessment']['latest']['review_status'] == 'current'
    state['batches']['b']['final_rows'] = [{'source_ref': evidence.task_context['input_rows'][0]['ref']}]
    assert memory.view(hypothesis, state, history=history)['scientific_assessment']['latest']['review_status'] == 'needs_review'
    state['batches']['b'].pop('final_rows')
    state['obligations']['o']['status'] = 'incomplete'
    result = memory.view(hypothesis, state, history=history)['scientific_assessment']['latest']
    assert result['review_status'] == 'needs_review' and result['assessment'] == 'supported'
    assert not hasattr(hypothesis, 'assessment_history')

def test_older_interpretation_stays_discoverable_without_mutating_question(campaign, monkeypatch):
    adapter, evidence, hypothesis = setup_question(campaign, monkeypatch)
    out, _ = invoke(evidence, [update_for(evidence, hypothesis, 'unresolved')], monkeypatch)
    save_assessments(adapter, out.assessment_updates, 'c', 1)
    for i in range(12):
        adapter.archive.append(replace(hypothesis, hypothesis_id=f'new-{i}', tick_created=10+i))
    context = runtime.project(adapter, evidence, slots=2)
    q = next(q for q in context['active_question_memory'] if q['hypothesis_id'] == hypothesis.hypothesis_id)
    assert q['scientific_assessment']['latest']['assessment'] == 'unresolved'
    assert 'recorded_lifecycle_status' not in q and 'recorded_question_status' not in q

def test_alias_prose_keeps_original_binding_in_next_packed_context(campaign, monkeypatch):
    from trex.llm.context_packing import pack_request
    from trex.reference_transport import AliasDialogue
    (adapter, evidence, hypothesis) = setup_question(campaign, monkeypatch)
    ctx = {**evidence.task_context, 'reference_profile': REFERENCE_ALIASES}
    ctx['context_sha256'] = digest({k: v for (k, v) in ctx.items() if k != 'context_sha256'})
    evidence = replace(evidence, task_context=ctx)
    (out, _) = invoke(evidence, [update_for(evidence, hypothesis)], monkeypatch, aliases=True)
    saved = save_assessments(adapter, out.assessment_updates, 'alias-call', 1)[0]
    origin = saved['reference_origin']
    assert origin['bindings'] and out.assessment_updates[0]['evidence_refs'][0] in origin['bindings'].values()
    ctx = runtime.project(adapter, evidence, slots=2)
    ctx['context_efficiency_profile'] = SHARED_EVIDENCE
    ref = out.assessment_updates[0]['evidence_refs'][0]
    ctx['detail_refs'].append({**ref, 'kind': 'evidence', 'local_id': '00-new'})
    ctx['context_sha256'] = digest({k: v for (k, v) in ctx.items() if k != 'context_sha256'})
    body = json.loads(planner.build_user_prompt(replace(evidence, task_context=ctx), [], []))
    packed = pack_request(body, 'Review scientific interpretations.', max_bytes=2000000)
    new = AliasDialogue(ctx, 'planner')
    sent = json.loads(new.encode(packed)['payload'])
    latest = sent['task_context']['active_question_memory'][0]['scientific_assessment']['latest']
    assert latest['reference_origin'] == origin
    assert latest['reason'] == saved['reason']
    for (alias, old_ref) in origin['bindings'].items():
        assert new.aliases[alias] != old_ref
    assert not packed['receipt'].get('unclassified_paths')

def test_proposal_phase_persists_revision_with_real_call_record(campaign, monkeypatch):
    from trex import live_tick
    from trex.tick.proposal import ProposalPhaseRequest, ProposalPhaseDependencies, run_proposal_phase
    from trex.schemas import LLMCallRecord
    (adapter, evidence, hypothesis) = setup_question(campaign, monkeypatch)
    (out, _) = invoke(evidence, [update_for(evidence, hypothesis, 'mixed')], monkeypatch)
    request = ProposalPhaseRequest(archive=adapter.archive, evidence=evidence, active_hypotheses=[hypothesis], warmstart_missing_families=frozenset(), warmstart_seen=True, unavailable_families=frozenset(), planner_config=planner.PlannerCallConfig(), tick_id='tick-2', tick_number=2, reuse_prior_plan=False, bootstrap_seed_action_families=[])
    dependencies = ProposalPhaseDependencies(call_planner=lambda *a, **k: out, build_llm_call_record=live_tick._llm_call_record, build_prompt_audit_snapshot=lambda *a, **k: {})
    phase = run_proposal_phase(request, dependencies)
    revised = [r for r in phase.records_to_append if isinstance(r, (HypothesisCard,)) and r.hypothesis_id == hypothesis.hypothesis_id]
    assert revised == []
    call = next((r for r in phase.records_to_append if isinstance(r, LLMCallRecord)))
    committed = call.provider_usage[memory.COMMITTED_UPDATES]
    assert committed[0]['author_call_id'] == call.call_id
    assert committed[0]['input_sha256'] == out.usage['input_artifact']['sha256']
    for record in phase.records_to_append:
        adapter.archive.append(record)
    following = runtime.project(adapter, evidence, slots=2)
    q = next((q for q in following['active_question_memory'] if q['hypothesis_id'] == hypothesis.hypothesis_id))
    assert q['scientific_assessment']['latest']['assessment'] == 'mixed'
    assert 'recorded_question_status' not in q
    assert phase.hypotheses == tuple(out.cards)

def test_concurrent_question_change_is_recorded_as_local_deferral(campaign, monkeypatch):
    (adapter, evidence, hypothesis) = setup_question(campaign, monkeypatch)
    (out, _) = invoke(evidence, [update_for(evidence, hypothesis)], monkeypatch)
    altered = replace(hypothesis, description='A different scientific question')
    rejected = []
    assert memory.commit_updates(out.assessment_updates, [altered], archive_id=adapter.origin, author_call_id='c', created_at=1, rejections=rejected) == ([], [])
    assert rejected == [{'question_id': hypothesis.hypothesis_id, 'reason': 'archive_question_revision_changed'}]

def test_signature_excludes_blinded_observation_values_and_updates_are_opt_in(campaign, monkeypatch):
    from trex.proton import blinding
    from trex.campaign.execution_policy import ExecutionConfig
    (_, evidence, hypothesis) = setup_question(campaign, monkeypatch)
    state = {'batches': {}, 'obligations': {}, 'advisory_observations': {'hidden': {'requests': [{'hypothesis_id': hypothesis.hypothesis_id}], 'metrics': {'pH': 1.0}}}}
    blind = {'obligations': set(), 'observations': {'hidden'}}

    def signature():
        return memory.evidence_signature(hypothesis, blinding.visible_observation_state(blinding.redacted_state(state, blind), blind))
    original = signature()
    state['advisory_observations']['hidden']['metrics']['pH'] = 1000.0
    assert signature() == original
    base = {'tranche_config_path': str(campaign[0].archive.root / 'tranche_controller_config.json')}
    assert ExecutionConfig.parse(base).environment()['TREX_ASSESSMENT_PROFILE'] == 'legacy'
    assert ExecutionConfig.parse({**base, 'assessment_profile': memory.PROFILE}).environment()['TREX_ASSESSMENT_PROFILE'] == memory.PROFILE
    monkeypatch.setenv('TREX_ASSESSMENT_PROFILE', 'legacy')
    (out, _) = invoke(evidence, [update_for(evidence, hypothesis)], monkeypatch)
    assert not out.assessment_updates and out.usage['assessment_rejections'][0]['reason'] == 'assessment_profile_disabled'

def test_exact_lookup_allows_an_omitted_old_question_without_expanding_default_view(campaign, monkeypatch):
    (adapter, evidence, hypothesis) = setup_question(campaign, monkeypatch)
    update = update_for(evidence, hypothesis)
    (out, client) = invoke(evidence, [update], monkeypatch)
    context = evidence.task_context
    body = json.loads(planner.build_user_prompt(evidence, [], []))
    body['task_context']['active_question_memory'] = []
    (good, bad) = memory.prepare([update], context=context, user_payload=json.dumps(body), usage=out.usage)
    assert not good and bad[0]['reason'] == 'question_not_supplied'
    ref = context['active_question_memory'][0]['detail_ref']
    expansion = runtime.resolve_context_refs(adapter, context, [ref])[0]
    body['context_expansions'] = [expansion]
    (good, bad) = memory.prepare([update], context=context, user_payload=json.dumps(body), usage=out.usage)
    assert len(good) == 1 and (not bad)
    body['context_expansions'][0]['row']['description'] = 'forged replacement'
    (good, bad) = memory.prepare([update], context=context, user_payload=json.dumps(body), usage=out.usage)
    assert not good and bad[0]['reason'] == 'question_not_supplied'

