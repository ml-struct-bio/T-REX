"""Context views keep prior execution, scope and protected evidence, and fail in a bounded way.

Synthetic regressions reproduce the observed failure shape; no provider or
biological qualification is claimed by these tests.
"""
import copy
import json
import pytest
from trex import campaign_contract
from trex.context_history import ParentHistoryIndex, parent_key, summary_for
from trex.context_profiles import COMPACT, configured_profile
from trex.decision_context import compact_row, prompt_view, row_stub
from trex.identity import digest
from trex.llm.context_packing import pack_request
from trex.tests.fixtures import prompt_growth as growth
from trex.tests.fixtures.campaign_control import bridge, campaign

def history_state():
    parent = growth.ref('result', '95242e9233bc2c00', 'old_revision')
    batch = {'approved_at': 1.0, 'dispatched_at': 2.0, 'dispatch_state': 'closed', 'batch_sealed': True, 'approved_candidate': {'method_family': 'proteinmpnn_redesign', 'config_delta': {'seed': 1}, 'intent_contract': {'execution_parent_ref': parent}}, 'observation_ids': ['o1', 'o1', 'o2']}
    state = {'revision': 5, 'batches': {'early': batch}, 'obligations': {'o1': {'status': 'complete', 'receipt_ref': growth.ref('result', 'child')}, 'o2': {'status': 'pending'}}}
    return (state, parent)

def test_early_closed_execution_survives_row_revision_and_idempotent_replay():
    (state, parent) = history_state()
    source = copy.deepcopy(state)
    cache = ParentHistoryIndex()
    first = cache.project(growth.ARCHIVE, state)
    assert first == cache.project(growth.ARCHIVE, state)
    assert first == ParentHistoryIndex().project(growth.ARCHIVE, state)
    (entries, summaries, coverage) = first
    newer = {**parent, 'row_sha256': 'e' * 64}
    view = summary_for(newer, summaries)
    assert view['dispatched_batches'] == 1
    assert view['expected_observations'] == 2
    assert view['observation_status_counts'] == {'complete': 1, 'pending': 1}
    assert entries[0][1]['attempts'][0]['parent_ref'] == parent
    assert entries[0][0].row_sha256 == digest(entries[0][1])
    assert coverage['ledger_revision'] == 5 and state == source
    assert summary_for(growth.ref('result', 'unseen'), summaries)['status'] == 'no_attributed_batch_in_covered_ledger'
    assert 'not a claim' in coverage['absence_meaning']
    foreign = {**newer, 'archive_id': 'foreign'}
    assert parent_key(foreign) != parent_key(parent)
    assert 'dispatched_batches' not in summary_for(foreign, summaries)

def test_decorating_current_history_views_preserves_snapshot_hashes():
    from trex.identity import EvidenceSnapshot
    (state, parent) = history_state()
    cache = ParentHistoryIndex()
    (entries, summaries, coverage) = cache.project(growth.ARCHIVE, state)
    original = copy.deepcopy(entries)
    coverage['lineage_returns_status'] = 'available'
    summaries[parent_key(parent)]['display_only'] = True
    assert entries == original
    EvidenceSnapshot(entries)
    assert cache.project(growth.ARCHIVE, state)[0] == original

def test_later_ledger_mutation_does_not_rewrite_projected_history():
    (state, parent) = history_state()
    cache = ParentHistoryIndex()
    (entries, _, _) = cache.project(growth.ARCHIVE, state)
    frozen = copy.deepcopy(entries)
    state['batches']['early']['approved_candidate']['config_delta']['seed'] = 999
    state['batches']['early']['approved_candidate']['intent_contract']['execution_parent_ref']['row_sha256'] = 'a' * 64
    assert entries == frozen
    assert cache.project(growth.ARCHIVE, state)[0] != frozen
    assert entries == frozen

def test_reserved_unknown_missing_and_config_variants_are_not_success_or_independent_replicates():
    (state, parent) = history_state()
    reserved = copy.deepcopy(state['batches']['early'])
    reserved.update(dispatch_state='reserved', dispatched_at=None, observation_ids=['o1', 'missing'])
    reserved['approved_candidate']['config_delta'] = {'seed': 2}
    state['batches']['later'] = reserved
    unknown = copy.deepcopy(reserved)
    unknown.update(dispatch_state='closed', observation_ids=[])
    state['batches']['closed_without_start_receipt'] = unknown
    (_, summaries, coverage) = ParentHistoryIndex().project(growth.ARCHIVE, state)
    view = summary_for(parent, summaries)
    assert (view['approved_batches'], view['dispatched_batches'], view['not_dispatched_batches'], view['dispatch_unknown_batches']) == (3, 1, 1, 1)
    assert view['method_config_delta_variants'] == 2
    assert view['method_family_batches'] == {'proteinmpnn_redesign': 3}
    assert view['expected_observations'] == 3
    assert view['observation_status_counts'] == {'complete': 1, 'pending': 1}
    assert coverage['status'] == 'partial' and coverage['missing_obligations'] == 1

def test_changed_obligation_invalidates_cache_even_if_ledger_revision_is_reused():
    (state, parent) = history_state()
    cache = ParentHistoryIndex()
    old = cache.project(growth.ARCHIVE, state)
    state['obligations']['o2'] = {'status': 'incomplete', 'failure_reason': 'timeout'}
    new = cache.project(growth.ARCHIVE, state)
    assert old[0][0][0] != new[0][0][0]
    assert summary_for(parent, new[1])['observation_status_counts'] == {'complete': 1, 'incomplete': 1}
    assert summary_for(parent, old[1])['observation_status_counts']['pending'] == 1

@pytest.mark.parametrize('change', ['late_arrival', 'posthoc_import', 'resume_duplicate'])
def test_historical_snapshot_does_not_reconstruct_knowledge_from_final_ledger(change):
    from trex.identity import EvidenceSnapshot
    (state, parent) = history_state()
    frozen = copy.deepcopy(state)
    cache = ParentHistoryIndex()
    old = cache.project(growth.ARCHIVE, frozen)
    snapshot = EvidenceSnapshot(old[0])
    ref = old[0][0][0]
    if change == 'late_arrival':
        state['obligations']['o2'].update(status='complete', event_time=1, available_at=100)
    elif change == 'posthoc_import':
        state['batches']['imported_later'] = copy.deepcopy(state['batches']['early'])
        state['batches']['imported_later']['available_at'] = 100
    state['revision'] += 1
    current = cache.project(growth.ARCHIVE, state)
    assert snapshot.resolve(ref)['summary'] == old[0][0][1]['summary']
    assert cache.project(growth.ARCHIVE, frozen) == old
    assert cache.project(growth.ARCHIVE, state) == current
    assert current[2]['source'] == 'all_batches_in_current_ledger'

def test_blinded_values_stay_absent_and_unknown_legacy_history_is_explicit():
    (state, parent) = history_state()
    state['obligations']['o1'] = {'status': 'complete', 'receipt_ref': None, 'L_values_withheld': True}
    state['batches']['unattributed'] = {'dispatch_state': 'closed'}
    (entries, _, coverage) = ParentHistoryIndex().project(growth.ARCHIVE, state)
    assert entries[0][1]['attempts'][0]['observations'][0]['receipt_ref'] is None
    assert coverage['status'] == 'partial' and coverage['unattributed_batches'] == 1
    assert coverage['imported_archives'] == []

def test_history_is_retained_when_parent_row_becomes_a_stub():
    (state, parent) = history_state()
    (_, summaries, _) = ParentHistoryIndex().project(growth.ARCHIVE, state)
    row = {'ref': parent, 'execution_history': summary_for(parent, summaries), 'metrics': {'x': 0.123456789}}
    compact = compact_row(row, 'active_question_dependency')
    assert row_stub(compact)['execution_history'] == row['execution_history']
    assert row_stub(compact)['metrics'] == row['metrics']

from trex.tests.fixtures.context_efficiency import protected_context  # noqa: F401


def test_all_known_dependencies_survive_selection_and_packing(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    ctx = protected_context()
    original = copy.deepcopy(ctx)
    view = prompt_view(ctx)
    required = {digest(q['dependencies'][0]) for q in ctx['active_question_memory']}
    assert len(required) > 32
    assert required <= {digest(r['ref']) for r in view['input_rows']}
    assert view['input_row_coverage']['protected_omitted'] == 0
    assert view['active_question_coverage']['omitted'] == 0
    assert view['decision_episode_memory']['retained_but_capped'] == 0
    request = pack_request({'task_context': view}, campaign_contract.system_prompt('planner'))
    packed = json.loads(request['validation_payload'])
    assert required <= {digest(r['ref']) for r in packed['task_context']['input_rows']}
    assert not request['receipt'].get('unclassified_paths')
    packed_questions = packed['task_context']['active_question_memory']
    assert {q['hypothesis_id'] for q in packed_questions} == {q['hypothesis_id'] for q in ctx['active_question_memory']}
    assert all((not q.get('stub') for q in packed_questions))
    assert ctx == original

def test_essential_overflow_is_typed_failure_not_silent_success(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    view = prompt_view(protected_context())
    with pytest.raises(ValueError, match='Mandatory context exceeds byte ceiling'):
        pack_request({'task_context': view}, campaign_contract.system_prompt('planner'), max_bytes=8000)

def test_profile_is_opt_in_and_unknown_profile_rejected():
    assert configured_profile({}) == 'legacy'
    assert configured_profile({'campaign': {'context_profile': COMPACT}}) == COMPACT
    with pytest.raises(ValueError, match='Unknown campaign.context_profile'):
        configured_profile({'campaign': {'context_profile': 'typo'}})

def test_history_enters_frozen_runtime_snapshot_and_lookup_index(campaign, monkeypatch):
    from trex.execution.campaign_runtime import project
    (adapter, evidence) = campaign
    from trex.tests.fixtures.structural_goal import structural_goal
    structural_goal(monkeypatch, adapter.target.target_id)
    adapter.config['campaign']['context_profile'] = COMPACT
    context = project(adapter, evidence)
    assert context['parent_history_coverage']['archive_id'] == adapter.origin
    assert context['context_efficiency_profile'] == COMPACT
    audit = json.loads((adapter.archive.root / "context_processing" /
                        (context["context_sha256"] + ".json")).read_text())
    stages = audit["projection_timing"]["stages"]
    assert [s["name"] for s in stages] == ["context_assembly", "snapshot_assembly", "snapshot_io", "context_finalization"]
    assert sum(s["duration_s"] for s in stages) == audit["projection_elapsed_s"]
    assert "projection_timing" not in context
    assert all(('execution_history' in row for row in context['input_rows']))
    snapshot = json.loads((adapter.archive.root / 'evidence_snapshots' / (context['snapshot_id'] + '.json')).read_text())
    index = next((e['row'] for e in snapshot['entries'] if e['ref'] == context['context_indexes']['input_rows']))
    assert all(('execution_history' in item for item in index['items']))
    for entry in snapshot['entries']:
        assert entry['ref']['row_sha256'] == digest(entry['row'])

def test_protected_memory_survives_every_packing_tier(monkeypatch):
    from trex.llm.context_packing import STEP_IMPLEMENTATIONS
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    ctx = prompt_view(protected_context())
    body = {'task_context': ctx}
    required_questions = {q['hypothesis_id'] for q in ctx['active_question_memory']}
    required_episodes = {e['decision_id'] for e in ctx['decision_episode_memory']['items'] if e['status'] == 'unresolved' or 'latest_route_operational_failure' in e['retention_reasons']}
    for tier in ('episode_stubs_8', 'question_stubs_8', 'episode_stubs_4', 'question_stubs_4', 'core_task_context', 'core_minimum', 'core_emergency'):
        STEP_IMPLEMENTATIONS[tier](body)
        ctx = body['task_context']
        assert required_questions <= {q['hypothesis_id'] for q in ctx['active_question_memory']}, tier
        assert required_episodes <= {e['decision_id'] for e in ctx['decision_episode_memory']['items']}, tier
        if tier.startswith('episode_stubs'):
            assert ctx['decision_episode_memory']['stub_form'] is False
