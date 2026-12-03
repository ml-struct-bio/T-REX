"""Active comparisons survive presentation pressure without becoming observations."""

from trex.tests.fixtures.campaign_control import bridge
import copy
from dataclasses import replace
import pytest
from trex import campaign_contract
from trex.decision_context import prompt_view
from trex.execution import campaign_runtime as runtime
from trex.identity import digest
from trex.evaluation_policy import record_binding
from trex.schemas import ResultRecord, to_jsonable, hypothesis_comparison_refs
from trex.tests.fixtures.campaign_control import campaign, built, card, action, launch

def test_current_card_passes_intent_validation(campaign):
    (_, evidence) = campaign
    proposal = card(evidence)
    campaign_contract.validate_intent(proposal)

def test_comparator_and_question_survive_catalog_pressure(campaign):
    (adapter, evidence) = campaign
    (hypothesis, _) = built(evidence)
    adapter.archive.append(hypothesis)
    original = next(adapter.archive.iter_records(ResultRecord))
    for i in range(150):
        adapter.archive.append(replace(original, result_id=f'new-{i}', metrics={'pLDDT': 95 + i / 1000},
            bins={**original.bins, **record_binding(adapter.evaluation_policy)}))
    context = runtime.project(adapter, evidence)
    view = prompt_view(context)
    question = view['active_question_memory'][0]
    assert question['dependencies'] == hypothesis_comparison_refs(hypothesis)
    assert question['unresolved_dependencies'] == []
    assert 'recorded_question_status' not in question and 'recorded_lifecycle_status' not in question
    assert question['observation_request_status'] == 'unobserved' and question['request_receipts'] == []
    shown = next(r for r in view['input_rows'] if r['ref']['local_id'] == original.result_id)
    assert shown['display_reason'] == 'active_question_dependency' and shown['metrics'] == original.metrics
    assert question['detail_ref'] in view['detail_refs'] and shown['ref'] in view['detail_refs']
    details = [{'row': runtime.load_snapshot(adapter, context['snapshot_id']).resolve(runtime.RecordRef(**question['detail_ref']))}]
    assert details[0]['row']['description'] == hypothesis.description
    assert not {'claim','rationale','decision_question','status','ttl_ticks'} & details[0]['row'].keys()
    assert runtime.project(adapter, evidence)['active_question_memory'] == context['active_question_memory']

def test_unresolved_revision_is_exposed_without_rebinding(campaign):
    (adapter, evidence) = campaign
    (hypothesis, _) = built(evidence)
    refs = copy.deepcopy(hypothesis.comparison_refs)
    refs[0]['ref']['row_sha256'] = digest('stale revision')
    adapter.archive.append(replace(hypothesis, comparison_refs=refs))
    context = runtime.project(adapter, evidence)
    view = prompt_view(context)
    assert view['active_question_memory'][0]['unresolved_dependencies'] == [item['ref'] for item in refs]
    assert refs[0]['ref'] not in view['detail_refs']
    # The unresolved comparator does not remove the separately valid execution parent.
    parent_ref = hypothesis.proposals[0]['execution_parent_ref']
    assert view['input_row_coverage']['protected_shown'] == 1
    assert any(row['ref'] == parent_ref and row['display_reason'] == 'active_question_dependency'
               for row in view['input_rows'])

def test_dependency_set_can_exceed_example_limit(campaign):
    (adapter, evidence) = campaign
    original = next(adapter.archive.iter_records(ResultRecord))
    for i in range(24):
        adapter.archive.append(replace(original, result_id=f'dependency-{i}'))
    context = runtime.project(adapter, evidence)
    (hypothesis, _) = built(evidence)
    refs = [r['ref'] for r in context['input_rows']]
    adapter.archive.append(replace(hypothesis, comparison_refs=[{'ref': ref} for ref in refs]))
    view = prompt_view(runtime.project(adapter, evidence))
    assert len(view['input_rows']) == 25
    assert view['input_row_coverage']['protected_shown'] == 25
    assert all((r['display_reason'] == 'active_question_dependency' for r in view['input_rows']))

def test_revised_narrative_keeps_pending_approved_execution(campaign):
    from trex.execution.control_actions import apply_actions
    (adapter, evidence) = campaign
    (hypothesis, candidate) = built(evidence)
    apply_actions(adapter, evidence.task_context, [action(evidence, candidate)], [candidate], decision_id='pending-memory', selected_launches=[launch(candidate)])
    adapter.archive.append(replace(hypothesis, description='Revised current narrative'))
    context = runtime.project(adapter, evidence)
    assert context['active_question_memory'][0]['retention_reason'] == 'pending_execution'
    assert 'recorded_lifecycle_status' not in context['active_question_memory'][0]

def test_conditioning_uses_actual_constraint_not_historical_target_label(campaign):
    from trex.schemas import to_jsonable
    (adapter, evidence) = campaign
    adapter.target = replace(adapter.target, hotspots=['A346'])
    context = runtime.project(adapter, evidence)
    view = prompt_view(context)
    assert 'generation_conditioning' not in view
    conditioning = view['target']
    assert conditioning['hotspots'] == ['A346']
    assert conditioning['target_constraint_sha256'] == digest(to_jsonable(adapter.target))
    assert context['target'] == adapter.target_profile
