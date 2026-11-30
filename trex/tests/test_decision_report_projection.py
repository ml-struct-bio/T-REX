"""Adversarial read-only explanation/identity boundaries, without model calls."""
import copy
import json

import pytest

from trex.reporting.decisions import decision_view
from trex.tests.fixtures.live_campaign_view import archive, rows
from trex.reporting import view


from trex.tests.fixtures.decision_report_projection import example  # noqa: F401


def test_report_preserves_reasons_unknown_outcomes_and_alias_origin():
    args = example(); before = copy.deepcopy(args)
    result = decision_view(*args)
    row = result['proposals'][0]
    assert args == before
    assert row['citations_as_recorded']['evidence_refs'] == ['R17']
    assert result['input_rounds'][0]['snapshot_id'] == 'old-view'
    assert row['reasoning_trace'] == json.loads(args[0]['response_text'])['candidate_decisions'][0]['reasoning_trace']
    assert 'sequence change may help' in row['reasoning_trace']
    assert row['eventual_outcome']['observation_states'] == {'pending': 1}
    assert row['eventual_outcome']['incremental_su'] is None
    assert row['eventual_outcome']['native_batch_gpu_h'] == .2


@pytest.mark.parametrize('comparisons', [None, [], [{'local_id': 'as-recorded-baseline'}]])
def test_report_keeps_comparison_choice_separate_from_evidence_and_parent(comparisons):
    proposal = {'description': 'Try a new setup from accumulated route outcomes',
                'evidence_refs': ['evidence.route_values'],
                'execution_parent_ref': {'local_id': 'different-execution-parent'}}
    if comparisons is not None:
        proposal['comparison_refs'] = comparisons
    if comparisons == []:
        proposal['description'] += '. Exploration; no measured improvement is claimed'
    call = {'response_text': json.dumps({'cards': [proposal]})}
    before = copy.deepcopy(call)
    row = decision_view(call, {}, [])['proposals'][0]
    assert call == before
    expected = {key: proposal[key] for key in ('evidence_refs', 'comparison_refs', 'execution_parent_ref')
                if key in proposal}
    assert row['citations_as_recorded'] == expected
    assert row['description'] == proposal['description']
    assert row['eventual_outcome']['status'] == 'unavailable'
    assert row['launch_records'] == []  # Display never creates execution authority.


@pytest.mark.parametrize('damage', ['wrong_tick', 'wrong_candidate', 'duplicate_batch'])
def test_no_join_by_ordinal_or_reused_candidate_alone(damage):
    call, actions, batches = example()
    if damage == 'wrong_tick': batches[0]['approved_launch'] = {**batches[0]['approved_launch'], 'tick_id': 'late'}
    if damage == 'wrong_candidate': batches[0]['approved_launch'] = {**batches[0]['approved_launch'], 'candidate_id': 'c2'}
    if damage == 'duplicate_batch': batches += copy.deepcopy(batches)
    row = decision_view(call, actions, batches)['proposals'][0]
    assert row['eventual_outcome']['status'] == ('ambiguous' if damage == 'duplicate_batch' else 'unavailable')


def test_repeated_call_not_claimed_as_cause_and_missing_ids_never_match():
    call, actions, batches = example()
    for identity in ('first', 'redecision'):
        result = decision_view({**call, 'call_id': identity}, actions, batches)
        assert 'No call-level causal attribution' in result['proposals'][0]['join_scope']
    call['response_text'] = json.dumps({'cards': [{'description': 'new route'}], 'candidate_decisions': [{}]})
    actions['dispatch_records.jsonl'].append({'tick_id': 'middle'})
    result = decision_view(call, actions, batches)
    assert all(not row['dispatch_records'] for row in result['proposals'])


def test_async_dispatch_links_by_exact_launch_identity_not_current_tick():
    call, actions, batches = example()
    late = {**actions['dispatch_records.jsonl'][0], 'tick_id': 'later'}
    wrong_launch = {**late, 'launch_id': 'other-launch'}
    wrong_candidate = {**late, 'candidate_id': 'other-candidate'}
    value = decision_view(call, actions, batches, dispatch_records=[late, wrong_launch, wrong_candidate])
    assert value['proposals'][0]['dispatch_records'] == [late]


@pytest.mark.parametrize('response', [None, '', '[1,2]', '```json\n{}\n```', '{broken'])
def test_unparsed_response_is_not_repaired_or_given_an_explanation(response):
    value = decision_view({'response_text': response}, {}, [])
    assert value['response_status'] == 'unavailable_or_not_json_object'
    assert value['proposals'] == []


def test_malformed_entry_does_not_hide_other_proposals_and_abstain_is_not_failure():
    value = decision_view({'response_text': json.dumps({'abstain': True,
        'rationale': 'No action justified', 'cards': [17, {'description': 'for later'}], 'actions': 4})}, {}, [])
    assert value['response_abstain'] is True and value['global_rationale'] == 'No action justified'
    assert value['malformed_fields'] == ['actions']
    assert value['proposals'][1]['description'] == 'for later'


@pytest.mark.parametrize('prefix,suffix', [('```json\n','\n```'), ('<invoke name="note">none</invoke>\n```json\n','\n```')])
def test_runtime_witness_restores_explanation_without_repair(prefix, suffix):
    from trex.identity import digest
    obj = {'abstain': True, 'rationale': 'Wait for measurements', 'actions': []}
    call = {'response_text': prefix+json.dumps(obj)+suffix,
            'provider_usage': {'output_adapter_attempts':[{'raw_parsed_sha256':digest(obj)}]}}
    value = decision_view(call, {}, [])
    assert value['global_rationale'] == obj['rationale']
    assert value['response_source'] == 'runtime_hash_verified_outer_object'
    call['provider_usage']['output_adapter_attempts'][0]['raw_parsed_sha256'] = '0'*64
    assert decision_view(call, {}, [])['response_status'] == 'unavailable_or_not_json_object'


def test_runtime_witness_does_not_salvage_nested_json_or_create_authority():
    from trex.identity import digest
    obj = {'rationale':'nested object is not the response'}
    call = {'response_text':'{broken outer '+json.dumps(obj)+'}',
            'provider_usage':{'output_normalization':{'raw_parsed_sha256':digest(obj)}},
            'parse_status':'schema_fail','fallback_triggered':True}
    assert decision_view(call, {}, [])['response_status'] == 'unavailable_or_not_json_object'
    call['response_text'] = '```json\n'+json.dumps(obj)+'\n```'
    value = decision_view(call, {}, [])
    assert value['runtime_parse_status'] == 'schema_fail'
    assert value['recorded_fallback'] is True
    assert value['proposals'] == []


def test_html_projection_escapes_model_text_and_archive_is_unchanged(archive, tmp_path):
    rows(archive, 'llm_call_records.jsonl', [{
        'tick_id': 'middle', 'role': 'planner', 'call_id': 'p', 'response_text': json.dumps({
            'cards': [{'description': '<script>bad()</script> <img src=x onerror=bad()> Ωμέ try'}]})}])
    before = view.read_files(archive)
    result = view.write_view(archive, tmp_path/'report', 'middle')
    assert view.read_files(archive) == before
    assert result['decision_explanations'][0]['proposals'][0]['description'] == '<script>bad()</script> <img src=x onerror=bad()> Ωμέ try'
    page = (tmp_path/'report/index.html').read_text()
    assert '<img src=x' not in page and '&lt;img' in page
    assert not any('\uac00' <= c <= '\ud7af' for c in page)


def test_report_retains_only_parse_witnesses_for_wrapped_response(archive, tmp_path):
    from trex.identity import digest
    obj = {'abstain':True,'rationale':'Wait for actual evaluation','actions':[]}
    rows(archive, 'llm_call_records.jsonl', [{'tick_id':'middle','role':'supervisor','call_id':'wrapped',
        'response_text':'preamble\n```json\n'+json.dumps(obj)+'\n```','parse_status':'ok','abstain':True,
        'provider_usage':{'output_adapter_attempts':[{'raw_parsed_sha256':digest(obj)}],
                          'unrelated_telemetry':{'large':'do not copy'}}}])
    before = view.read_files(archive)
    result = view.write_view(archive, tmp_path/'wrapped-report', 'middle')
    explanation = result['decision_explanations'][0]
    assert explanation['global_rationale'] == obj['rationale']
    assert explanation['response_source'] == 'runtime_hash_verified_outer_object'
    assert 'unrelated_telemetry' not in result['exact_calls'][0]['provider_usage']
    assert view.read_files(archive) == before


def test_control_only_tick_adds_exact_batch_without_changing_global_accounting(tmp_path, monkeypatch):
    from trex.reporting import allocation
    root = tmp_path/'archive'; root.mkdir()
    rows(root, 'launch_decisions.jsonl', [{'tick_id': 'control', 'candidate_id': 'c1'}])
    batch = example()[2][0]
    monkeypatch.setattr(allocation, 'campaign_summary', lambda root: {'unchanged': True})
    monkeypatch.setattr(allocation, 'execution_outcomes', lambda root: {'batches': [copy.deepcopy(batch)]})
    before = allocation.collect_report(root, tick='control')
    after = allocation.collect_report(root, tick='control', decision_ticks={'control'})
    assert before['selected_eventual_batches'] == after['selected_eventual_batches']
    assert len(after['selected_eventual_batches']) == 1
    assert before['summary'] == after['summary'] and before['families'] == after['families']
