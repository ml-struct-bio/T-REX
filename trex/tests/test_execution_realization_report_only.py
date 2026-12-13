"""execution_realization is report-only in the modern-reasoning role view.

The EvidenceSummary keeps it; the role view leaves it out before packing and shows its compact
execution_failure_summary, input rows keep their own family and metrics, and a stored path citation into it
is dropped like any unresolved path.
"""
from copy import deepcopy
from dataclasses import replace
import json

import pytest
from trex import decision_context, planner, supervisor
from trex.llm import context_packing as packing
from trex.identity import digest
from trex.schemas import to_jsonable
from trex.tests.fixtures.campaign_control import campaign, bridge  # noqa: F401
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa: F401
from trex.tests.fixtures.current_role_record_delivery import ready_current_campaign  # noqa: F401
from trex.tests.fixtures.selected_work_parent_delivery import add_parent_run

# Explicitly synthetic measurements qualify transport only, not native metrics.
METRICS = {'pLDDT': 95.123456789, 'iPAE': .16789012345, 'binder_scRMSD': 1.0123456789, 'ipTM': .80123456789}
SHOWN = tuple(key for key in decision_context.REPORT_ONLY_COLLECTIONS if key != 'execution_realization')


def _body(evidence, hypothesis, role):
    return json.loads(planner.build_user_prompt(evidence, [to_jsonable(hypothesis)], []) if role == 'planner'
                      else supervisor.build_user_prompt(evidence, [hypothesis], []))


def _wire(request):
    return json.loads(request['payload'].splitlines()[-1])


def _row(body, ref):
    return next(r for r in body['task_context']['input_rows'] if r.get('ref') == ref)


@pytest.mark.parametrize('role', ['planner', 'supervisor'])
def test_input_rows_keep_their_metrics_when_execution_realization_is_report_only(ready_current_campaign, role):
    _, _, hypothesis, _ = ready_current_campaign
    evidence, parent_ref, _, _, _ = add_parent_run(ready_current_campaign, children=2, current=True)
    parent = next(iter(evidence.execution_realization['work_records']['parents'].values()))
    assert parent['ref'] == parent_ref and parent['status'] == 'recorded'  # the summary still owns it

    body = _body(evidence, hypothesis, role)
    assert 'execution_realization' not in body['evidence']
    presentation = body['evidence']['presentation']
    assert 'execution_realization' in presentation['report_only_collections']
    assert 'execution_realization' not in presentation['statistics_scope']
    row = _row(body, parent_ref)
    row['metrics'] = deepcopy(METRICS)
    family = row['family']
    assert family == parent['family']
    request = packing.pack_request(body, 'Offline role transport fixture', role=role)
    for sent in (_wire(request), json.loads(request['validation_payload'])):
        assert 'execution_realization' not in sent['evidence']
        sent_row = _row(sent, parent_ref)
        assert 'parent_facts_ref' not in sent_row
        assert sent_row['family'] == family and sent_row['metrics'] == METRICS
    for name, step in packing.STEPS:
        step(body)
        request = packing.pack_request(body, 'Offline role transport fixture', role=role)
        for sent in (_wire(request), json.loads(request['validation_payload'])):
            assert 'execution_realization' not in sent['evidence'], name
            for r in sent['task_context'].get('input_rows', []):
                assert 'parent_facts_ref' not in r, name
                if r.get('ref') == parent_ref and 'metrics' in r:
                    assert r['metrics'] == METRICS, name


def test_a_stored_path_citation_into_execution_realization_is_dropped_not_an_error(ready_current_campaign,
                                                                                    monkeypatch):
    _, _, hypothesis, _ = ready_current_campaign
    evidence, _, _, _, _ = add_parent_run(ready_current_campaign, children=2, current=True)
    assert evidence.execution_realization['work_records']['entries']
    stale = 'evidence.execution_realization.work_records.entries[0]'
    card = replace(hypothesis, evidence_refs=[*hypothesis.evidence_refs, stale])
    from trex.evidence_refs import normalize_input_references

    # Control: the same path resolved while the collection was shown.
    with monkeypatch.context() as patch:
        patch.setattr(decision_context, 'REPORT_ONLY_COLLECTIONS', SHOWN)
        shown = packing.pack_request(_body(evidence, card, 'supervisor'), 'Offline role transport fixture',
                                     role='supervisor')['validation_payload']
    assert not normalize_input_references({'evidence_refs': [stale]}, shown, {stale})[2]

    # Supervisor: the stored card is shown and its strings are allowed, but the path has no target.
    allowed = supervisor._allowed_evidence_refs(evidence, [card], [])
    assert stale in allowed
    payload = packing.pack_request(_body(evidence, card, 'supervisor'), 'Offline role transport fixture',
                                   role='supervisor')['validation_payload']
    assert stale in next(h for h in json.loads(payload)['hypotheses']
                         if h['hypothesis_id'] == card.hypothesis_id)['evidence_refs']
    assert normalize_input_references({'evidence_refs': [stale]}, payload, allowed)[2] == [stale]
    valid = 'evidence.family_route_accounting'
    assert not normalize_input_references({'evidence_refs': [valid]}, payload, allowed)[2]
    obj = {'candidate_decisions': [{'candidate_id': 'c1', 'evidence_refs': [stale, valid]},
                                   {'candidate_id': 'c2', 'evidence_refs': [stale]}]}
    out, drops, rejected = supervisor._drop_invalid_decision_citations(obj, payload, allowed)
    assert out['candidate_decisions'] == [{'candidate_id': 'c1', 'evidence_refs': [valid]}]
    assert [d['dropped'] for d in drops] == [[stale]]
    assert [(r['candidate_id'], r['dropped'], r['rejected']) for r in rejected] == [('c2', [stale], True)]

    # Planner: the string is dropped from its card; a card left without a valid citation is rejected alone.
    active = [to_jsonable(card)]
    allowed = planner._allowed_evidence_refs(evidence, active)
    assert stale in allowed
    payload = packing.pack_request(_body(evidence, card, 'planner'), 'Offline role transport fixture',
                                   role='planner')['validation_payload']
    obj = {'cards': [{'evidence_refs': [stale, valid]}, {'evidence_refs': [stale]}]}
    out, invalid_outside, drops, rejections, kept = planner._a5x_card_local_refs(obj, payload, allowed)
    assert invalid_outside == [] and kept == [0]
    assert out['cards'] == [{'evidence_refs': [valid]}]
    assert [d['dropped'] for d in drops] == [[stale]]
    assert [r['reason'].split(':')[1] for r in rejections] == ['no_resolvable_evidence_refs']


def _ref(local, kind='result'):
    return {'archive_id': '11111111-2222-4333-8444-555555555555', 'kind': kind, 'local_id': local,
            'row_sha256': digest(local)}


def _failed(family, i, category, excerpt, gpu_h):
    return {'candidate_id': f'C-{family}-{i}', 'family': family, 'route_id': f'route::{family[:4]}{i:06d}',
            'state': 'recorded_execution', 'costs': {'recorded_native_gpu_h': gpu_h},
            'detail_ref': _ref(f'execution:{family}-{i}', 'receipt'),
            'failure': {'category': category, 'excerpt': excerpt, 'detail_ref': _ref(f'worker_completion_{family}_{i}')}}


def test_failure_summary_reads_the_execution_summary_without_rounding_or_new_counts():
    from trex.execution_diagnostics import FAILURE_COLUMNS, FAILURE_LINES, FAILURE_REASON_CHARS, failure_summary
    long_reason = 'Controller stop reason: resource_lease_expired:supervision:C-x ' + 'y' * 400 + '\nsecond line'
    entries = [{'candidate_id': 'C-running', 'family': 'complexa_beam', 'current_status': 'running',
                'state': 'running_at_last_observation', 'route_id': 'route::run0000000'}]
    entries += [_failed('complexa_beam', i, 'resource_limit', long_reason, .031387369632720951 + i) for i in range(4)]
    entries += [_failed('bindcraft2', i, 'scientific_stop', f'scientific_stop:C-b{i}', .8828285955720477) for i in range(4)]
    entries += [{'candidate_id': 'C-dispatch', 'family': 'rfd4_proteina', 'state': 'failed', 'route_id': 'route::rfd4000001',
                 'system_reason': 'FileNotFoundError: backend executable unavailable', 'requested_config': None},
                {'candidate_id': 'C-ok', 'family': 'rfd4_proteina', 'state': 'recorded_execution', 'route_id': 'route::rfd4000002'}]
    execution = {
        'by_family': {
            'complexa_beam': {'started': 9, 'failure_categories': {'resource_limit': 6, 'oom': 1}, 'dispatch_deferred': 2,
                              'runtime_diagnostics': {'initial_defaults': {'lease_floor_gpu_h': .13000000000000001,
                                                                           'lease_floor_gpu_h_if_refined': 3.3741234567891}}},
            'bindcraft2': {'started': 3, 'failure_categories': {'scientific_stop': 4}, 'dispatch_deferred': 0},
            'pxdesign': {'started': 1, 'failure_categories': {}}},
        'work_records': {'entries': entries,
                         'selection_by_family': {'rfd4_proteina': {'dispatch_failure': {'shown': 1, 'available': 3}}}}}
    before = deepcopy(execution)
    summary = failure_summary(execution)
    assert execution == before
    assert summary['families'] == {
        'complexa_beam': {'failure_categories': {'resource_limit': 6, 'oom': 1}, 'dispatch_deferred': 2,
                          'lease_floor_gpu_h': [.13000000000000001, 3.3741234567891]},
        'bindcraft2': {'failure_categories': {'scientific_stop': 4}},
        'rfd4_proteina': {'dispatch_failures': 3}}
    recent = summary['recent']
    assert recent['columns'] == list(FAILURE_COLUMNS)
    assert recent['available'] == 9 and recent['shown'] == FAILURE_LINES == len(recent['rows'])
    lines = [dict(zip(FAILURE_COLUMNS, row)) for row in recent['rows']]
    # Latest per family first, then the next of each family; running work is not a failure line.
    assert [(line['family'], line['route_id']) for line in lines[:3]] == [
        ('complexa_beam', 'route::comp000000'), ('bindcraft2', 'route::bind000000'), ('rfd4_proteina', 'route::rfd4000001')]
    beam = lines[0]
    assert beam['outcome'] == 'resource_limit' and beam['native_gpu_h'] == .031387369632720951
    assert beam['reason'] == long_reason.splitlines()[0][:FAILURE_REASON_CHARS]
    assert beam['ref'] == _ref('worker_completion_complexa_beam_0')
    dispatch = lines[2]
    assert dispatch['outcome'] == 'failed' and dispatch['reason'] == 'FileNotFoundError: backend executable unavailable'
    assert dispatch['ref'] is None and dispatch['native_gpu_h'] is None
    assert lines[1]['outcome'] == 'scientific_stop' and lines[1]['reason'] == 'scientific_stop:C-b0'
    assert 'C-running' not in json.dumps(summary) and 'C-ok' not in json.dumps(summary)
    assert failure_summary({}) is None and failure_summary(None) is None


@pytest.mark.parametrize('status,state', [('dispatch_failed', 'failed'), ('parse_failed', 'failed'),
                                          ('dispatch_deferred', 'dispatch_deferred'),
                                          ('started', 'started_completion_unknown')])
def test_no_result_dispatch_reaches_both_roles_through_the_failure_summary_and_the_core(campaign, target_campaign,
                                                                                         status, state):
    from trex import campaign_contract
    from trex.decision_context import core_view
    from trex.evidence.route_ledger import candidate_route_id
    from trex.execution_diagnostics import FAILURE_COLUMNS
    from trex.tests.test_dispatch_feedback_delivery import _frozen, prepare
    adapter, evidence, candidate, dispatch = prepare(campaign, target_campaign, status=status)
    source, = _frozen(adapter, evidence.task_context)
    row = next(r for r in source['row']['execution_realization']['work_records']['entries']
               if r.get('dispatch_id') == dispatch.dispatch_id)
    assert row['state'] == state and row['route_id'] == candidate_route_id(candidate)
    expected = [candidate.method_family, state, dispatch.system_reason, candidate_route_id(candidate), None, None, None, None]
    for role, module in (('planner', planner), ('supervisor', supervisor)):
        body = json.loads(module.build_user_prompt(evidence, [], []))
        assert 'execution_realization' not in body['evidence']
        summary = body['evidence'].get('execution_failure_summary')
        if status in {'started', 'dispatch_deferred'}:  # prepare() marks these as running or queued work
            assert summary is None or expected not in summary['recent']['rows']
            continue
        assert summary['recent']['columns'] == list(FAILURE_COLUMNS)
        assert expected in summary['recent']['rows']
        if state == 'failed':
            assert summary['families'][candidate.method_family]['dispatch_failures'] == 1
        packed = packing.pack_request(deepcopy(body), campaign_contract.system_prompt(role), role=role, max_bytes=270000)
        assert json.loads(packed['validation_payload'])['evidence']['execution_failure_summary'] == summary
        body['task_context'] = core_view(body['task_context'], supervisor=role == 'supervisor')
        for stage in (packing._core_evidence, packing._core_minimum, packing._core_emergency):
            stage(body)
            assert body['evidence']['execution_failure_summary'] == summary, stage.__name__


@pytest.mark.parametrize('profile,observation,citable', [
    ('structural_campaign', 'canonical_af2_binder_aligned', False),
    ('target_frame_campaign', 'canonical_af2_target_aligned', True)])
def test_execution_realization_is_citable_only_where_the_view_shows_it(monkeypatch, profile, observation, citable):
    from trex.evidence_refs import evidence_ref_allowed, evidence_ref_prefixes
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', profile)
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', observation)
    assert ('execution_realization' in evidence_ref_prefixes()) is citable
    for ref in ('execution_realization', 'execution_realization.work_records', 'execution_realization::complexa_beam',
                'execution_realization=1'):
        assert evidence_ref_allowed(ref, set()) is citable, ref
    assert evidence_ref_allowed('family_route_accounting', set())


def test_the_sharing_legend_describes_only_markers_that_can_occur():
    from trex.decision_sharing_contract import LEGEND
    from trex.llm import decision_sharing
    assert 'parent_facts_ref' not in LEGEND and 'failure_facts_ref' not in LEGEND
    assert not hasattr(decision_sharing, 'PARENT_FACTS') and not hasattr(packing, '_share_parent_facts')
