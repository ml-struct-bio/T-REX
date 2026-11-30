import copy
from dataclasses import replace
import json
from unittest.mock import MagicMock, patch
import pytest
from trex import campaign_contract, planner, row_presentation
from trex.context_profiles import SHARED_EVIDENCE
from trex.decision_dependencies import _visible_rows
from trex.evidence_refs import normalize_input_references
from trex.execution import campaign_runtime as runtime
from trex.identity import digest
from trex.llm import context_packing as packing
from trex.reference_transport import AliasDialogue
from trex.schemas import ResultRecord
from trex.tests.fixtures.campaign_control import bridge, campaign, card
from trex.tests.test_dependency_redecision import gated, final
from trex.tests.fixtures.output_contract_v2 import response
from trex.tests.fixtures.diagnostic_view import make_body

def expanded_rows(body):
    value = copy.deepcopy(body)
    context = value.get('task_context') or {}
    common = (context.get('input_row_coverage') or {}).get('common_bins') or {}
    for row in context.get('input_rows') or []:
        if isinstance(row.get('bins'), dict):
            row['bins'] = {**common, **row['bins']}
    coverage = context.get('input_row_coverage') or {}
    coverage.pop('common_bins', None)
    coverage.pop('common_bins_scope', None)
    context.pop('presentation_sha256', None)
    context.pop('source_presentation_sha256', None)
    return value

def sample(n=4):
    return {'task_context': {'context_efficiency_profile': SHARED_EVIDENCE, 'input_row_coverage': {'common_bins': {'geometry_scope': 'canonical_prediction'}}, 'input_rows': [{'ref': {'local_id': str(i)}, 'metrics': {'exact': 0.12345678912345678 + i}, 'bins': {'status': 'pending', 'nullable': None, 'numbering': 'verified_native_residue_numbering', 'variable': i}} for i in range(n)]}}

def test_roundtrip_missing_null_and_nonshared_fields():
    body = sample()
    body['task_context']['input_rows'][0]['bins']['only_here'] = None
    before = copy.deepcopy(body)
    changes = row_presentation.compact(body)
    assert set(changes['keys']) == {'status', 'nullable', 'numbering'}
    assert expanded_rows(body) == expanded_rows(before)
    assert 'only_here' not in body['task_context']['input_row_coverage']['common_bins']
    assert row_presentation.compact(body) is None

@pytest.mark.parametrize('values', [[True, 1], [1, 1.0], [None, ''], ['native', 'canonical'], [False, 0]])
def test_equal_python_values_or_different_scopes_are_not_merged(values):
    body = sample(2)
    for (row, value) in zip(body['task_context']['input_rows'], values):
        row['bins']['typed_scope'] = value
    before = copy.deepcopy(body)
    changes = row_presentation.compact(body)
    assert 'typed_scope' not in changes['keys']
    assert expanded_rows(body) == expanded_rows(before)

def test_conflicting_existing_header_preserved_and_nonfinite_skipped():
    body = sample()
    context = body['task_context']
    context['input_row_coverage']['common_bins']['status'] = 'complete'
    for row in context['input_rows']:
        row['bins']['invalid_nonfinite'] = float('inf')
    changes = row_presentation.compact(body)
    assert 'status' not in changes['keys']
    assert 'invalid_nonfinite' not in changes['keys']
    assert all((r['bins']['status'] == 'pending' for r in context['input_rows']))
    assert context['input_row_coverage']['common_bins']['status'] == 'complete'

def test_legacy_and_single_rows_and_short_groups_do_not_gain_overhead():
    for profile in ('legacy', 'compact'):
        body = sample()
        body['task_context']['context_efficiency_profile'] = profile
        before = copy.deepcopy(body)
        assert row_presentation.compact(body) is None
        assert body == before
    assert row_presentation.compact(sample(1)) is None
    tiny = sample(2)
    for row in tiny['task_context']['input_rows']:
        row['bins'] = {'x': 0}
    (before, payload, receipt) = packing._pack_unshared(tiny, 'system', 2000000)
    result = packing.pack_request(tiny, 'system', max_bytes=2000000)
    assert 'row_bin_sharing' not in result['receipt']
    assert result['payload'] == payload
    assert result['receipt']['request_bytes'] == receipt['request_bytes']

@pytest.mark.parametrize('role', ['planner', 'supervisor'])
@pytest.mark.parametrize('ceiling', [2000000, 270000, 167600])
def test_actual_pack_scope_exposure_aliases_and_byte_accounting(role, ceiling, monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.delenv('TREX_CROSS_CAMPAIGN_MEMORY', raising=False)
    (context, body, system) = make_body(role)
    source = copy.deepcopy(body)
    with patch.object(row_presentation, 'compact', return_value=None):
        base = packing.pack_request(body, system, max_bytes=ceiling)
    current = packing.pack_request(body, system, max_bytes=ceiling)
    (before, after) = [json.loads(x['validation_payload']) for x in (base, current)]
    assert body == source
    assert expanded_rows(before) == expanded_rows(after)
    assert list(_visible_rows(before)) == list(_visible_rows(after))
    assert current['receipt']['request_bytes'] <= base['receipt']['request_bytes']
    assert current['receipt']['request_bytes'] == packing.request_bytes(current['system'], current['payload'])
    change = current['receipt'].get('row_bin_sharing')
    if change:
        assert change['saved_transmitted_bytes'] == base['receipt']['request_bytes'] - current['receipt']['request_bytes']
        common = after['task_context']['input_row_coverage']['common_bins']
        path = 'task_context.input_row_coverage.common_bins.' + change['changes']['keys'][0]
        (_, _, invalid) = normalize_input_references({'evidence_refs': [path]}, current['validation_payload'], {'input'})
        assert not invalid
        projections = [p for r in current['evidence_exposure']['records'] for p in r['occurrences'] if p['representation'] == 'row_projection']
        assert projections
        assert all((p['shared_bins_source']['sha256'] == digest(common) for p in projections))
    if ceiling == 2000000:
        assert change
    aliases = AliasDialogue(context, role).encode(current)
    assert list(_visible_rows(json.loads(aliases['validation_payload']))) == list(_visible_rows(after))
    assert not current['receipt'].get('unclassified_paths')

def test_raw_lookup_and_index_are_not_in_the_common_scope():
    body = sample()
    rows = body['task_context']['input_rows']
    body['context_expansions'] = [{'row': copy.deepcopy(rows[0])}]
    body['task_context']['input_row_index'] = {'rows': [copy.deepcopy(rows[0])]}
    before = copy.deepcopy(body)
    row_presentation.compact(body)
    assert body['context_expansions'] == before['context_expansions']
    assert body['task_context']['input_row_index'] == before['task_context']['input_row_index']
    assert 'not to input_row_index' in body['task_context']['input_row_coverage']['common_bins_scope']

def test_shared_row_scope_reaches_planner_build_without_extra_lookup(campaign, monkeypatch):
    (adapter, evidence) = campaign
    original = next(adapter.archive.iter_records(ResultRecord))
    for i in range(8):
        adapter.archive.append(replace(original, result_id=f'other_parent_{i}'))
    evidence = gated(replace(evidence, task_context=runtime.project(adapter, evidence)))
    client = MagicMock()
    client.chat.return_value = response(final(card(evidence)))
    monkeypatch.setattr(planner, 'create_client', lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert out.valid and out.cards, out.fail_reason
    assert client.chat.call_count == 1
    assert campaign_contract.build_candidates(out.cards, evidence)
    assert all((p['eligible'] for p in out.usage['decision_dependencies']['proposals']))
    shown = json.loads(client.chat.call_args.args[0][0]['content'])
    assert shown['task_context']['input_row_coverage'].get('common_bins_scope')
