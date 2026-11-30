"""Real request packing preserves action purpose at the transmitted wire boundary.

Natural size pressure reaches the existing compact/core stages; no reduction or
role resolver is replaced. Predictor/provider execution is not involved.
"""
from copy import deepcopy
import json
import pytest
from trex.identity import digest
from trex.llm.context_packing import pack_request, request_bytes
from trex.schemas import ActionCandidate, to_jsonable
from trex.supervisor import _candidate_for_prompt
ORIGIN = '11111111-1111-4111-8111-111111111111'
MAX_BYTES = 12000
ROLES = ('canonical_score_conversion', 'parent_model_refold', None)

def _request_body(form):
    comparisons = [{'archive_id': ORIGIN, 'kind': 'result', 'local_id': f'comparison-{i}', 'row_sha256': 'c' * 64} for i in range(100 if form == 'core' else 0)]
    candidates = [ActionCandidate(candidate_id=f'wire-candidate-{i}', hypothesis_refs=[], parent_result_id='parent-R21', method_family='structure_refilter' if i < 2 else 'proteinmpnn_redesign', config_delta={'num_recycles': 6} if i < 2 else {'sampling_temp': 0.1}, refilter_role=ROLES[i] if i < len(ROLES) else None, intent_contract={'snapshot_id': 'a' * 64, 'execution_parent_ref': None, 'primary_comparison_ref': None, 'comparison_refs': comparisons}) for i in range(4)]
    rows = [_candidate_for_prompt(candidate) for candidate in candidates]
    rows[3].pop('refilter_role')
    body = {'task_context': {'profile': 'structural_campaign', 'summary_ref': {'archive_id': ORIGIN, 'kind': 'evidence_summary', 'local_id': 'tick-1', 'row_sha256': 'b' * 64}}, 'candidates': rows}
    return (body, candidates)

@pytest.mark.parametrize('form', ['full', 'core'])
def test_actual_wire_preserves_roles_under_natural_request_pressure(monkeypatch, form):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    (body, candidates) = _request_body(form)
    original = deepcopy(body)
    candidate_bytes = [to_jsonable(candidate) for candidate in candidates]
    candidate_hashes = [digest(row) for row in candidate_bytes]
    assert all(('score_credit_basis' not in row for row in body['candidates']))
    request = pack_request(body, 'Supervisor role-retention fixture', max_bytes=MAX_BYTES, role='supervisor')
    assert request['receipt']['request_bytes'] <= MAX_BYTES
    assert request_bytes(request['system'], request['payload']) <= MAX_BYTES
    payload = json.loads(request['payload'])
    stages = [item['step'] for item in request['receipt'].get('omissions', [])]
    if form == 'full':
        assert 'candidates' not in stages and 'core_candidates' not in stages
        assert all((not row.get('compact') and (not row.get('core')) for row in payload['candidates']))
    else:
        assert 'candidates' in stages and 'core_candidates' in stages
        assert stages.index('candidates') < stages.index('core_candidates')
        assert all((row.get('core') for row in payload['candidates']))
    views = [payload, json.loads(request['validation_payload']), json.loads(request.get('wire_validation_payload', request['validation_payload']))]
    for view in views:
        rows = view['candidates']
        assert len(rows) == len(original['candidates'])
        for (actual, source) in zip(rows, original['candidates']):
            for key in ('candidate_id', 'method_family', 'config_delta', 'parent_result_id'):
                assert actual[key] == source[key]
            assert 'score_credit_basis' not in actual
        assert rows[0].get('refilter_role') == ROLES[0]
        assert rows[1].get('refilter_role') == ROLES[1]
        assert 'refilter_role' in rows[2] and rows[2]['refilter_role'] is None
        assert 'refilter_role' not in rows[3]
    assert body == original
    assert [to_jsonable(candidate) for candidate in candidates] == candidate_bytes
    assert [digest(to_jsonable(candidate)) for candidate in candidates] == candidate_hashes
