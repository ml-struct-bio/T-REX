import copy
import json
import re
import pytest
from trex.context_profiles import SHARED_EVIDENCE
from trex.evidence_refs import normalize_input_references
from trex.identity import digest
from trex.llm import context_packing as packing
from trex.memory_presentation import LINK, TEXT, compact, questions
from trex.reference_transport import AliasDialogue
from trex.tests.fixtures.diagnostic_view import make_body
LONG = 'Is the earlier incomplete observation sufficient to distinguish the proposed explanations? ' * 4

def resolve(body, ref):
    value = body
    for part in re.findall('[^.\\[\\]]+', ref.removeprefix('input:')):
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value

def expand(body):
    result = copy.deepcopy(body)
    for (row, _) in questions(result):
        if LINK in row:
            text = resolve(result, row.pop(LINK))
            assert isinstance(text, str)
            row[TEXT] = text
    return result

def sample():
    return {'task_context': {'context_efficiency_profile': SHARED_EVIDENCE, 'active_question_memory': [{'hypothesis_id': 'h', TEXT: LONG, 'status': 'pending'}], 'decision_episode_memory': [{'questions': [{TEXT: LONG, 'status': 'failed', 'failure_refs': ['f']}]}]}, 'active_hypotheses': [{'hypothesis_id': 'h', TEXT: LONG, 'claim': 'A provisional explanation', 'observations': None, 'contradictions': ['c']}]}

def test_exact_roundtrip_and_citation_no_record_merger():
    body = sample()
    before = copy.deepcopy(body)
    changes = compact(body)
    assert len(changes) == 2
    assert expand(body) == before
    assert compact(body) == []
    path = body['active_hypotheses'][0][LINK].removeprefix('input:')
    (response, _, invalid) = normalize_input_references({'evidence_refs': [path]}, json.dumps(body), {'input'})
    assert not invalid
    assert response['evidence_refs'] == [path]

@pytest.mark.parametrize('origin', [None, {'status': 'unrecorded'}, {'reference_view_id': 'older'}])
def test_distinct_or_explicit_null_origin_not_shared(origin):
    body = sample()
    body['active_hypotheses'][0]['reference_origin'] = origin
    compact(body)
    assert body['active_hypotheses'][0][TEXT] == LONG

@pytest.mark.parametrize('origin', [None, {'status': 'unrecorded'}])
def test_unbound_alias_prose_stays_literal(origin):
    body = sample()
    for (row, _) in questions(body):
        row[TEXT] = 'R17: ' + LONG
        if origin is not None:
            row['reference_origin'] = origin
    before = copy.deepcopy(body)
    assert compact(body) == []
    assert body == before

def test_identical_bound_origin_is_preserved_and_different_view_not_merged():
    body = sample()
    origin = {'reference_view_id': 'tick1', 'bindings': {'R17': {'local_id': 'parent_A'}}}
    for (row, _) in questions(body):
        row[TEXT] = 'R17: ' + LONG
        row['reference_origin'] = copy.deepcopy(origin)
    body['task_context']['decision_episode_memory'][0]['questions'][0]['reference_origin']['reference_view_id'] = 'tick2'
    before = copy.deepcopy(body)
    assert len(compact(body)) == 1
    assert expand(body) == before
    assert body['active_hypotheses'][0]['reference_origin'] == origin

@pytest.mark.parametrize('text', ['Short?', '', None, False, LONG + 'changed'])
def test_short_missing_nonidentical_and_nonstring_questions_are_not_replaced(text):
    body = sample()
    body['active_hypotheses'][0][TEXT] = text
    compact(body)
    assert body['active_hypotheses'][0][TEXT] == text

@pytest.mark.parametrize('profile', ['legacy', 'compact'])
def test_legacy_is_unchanged(profile):
    body = sample()
    body['task_context']['context_efficiency_profile'] = profile
    before = copy.deepcopy(body)
    assert compact(body) == []
    assert body == before
    (out, payload, receipt) = packing._pack_unshared(body, 'system', 2000000)
    actual = packing.pack_request(body, 'system', max_bytes=2000000)
    assert actual['payload'] == payload
    actual['receipt'].pop('packing_and_inventory_elapsed_s', None)
    assert actual['receipt'] == receipt

@pytest.mark.parametrize('role', ['planner', 'supervisor'])
@pytest.mark.parametrize('ceiling', [2000000, 270000, 167600])
def test_final_packing_aliases_exposure_and_exact_byte_receipt(role, ceiling, monkeypatch):
    monkeypatch.setattr('trex.row_presentation.compact', lambda body: None)
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.delenv('TREX_CROSS_CAMPAIGN_MEMORY', raising=False)
    (context, body, system) = make_body(role)
    for (row, _) in questions(body):
        row[TEXT] = LONG
    raw = {'decision_question': LONG, 'status': 'failed'}
    body['context_expansions'] = [{'ref': {'archive_id': context['archive_id'], 'kind': 'hypothesis', 'local_id': 'exact_lookup', 'row_sha256': digest(raw)}, 'row': raw}]
    before = copy.deepcopy(body)
    (baseline, _, receipt) = packing._pack_unshared(body, system, ceiling)
    baseline_view = json.loads(packing.effective_payload(baseline))
    request = packing.pack_request(body, system, max_bytes=ceiling)
    shown = json.loads(request['validation_payload'])
    expanded = expand(shown)
    assert body == before
    assert shown['context_expansions'] == body['context_expansions']
    for value in (expanded, baseline_view):
        for key in ('presentation_sha256', 'source_presentation_sha256'):
            value['task_context'].pop(key, None)
    assert expanded == baseline_view
    assert request['receipt']['request_bytes'] <= receipt['request_bytes'] <= ceiling
    assert request['receipt']['request_bytes'] == packing.request_bytes(request['system'], request['payload'])
    sharing = request['receipt'].get('memory_text_sharing')
    if sharing:
        assert sharing['saved_transmitted_bytes'] == receipt['request_bytes'] - request['receipt']['request_bytes']
        assert request['receipt']['transmitted_sha256'] == digest(json.loads(request['payload']))
    if ceiling == 2000000:
        assert sharing
    aliased = AliasDialogue(context, role).encode(request)
    for key in ('wire_validation_payload', 'validation_payload'):
        wire = json.loads(aliased[key])
        for (row, _) in questions(wire):
            if LINK in row:
                assert resolve(wire, row[LINK]) == resolve(shown, row[LINK])
    assert request['evidence_exposure']['effective_view_sha256'] == digest(shown)
    assert not request['receipt'].get('unclassified_paths')
