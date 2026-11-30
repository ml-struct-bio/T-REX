"""A transmitted record stays citable after the redundant catalog is shortened.

The Supervisor may cite the exact row ref even when packing has reduced detail_refs to the
summary ref, so the resolver must not look only in detail_refs.
"""
import copy
import json
import uuid

import pytest

from trex.evidence_refs import normalize_input_references
from trex.identity import RecordRef, digest


@pytest.fixture
def reference():
    return RecordRef(str(uuid.UUID(int=7)), 'result', 'parent', digest({'metrics': {'pLDDT': 91}})).to_dict()


def payload(ref, location, profile):
    ctx = {'profile': profile, 'detail_refs': [], 'input_rows': []}
    body = {'task_context': ctx}
    if location == 'row':
        ctx['input_rows'] = [{'ref': ref, 'metrics': {'pLDDT': 91}, 'bins': {}}]
    elif location == 'index':
        ctx['input_row_index'] = {'legend': {
            'archive_id': ref['archive_id'], 'kind': ref['kind'],
            'columns': ['local_id', 'row_sha256', 'pLDDT']},
            'rows': [[ref['local_id'], ref['row_sha256'], 91]]}
    elif location == 'scope':
        body['context_scope_results'] = [{'rows': [{'ref': ref, 'facts': {'metrics': {'pLDDT': 91}}}]}]
    return body


@pytest.mark.parametrize('profile', ['structural_campaign'])
@pytest.mark.parametrize('location', ['row', 'index', 'scope'])
@pytest.mark.parametrize('role_field', ['cards', 'candidate_decisions'])
def test_exact_supplied_typed_ref_survives_catalog_compaction(reference, profile, location, role_field):
    body = payload(reference, location, profile)
    response = {role_field: [{'evidence_refs': [reference]}]}
    before = copy.deepcopy((body, response))
    key = RecordRef(**reference).key
    fixed, changes, errors = normalize_input_references(response, json.dumps(body), {key})
    assert errors == []
    assert fixed[role_field][0]['evidence_refs'] == [key]
    assert changes[0]['kind'] == 'verified_typed_citation'
    assert (body, response) == before


@pytest.mark.parametrize('variant', ['wrong_hash', 'wrong_archive', 'unknown_to_snapshot', 'not_shown'])
def test_identity_or_exposure_failure_is_not_repaired(reference, variant):
    body = payload(reference, 'row', 'structural_campaign')
    citation = dict(reference)
    allowed = {RecordRef(**reference).key}
    if variant == 'wrong_hash':
        citation['row_sha256'] = digest('wrong')
    elif variant == 'wrong_archive':
        citation['archive_id'] = str(uuid.UUID(int=8))
    elif variant == 'unknown_to_snapshot':
        allowed = set()
    else:
        body['task_context']['input_rows'] = []
    response = {'cards': [{'evidence_refs': [citation]}]}
    fixed, changes, errors = normalize_input_references(response, json.dumps(body), allowed)
    assert errors and not changes
    assert fixed == response


@pytest.mark.parametrize('role_field', ['cards', 'candidate_decisions'])
@pytest.mark.parametrize('profile', ['structural_campaign'])
def test_exact_visible_single_reference_string_becomes_singleton(reference, role_field, profile):
    body = payload(reference, 'row', profile)
    key = RecordRef(**reference).key
    response = {role_field: [{'evidence_refs': key}]}
    before = copy.deepcopy(response)
    fixed, changes, errors = normalize_input_references(response, json.dumps(body), {key})
    assert errors == []
    assert fixed[role_field][0]['evidence_refs'] == [key]
    assert any(c['kind'] == 'verified_singleton_citation_list' for c in changes)
    assert response == before


@pytest.mark.parametrize('variant', ['not_shown', 'not_allowed', 'unknown', 'prose', 'empty', 'legacy'])
def test_single_reference_repair_does_not_invent_or_select_evidence(reference, variant):
    body = payload(reference, 'row', 'structural_campaign')
    key = RecordRef(**reference).key
    allowed = {key}
    if variant == 'not_shown':
        body['task_context']['input_rows'] = []
    elif variant == 'not_allowed':
        allowed = set()
    elif variant == 'unknown':
        key = RecordRef(**{**reference, 'local_id': 'unknown'}).key
    elif variant == 'prose':
        key = 'The parent is promising'
    elif variant == 'empty':
        key = ''
    elif variant == 'legacy':
        body['task_context']['profile'] = 'legacy'
    response = {'candidate_decisions': [{'evidence_refs': key}]}
    fixed, changes, _ = normalize_input_references(response, json.dumps(body), allowed)
    assert fixed == response
    assert not changes


@pytest.mark.parametrize('role_field', ['cards', 'candidate_decisions'])
@pytest.mark.parametrize('profile', ['structural_campaign'])
def test_bracket_quoted_existing_dictionary_key_is_a_real_input_path(role_field, profile):
    body = {'task_context': {'profile': profile},
            'evidence': {'route_ledger': {'routes': {'route::abc': {'SU': 0}}}}}
    ref = 'evidence.route_ledger.routes["route::abc"]'
    response = {role_field: [{'evidence_refs': [ref]}]}
    fixed, changes, errors = normalize_input_references(response, json.dumps(body), {'evidence'})
    assert fixed == response
    assert not errors and not changes


@pytest.mark.parametrize('ref', ['evidence.route_ledger.routes["missing"]',
                               'evidence.route_ledger.missing["route::abc"]',
                               'evidence.route_ledger.routes["route::abc"].missing'])
def test_bracket_key_support_does_not_authorize_missing_paths(ref):
    body = {'task_context': {'profile': 'structural_campaign'},
            'evidence': {'route_ledger': {'routes': {'route::abc': {'SU': 0}}}}}
    response = {'cards': [{'evidence_refs': [ref]}]}
    fixed, changes, errors = normalize_input_references(response, json.dumps(body), {'evidence'})
    assert errors and not changes
    assert fixed == response
