"""Current observation requests reach exact ledger completion feedback."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import pytest
from trex.candidate_hypotheses import hypothesis_ref
from trex.identity import digest
from trex.schemas import ActionCandidate, HypothesisCard, to_jsonable
from trex.execution.campaign_runtime import question_receipts as runtime_receipts, derived_request_completion
from trex.observations.ingest import question_receipts as explicit_receipts

ORIGIN = '10000000-0000-0000-0000-000000000001'
PROTOCOL = 'canonical_af2_binder_aligned'


def ref(local):
    return {'archive_id': ORIGIN, 'kind': 'result', 'local_id': local, 'row_sha256': digest(local)}


def adapter(state, *, executable=True):
    return SimpleNamespace(origin=ORIGIN, ledger=SimpleNamespace(read=lambda: state),
        config={'campaign': {'observation_protocols': {PROTOCOL: {'kind': 'af2_refold',
            'qualified': executable, 'executable': executable}}}})


def hypothesis(request):
    return HypothesisCard('h', 1, 'Use the requested computational observation.', [], requested_observations=[request])


@pytest.mark.parametrize('status', ['complete', 'running'])
def test_current_generated_request_completes_from_exact_source_hypothesis(status):
    request = {'request_id': 'q', 'kind': 'af2_refold', 'protocol_id': PROTOCOL,
               'input_role': 'generated_descendants'}
    card = hypothesis(request)
    candidate = ActionCandidate('c', [hypothesis_ref(card, archive_id=ORIGIN)], None, 'rfd4_proteina', {})
    receipt = ref('canonical-result')
    state = {'batches': {'c': {'approved_candidate': to_jsonable(candidate),
        'observation_ids': ['o'], 'round_ids': ['round'], 'batch_sealed': True}},
        'obligations': {'o': {'status': status, 'receipt_ref': receipt}},
        'rounds': {'round': {'tranche_sealed': True}}}
    current = adapter(state); original = deepcopy((state, current.config, request))
    rows = runtime_receipts(current, card)
    assert rows[0]['protocol_id'] == PROTOCOL
    assert rows[0]['status'] == ('complete' if status == 'complete' else 'incomplete')
    assert rows[0]['receipt_refs'] == ([receipt] if status == 'complete' else [])
    assert derived_request_completion(current, card)['observation_request_status'] == (
        'observed' if status == 'complete' else 'incomplete')
    assert (state, current.config, request) == original


@pytest.mark.parametrize('status', ['complete', 'running'])
def test_current_explicit_request_uses_exact_canonical_obligation(status):
    source, receipt = ref('source'), ref('evaluation')
    state = {'batches': {}, 'obligations': {'o': {'obligation_id': 'o', 'status': status,
                                              'source_ref': source, 'receipt_ref': receipt}}}
    request = {'request_id': 'q', 'kind': 'af2_refold', 'protocol_id': PROTOCOL, 'input_ref': source}
    card = hypothesis(request); current = adapter(state); before = deepcopy((state, request))
    rows = explicit_receipts(current, card)
    assert runtime_receipts(current, card) == rows
    assert rows[0]['observation_ids'] == ['o']
    assert rows[0]['receipt_refs'] == ([{'result_ref': receipt}] if status == 'complete' else [])
    assert (state, request) == before


def test_current_generated_request_does_not_bypass_unavailable_protocol():
    request = {'request_id': 'q', 'kind': 'af2_refold', 'protocol_id': PROTOCOL,
               'input_role': 'generated_descendants'}
    card = hypothesis(request)
    candidate = ActionCandidate('c', [hypothesis_ref(card, archive_id=ORIGIN)], None, 'rfd4_proteina', {})
    state = {'batches': {'c': {'approved_candidate': to_jsonable(candidate)}}, 'obligations': {}}
    assert runtime_receipts(adapter(state, executable=False), card) == []
