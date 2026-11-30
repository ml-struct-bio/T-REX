"""One current observation identity preserves source facts and execution availability."""
from copy import deepcopy
import json
from types import SimpleNamespace
import pytest
from trex import campaign_contract
from trex.identity import digest
from trex.llm.context_packing import pack_request
from trex.observations.protocols import protocol_groups, execution_available
from trex.observations.requests import ObservationRejected, _alias, _context_entry

PROTOCOL = 'protenix_complex_prediction'
AF2 = 'canonical_af2_binder_aligned'


def source_ref():
    return {'archive_id': '10000000-0000-0000-0000-000000000001', 'kind': 'result',
            'local_id': 'R-source', 'row_sha256': 'a'*64}


def current_row(executable=True):
    return {'protocol_id': PROTOCOL, 'kind': 'complex_prediction', 'registered': True,
            'qualified': True, 'executable': executable, 'sample_models': ['protenix-v2'],
            'sample_seeds': [0, 1], 'observation_card': {'source_ref': source_ref(), 'sample_count': 2},
            'unavailable_reason': None if executable else 'checkpoint_missing'}


@pytest.mark.parametrize('executable', [True, False])
def test_current_protocol_preserves_available_and_unavailable_facts(executable):
    context = {'methods': {'generator': {'executable': True}},
               'observation_protocols': {PROTOCOL: current_row(executable)}}
    original = deepcopy(context)
    view = campaign_contract.observation_protocol_view(context)
    assert set(view) == {PROTOCOL}
    row = view[PROTOCOL]
    assert row['protocol_id'] == PROTOCOL and row['kind'] == 'complex_prediction'
    assert row['executable'] is executable and row['qualified'] is True
    assert row['sample_seeds'] == [0, 1]
    assert row['observation_card']['source_ref'] == source_ref()
    if not executable:
        assert 'checkpoint_missing' in row['unavailable_reason']
    assert context == original


@pytest.mark.parametrize('role', ['planner', 'supervisor'])
def test_actual_packer_exposes_one_current_protocol_and_exact_source(role):
    body = {'task_context': {'profile': 'structural_campaign',
        'context_efficiency_profile': 'shared_evidence',
        'target': {'chain_sequences': {'L': 'AAAA', 'R': 'GGGG'}},
        'observation_protocols': {PROTOCOL: current_row()}}}
    original = deepcopy(body)
    request = pack_request(body, 'Review exact observation state.', role=role, max_bytes=270000)
    table = json.loads(request['validation_payload'])['task_context']['observation_protocols']
    assert table == body['task_context']['observation_protocols']
    assert body == original


@pytest.mark.parametrize('reverse', [False, True])
def test_conflicting_duplicate_current_protocol_facts_are_rejected(reverse):
    pairs = [(PROTOCOL, current_row(True)), (PROTOCOL, current_row(False))]
    if reverse:pairs.reverse()
    before = deepcopy(pairs)
    with pytest.raises(ValueError, match='Conflicting observation protocol states'):
        protocol_groups(pairs, strict=True)
    assert pairs == before


def test_self_protocol_identity_mismatch_is_rejected_without_rewriting_source():
    context = {'observation_protocols': {AF2: {'protocol_id': PROTOCOL, 'kind': 'af2_refold',
                                             'qualified': True, 'executable': True}}}
    original = deepcopy(context)
    with pytest.raises(ValueError, match='Conflicting observation protocol identity'):
        campaign_contract.observation_protocol_view(context)
    adapter = SimpleNamespace(config={'campaign': {'observation_protocols': {AF2: {'kind': 'af2_refold'}}}})
    with pytest.raises(ObservationRejected) as caught:
        _context_entry(adapter, context, {'protocol_id': AF2, 'kind': 'af2_refold'})
    assert caught.value.code == 'observation_unavailable'
    assert context == original


@pytest.mark.parametrize('executable', [False, None, 1, 'true'])
def test_request_admission_requires_actual_current_boolean_availability(executable):
    row = {'kind': 'af2_refold', 'qualified': True, 'executable': executable}
    context = {'observation_protocols': {AF2: row}}
    adapter = SimpleNamespace(config={'campaign': {'observation_protocols': {AF2: {'kind': 'af2_refold'}}}})
    assert not execution_available(row)
    with pytest.raises(ObservationRejected) as caught:
        _context_entry(adapter, context, {'protocol_id': AF2, 'kind': 'af2_refold'})
    assert caught.value.code == 'observation_unavailable'


def test_current_request_identity_and_native_settings_are_not_rewritten():
    adapter = SimpleNamespace(config={'campaign': {'observation_protocols': {
        AF2: {'kind': 'af2_refold', 'num_recycles': 3}}}})
    context = {'observation_protocols': {AF2: {'protocol_id': AF2, 'kind': 'af2_refold',
                                             'qualified': True, 'executable': True}}}
    request = {'protocol_id': AF2, 'kind': 'af2_refold', 'input_ref': source_ref(),
               'sample_seeds': [0, 1]}
    original = deepcopy((adapter.config, context, request))
    admitted = _context_entry(adapter, context, request)
    assert admitted['config'] == {'kind': 'af2_refold', 'num_recycles': 3}
    assert _alias(request) == digest({'protocol_id': AF2, 'input_ref': source_ref(), 'sample_seeds': [0, 1]})
    assert (adapter.config, context, request) == original
